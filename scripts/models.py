"""Material classification baselines. Both return logits for CrossEntropyLoss."""

from pathlib import Path

import torch
from torch import Tensor, nn

MATERIALS = ("fabric", "metal", "plastic", "wood")


def mlp(features: int, classes: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(features, 128), nn.ReLU(), nn.Linear(128, classes))


class MaterialCNN(nn.Module):
    """Input is a batch of RGB images in NCHW format."""

    def __init__(self, classes: int = len(MATERIALS)):
        super().__init__()
        layers = []
        for source, target in [(3, 32), (32, 64), (64, 128)]:
            layers.extend([
                nn.Conv2d(source, target, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ])
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = mlp(128, classes)

    def forward(self, image: Tensor) -> Tensor:
        return self.head(self.features(image))


SPARSH_REPO = "facebook/sparsh-dino-base"
SPARSH_REVISION = "89e38eaade8eeedfa0f9c8857a76f57a2acd8206"


class SparshBlock(nn.Module):
    """ViT-B block with the fused QKV projection and LayerScale used by Sparsh."""

    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(768, eps=1e-6)
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(768, 2304)
        self.attn.proj = nn.Linear(768, 768)
        self.ls1 = nn.ParameterDict({"gamma": nn.Parameter(torch.ones(768))})
        self.norm2 = nn.LayerNorm(768, eps=1e-6)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(768, 3072)
        self.mlp.fc2 = nn.Linear(3072, 768)
        self.ls2 = nn.ParameterDict({"gamma": nn.Parameter(torch.ones(768))})

    def forward(self, x):
        batch, tokens, width = x.shape
        qkv = self.attn.qkv(self.norm1(x)).reshape(batch, tokens, 3, 12, 64)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = nn.functional.scaled_dot_product_attention(q, k, v)
        attended = attended.transpose(1, 2).reshape(batch, tokens, width)
        x = x + self.ls1.gamma * self.attn.proj(attended)
        hidden = nn.functional.gelu(self.mlp.fc1(self.norm2(x)))
        return x + self.ls2.gamma * self.mlp.fc2(hidden)


class SparshDinoBase(nn.Module):
    """Sparsh ViT-B/16 with checkpoint-compatible names and patch-token output."""

    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(6, 768, 16, stride=16)
        self.pos_embed = nn.Module()
        bands = 10000 ** (-torch.arange(192) / 192)
        self.pos_embed.register_buffer("frequency_bands", bands.repeat(2, 1))
        self.register_tokens = nn.Parameter(torch.zeros(1, 1, 768))
        self.blocks = nn.Sequential(*(SparshBlock() for _ in range(12)))
        self.norm = nn.LayerNorm(768, eps=1e-6)

    def forward(self, pair):
        patches = self.patch_embed.proj(pair)
        rows, cols = (torch.arange(n, device=pair.device) for n in patches.shape[-2:])
        grid = torch.stack(torch.meshgrid(rows, cols, indexing="ij"), dim=-1)
        angles = grid.flatten(0, 1).unsqueeze(-1) * self.pos_embed.frequency_bands
        positions = torch.cat((angles.sin(), angles.cos()), dim=-1).flatten(1)
        tokens = patches.flatten(2).transpose(1, 2) + positions
        register = self.register_tokens.expand(pair.size(0), -1, -1)
        tokens = self.blocks(torch.cat((register, tokens), dim=1))
        return self.norm(tokens)[:, 1:]


class SparshClassifier(nn.Module):
    """Sparsh-DINO Base encoder plus a trainable two-layer head.

    Pass a pretrained encoder, or use from_checkpoint with the matching
    uninitialized Sparsh encoder and a local encoder-only state dictionary.
    Inputs must already be resized and preprocessed for the encoder.
    With ``freeze=True`` (default) the encoder stays in eval mode with
    ``requires_grad=False`` and runs under ``no_grad``; with
    ``freeze=False`` the whole encoder trains alongside the head.
    """

    def __init__(self, encoder: nn.Module, classes: int = len(MATERIALS),
                 features: int = 768, freeze: bool = True):
        super().__init__()
        self.encoder = encoder
        self.freeze = freeze
        if freeze:
            self.encoder.eval()
            for parameter in encoder.parameters():
                parameter.requires_grad_(False)
        else:
            for parameter in encoder.parameters():
                parameter.requires_grad_(True)
        self.head = mlp(features, classes)

    @classmethod
    def from_pretrained(cls, path: Path | None = None, **kwargs):
        """Use the official cached Hugging Face weights or a local safetensors file."""
        from safetensors.torch import load_file

        if path is None:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(
                repo_id=SPARSH_REPO, revision=SPARSH_REVISION,
                filename="dino_vitbase.safetensors",
            )
        # Avoid allocating a second copy of the large backbone during loading.
        with torch.device("meta"):
            encoder = SparshDinoBase()
        encoder.load_state_dict(load_file(str(path)), strict=True, assign=True)
        return cls(encoder, **kwargs)

    @classmethod
    def from_torchscript(cls, path: Path, **kwargs):
        """Load a locally exported pretrained Sparsh encoder without its source package."""
        return cls(torch.jit.load(str(path), map_location="cpu"), **kwargs)

    @classmethod
    def from_checkpoint(cls, encoder: nn.Module, path: Path, **kwargs):
        weights = torch.load(path, map_location="cpu", weights_only=True)
        encoder.load_state_dict(weights, strict=True)
        return cls(encoder, **kwargs)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.encoder.eval()
        return self

    def forward(self, image: Tensor, previous: Tensor | None = None) -> Tensor:
        # Individual material samples have no known temporal neighbor.
        pair = torch.cat((image, image if previous is None else previous), dim=1)
        if self.freeze:
            with torch.no_grad():
                features = self.encoder(pair)
                if features.ndim == 3:
                    features = features.mean(dim=1)
        else:
            features = self.encoder(pair)
            if isinstance(features, Tensor) and features.ndim == 3:
                features = features.mean(dim=1)
        return self.head(features)


DINOV2_REPO = "facebook/dinov2-base"


class DinoV2Classifier(nn.Module):
    """DINOv2 Base encoder plus a trainable two-layer head.

    Single RGB frame in, unlike Sparsh which duplicates the frame into a
    two-frame pair. With ``freeze=True`` (default) the encoder stays in
    eval mode with ``requires_grad=False`` and runs under ``no_grad``;
    with ``freeze=False`` the whole encoder trains alongside the head.
    """

    def __init__(self, encoder: nn.Module, classes: int = len(MATERIALS),
                 features: int = 768, freeze: bool = True):
        super().__init__()
        self.encoder = encoder
        self.freeze = freeze
        if freeze:
            self.encoder.eval()
            for parameter in encoder.parameters():
                parameter.requires_grad_(False)
        else:
            for parameter in encoder.parameters():
                parameter.requires_grad_(True)
        self.head = mlp(features, classes)

    @classmethod
    def from_pretrained(cls, path: Path | str | None = None, **kwargs):
        """Use the official cached Hugging Face weights or a local path."""
        try:
            from transformers import AutoModel
        except ImportError as exc:
            raise ImportError(
                "DINOv2 needs the transformers package; run with "
                "`uv run --extra models --with transformers ...`"
            ) from exc

        repo_or_path = DINOV2_REPO if path is None else str(path)
        encoder = AutoModel.from_pretrained(repo_or_path)
        return cls(encoder, **kwargs)

    @classmethod
    def from_torchscript(cls, path: Path | str, **kwargs):
        """Load a locally exported pretrained DINOv2 encoder."""
        return cls(torch.jit.load(str(path), map_location="cpu"), **kwargs)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.encoder.eval()
        return self

    def _encode(self, image: Tensor) -> Tensor:
        features = self.encoder(image)
        if not isinstance(features, Tensor):
            if hasattr(features, "last_hidden_state"):
                features = features.last_hidden_state
            elif isinstance(features, (tuple, list)):
                features = features[0]
            else:
                features = torch.as_tensor(features)
        if features.ndim == 3:
            features = features.mean(dim=1)
        elif features.ndim == 4:
            features = features.mean(dim=(2, 3))
        return features

    def forward(self, image: Tensor) -> Tensor:
        if self.freeze:
            with torch.no_grad():
                features = self._encode(image)
        else:
            features = self._encode(image)
        return self.head(features)


if __name__ == "__main__":
    # Offline smoke test only. This small patch projection has random weights.
    import numpy as np
    from PIL import Image

    paths = [next(Path("material_dataset_split/train").glob(f"*/{label}/*.png"))
             for label in MATERIALS]
    images = np.stack([np.asarray(Image.open(p).convert("RGB").resize((224, 224)))
                       for p in paths])
    batch = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255
    labels = torch.arange(len(paths))
    stub = nn.Sequential(nn.Conv2d(6, 768, 16, stride=16), nn.AdaptiveAvgPool2d(1), nn.Flatten())
    for model in (MaterialCNN(), SparshClassifier(stub)):
        logits = model.train()(batch)
        assert logits.shape == (len(paths), len(MATERIALS))
        nn.CrossEntropyLoss()(logits, labels).backward()
        assert all(p.grad is not None for p in model.head.parameters())
        assert all(p.grad is None for p in stub.parameters())
        print(type(model).__name__, tuple(logits.shape), "forward/backward OK")
