# material_dataset_split stats

3200 PNGs in `split / sensor / material` layout. Both sensors mirror
each other exactly, and val and test match per cell. Train is 8x val
per cell, so the 80/10/10 split is exact per sensor and material.

## train (2560)

| Sensor | fabric | metal | plastic | wood | Total |
|---|---|---|---|---|---|
| DIGIT1 | 320 | 320 | 384 | 256 | 1280 |
| DIGIT2 | 320 | 320 | 384 | 256 | 1280 |
| Total | 640 | 640 | 768 | 512 | 2560 |

## val (320)

| Sensor | fabric | metal | plastic | wood | Total |
|---|---|---|---|---|---|
| DIGIT1 | 40 | 40 | 48 | 32 | 160 |
| DIGIT2 | 40 | 40 | 48 | 32 | 160 |
| Total | 80 | 80 | 96 | 64 | 320 |

## test (320)

| Sensor | fabric | metal | plastic | wood | Total |
|---|---|---|---|---|---|
| DIGIT1 | 40 | 40 | 48 | 32 | 160 |
| DIGIT2 | 40 | 40 | 48 | 32 | 160 |
| Total | 80 | 80 | 96 | 64 | 320 |

## all splits (3200)

| Material | train | val | test | Total |
|---|---|---|---|---|
| fabric | 640 | 80 | 80 | 800 |
| metal | 640 | 80 | 80 | 800 |
| plastic | 768 | 96 | 96 | 960 |
| wood | 512 | 64 | 64 | 640 |
| Total | 2560 | 320 | 320 | 3200 |
