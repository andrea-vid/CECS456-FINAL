# Model comparison (test set)

| run | test acc | test macro-F1 | best val macro-F1 | best epoch / trained | train time (min) |
|---|---|---|---|---|---|
| custom_cnn | 0.6753 | 0.6472 | 0.6343 | 41/50 | 45.2 |
| resnet18 | 0.6751 | 0.6466 | 0.6527 | 19/25 | 22.0 |
| custom_cnn_noweights | 0.6819 | 0.6414 | 0.6442 | 46/50 | 47.1 |

## Per-class F1

| class | custom_cnn | resnet18 | custom_cnn_noweights |
|---|---|---|---|
| angry | 0.610 | 0.589 | 0.623 |
| disgust | 0.593 | 0.580 | 0.508 |
| fear | 0.488 | 0.507 | 0.490 |
| happy | 0.877 | 0.881 | 0.881 |
| neutral | 0.661 | 0.636 | 0.649 |
| sad | 0.533 | 0.553 | 0.559 |
| surprise | 0.769 | 0.781 | 0.780 |

## Per-class recall

| class | custom_cnn | resnet18 | custom_cnn_noweights |
|---|---|---|---|
| angry | 0.605 | 0.600 | 0.647 |
| disgust | 0.604 | 0.604 | 0.405 |
| fear | 0.453 | 0.470 | 0.432 |
| happy | 0.864 | 0.880 | 0.893 |
| neutral | 0.732 | 0.669 | 0.693 |
| sad | 0.499 | 0.539 | 0.547 |
| surprise | 0.816 | 0.800 | 0.803 |
