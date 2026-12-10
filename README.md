# Facial Emotion Recognition on FER-2013 (CECS 456 Final Project)

This project trains two neural networks to recognize emotions in small 48×48 grayscale face
images. There are seven emotions: angry, disgust, fear, happy, neutral, sad, and surprise.

The project compares two models:

| | Model | Input size | Short description |
|---|---|---|---|
| A | `custom_cnn` | 1×48×48 | A CNN designed and trained from scratch. It has 4 convolution blocks (64 → 512 channels) with batch normalization and dropout (~4.8M parameters). |
| B | `resnet18` | 3×96×96 | A ResNet-18 that was already trained on ImageNet, then fine-tuned for emotions. The gray image is copied into 3 channels and enlarged to 96×96 so it fits what the network expects (~11.2M parameters). |

## How to run

1. **Get the data.** Download FER-2013 from <https://www.kaggle.com/datasets/msambare/fer2013> and
   unzip it so the folder has `data/train/<emotion>/*.jpg` and `data/test/<emotion>/*.jpg`.
2. **Install.** Use Python 3.9–3.12 (3.13+ won't work with these package versions):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Train and evaluate.**
   ```bash
   python explore_data.py                              # dataset stats -> reports/data/
   python train.py --model custom_cnn                  # model A -> runs/custom_cnn/
   python train.py --model resnet18                    # model B -> runs/resnet18/
   python evaluate.py --run-dir runs/custom_cnn        # add --tta for flip TTA
   python evaluate.py --run-dir runs/resnet18
   python train.py --model custom_cnn --class-weights none --out-dir runs/custom_cnn_noweights
   python evaluate.py --run-dir runs/custom_cnn_noweights
   python compare.py --runs runs/custom_cnn runs/resnet18 runs/custom_cnn_noweights   # -> reports/
   ```

Settings are fixed in the code (seed 42), so these commands should closely reproduce the results in `runs/` and
`reports/comparison.md`. Model checkpoints (`best.pt`) are not in the repo because of their size.

## Author and contributions

**Individual project: Andrea Vidican.** As required for individual projects,
the two models are compared on the same split and test set.

## References

- FER-2013 dataset: I. Goodfellow et al., "Challenges in Representation Learning: A report on three
  machine learning contests," ICONIP 2013. Kaggle version: msambare/fer2013.
- ResNet: K. He et al., "Deep Residual Learning for Image Recognition," CVPR 2016.
  Pretrained weights from torchvision (`ResNet18_Weights.IMAGENET1K_V1`).
