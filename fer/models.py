#Model A — `custom_cnn`: a VGG-style CNN trained from scratch on native 48x48 grayscale input.
#Model B — `resnet18`:   ImageNet-pretrained ResNet-18 fine-tuned end to end. The grayscale face is replicated to 3 channels and upsampled to 96x96 so the retrained filters see a resolution closer to what they were trained on.

import torch.nn as nn
from torchvision import models

from . import NUM_CLASSES

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

#input pipeline settings each model expects.
MODEL_INPUT = {
    "custom_cnn": {"img_size": 48, "channels": 1, "mean": [0.5], "std": [0.25]},
    "resnet18": {"img_size": 96, "channels": 3, "mean": IMAGENET_MEAN, "std": IMAGENET_STD},
}


def conv_block(c_in, c_out, dropout):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Dropout(dropout),
    )


class CustomCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, in_channels=1):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(in_channels, 64, 0.1),
            conv_block(64, 128, 0.2),
            conv_block(128, 256, 0.3),
            conv_block(256, 512, 0.4),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        return self.head(self.features(x))


def resnet18_transfer(num_classes=NUM_CLASSES, pretrained=True):
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = models.resnet18(weights=weights)
    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, num_classes))
    return m


def build_model(name, pretrained=True):
    if name == "custom_cnn":
        return CustomCNN()
    if name == "resnet18":
        return resnet18_transfer(pretrained=pretrained)
    raise ValueError(f"unknown model: {name}")


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
