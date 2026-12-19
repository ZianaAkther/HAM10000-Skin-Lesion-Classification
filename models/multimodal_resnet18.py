"""ResNet18 with late fusion of encoded age, sex and localization."""

import hashlib

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class MultimodalResNet18(nn.Module):
    def __init__(self, metadata_dim=20, hidden_dim=32, num_classes=7, *,
                 pretrained=True, weights_file=None):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1
        if weights_file is not None:
            if not pretrained:
                raise ValueError("Offline ImageNet weights require pretrained=True.")
            # Match torchvision's published checksum prefix for the original file.
            with open(weights_file, "rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if not digest.startswith("f37072fd"):
                raise ValueError("Expected the original torchvision resnet18-f37072fd.pth.")
            self.backbone = resnet18(weights=None)
            self.backbone.load_state_dict(torch.load(weights_file, map_location="cpu", weights_only=True))
        else:
            self.backbone = resnet18(weights=weights if pretrained else None)

        image_dim = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.metadata_branch = nn.Sequential(nn.Linear(metadata_dim, hidden_dim), nn.ReLU())
        self.classifier = nn.Linear(image_dim + hidden_dim, num_classes)

    def forward(self, image, metadata):
        image_features = self.backbone(image)
        metadata_features = self.metadata_branch(metadata)
        return self.classifier(torch.cat((image_features, metadata_features), dim=1))
