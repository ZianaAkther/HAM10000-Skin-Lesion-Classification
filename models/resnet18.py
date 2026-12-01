"""Model 2: ImageNet-pretrained ResNet18 with a new 7-class output layer (image only)."""

from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def build_resnet18(num_classes=7, pretrained=True):
    """Return ResNet18 whose last layer predicts num_classes skin lesion classes."""
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model