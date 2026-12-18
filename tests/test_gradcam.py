"""Unit tests for explain/gradcam.py (random weights, fake images, no dataset needed)."""

import numpy as np
import torch
from PIL import Image
from torch import nn

from explain.gradcam import GradCAM, overlay_heatmap
from models.resnet18 import build_resnet18


class TinyNet(nn.Module):
    """One conv layer that copies the brightness; class 0 = mean brightness, class 1 = minus it."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 1, kernel_size=1, bias=False)
        nn.init.constant_(self.conv.weight, 1.0)

    def forward(self, x):
        brightness = self.conv(x).mean(dim=(1, 2, 3))
        return torch.stack([brightness, -brightness], dim=1)


class TwoInputNet(nn.Module):
    """A fake Model 3: image + metadata."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.head = nn.Linear(4 + 5, 7)

    def forward(self, image, metadata):
        pooled = self.conv(image).mean(dim=(2, 3))
        return self.head(torch.cat([pooled, metadata], dim=1))


def test_resnet_heatmap_has_image_size_and_range_0_to_1():
    model = build_resnet18(num_classes=7, pretrained=False)
    cam = GradCAM(model, model.layer4)
    heatmap, cls, probs = cam(torch.randn(1, 3, 224, 224))
    assert heatmap.shape == (224, 224)
    assert heatmap.min() >= 0.0 and heatmap.max() <= 1.0
    assert 0 <= cls < 7
    assert np.isclose(probs.sum(), 1.0, atol=1e-5)


def test_default_class_is_the_predicted_class():
    model = build_resnet18(num_classes=7, pretrained=False)
    image = torch.randn(1, 3, 224, 224)
    _, cls, probs = GradCAM(model, model.layer4)(image)
    assert cls == int(probs.argmax())


def test_chosen_class_is_explained():
    model = build_resnet18(num_classes=7, pretrained=False)
    _, cls, _ = GradCAM(model, model.layer4)(torch.randn(1, 3, 224, 224), target_class=3)
    assert cls == 3


def test_heatmap_highlights_the_region_that_drives_the_score():
    image = torch.zeros(1, 3, 8, 8)
    image[:, :, :4, :4] = 1.0
    model = TinyNet()
    heatmap, _, _ = GradCAM(model, model.conv)(image, target_class=0)
    assert heatmap[:4, :4].mean() > heatmap[4:, 4:].mean()


def test_works_with_image_and_metadata_inputs():
    model = TwoInputNet()
    heatmap, _, probs = GradCAM(model, model.conv)(torch.randn(1, 3, 16, 16), torch.randn(1, 5))
    assert heatmap.shape == (16, 16)
    assert probs.shape == (7,)


def test_batch_of_two_images_is_refused():
    model = build_resnet18(num_classes=7, pretrained=False)
    try:
        GradCAM(model, model.layer4)(torch.randn(2, 3, 224, 224))
    except ValueError:
        return
    raise AssertionError("Expected ValueError for batch size 2")


def test_remove_detaches_the_hook():
    model = build_resnet18(num_classes=7, pretrained=False)
    cam = GradCAM(model, model.layer4)
    cam.remove()
    cam.activations = None
    with torch.no_grad():
        model(torch.randn(1, 3, 224, 224))
    assert cam.activations is None


def test_model_still_works_under_no_grad_while_attached():
    model = build_resnet18(num_classes=7, pretrained=False)
    GradCAM(model, model.layer4)
    with torch.no_grad():
        scores = model(torch.randn(2, 3, 224, 224))
    assert scores.shape == (2, 7)


def test_overlay_keeps_image_size_and_uint8():
    image = Image.new("RGB", (224, 224), (200, 150, 120))
    overlay = overlay_heatmap(image, np.random.rand(224, 224))
    assert overlay.shape == (224, 224, 3)
    assert overlay.dtype == np.uint8


if __name__ == "__main__":
    tests = [obj for name, obj in list(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("PASS", test.__name__)
    print(f"All {len(tests)} tests passed.")