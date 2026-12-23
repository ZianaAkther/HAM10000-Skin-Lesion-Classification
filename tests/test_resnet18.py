"""Unit tests for models/resnet18.py (no pretrained download, random images only)."""

import torch

from models.resnet18 import build_resnet18


def test_output_has_one_score_per_class():
    model = build_resnet18(num_classes=7, pretrained=False)
    model.eval()
    with torch.no_grad():
        scores = model(torch.randn(2, 3, 224, 224))
    assert scores.shape == (2, 7)


def test_last_layer_is_new_and_sized_for_7_classes():
    model = build_resnet18(num_classes=7, pretrained=False)
    assert model.fc.in_features == 512
    assert model.fc.out_features == 7


if __name__ == "__main__":
    tests = [obj for name, obj in list(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("PASS", test.__name__)
    print(f"All {len(tests)} tests passed.")