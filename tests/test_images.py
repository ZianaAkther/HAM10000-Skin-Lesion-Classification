"""Exercise image loading with small, synthetic files."""

import pytest
import torch
from PIL import Image

from data_pipeline.images import (
    get_resnet_transform,
    load_and_resize_image,
    normalize_image,
)


def test_path_input_resizes_to_default_size(tmp_path):
    path = tmp_path / "sample.png"
    with Image.new("RGB", (32, 16), color=(30, 60, 90)) as source:
        source.save(path)

    with load_and_resize_image(path) as result:
        assert isinstance(result, Image.Image)
        assert result.size == (224, 224)
        assert result.mode == "RGB"


def test_string_input_converts_grayscale_and_resizes_to_width_and_height(tmp_path):
    path = tmp_path / "grayscale.png"
    with Image.new("L", (16, 12), color=75) as source:
        source.save(path)

    with load_and_resize_image(str(path), size=(8, 5)) as result:
        assert result.size == (8, 5)
        assert result.mode == "RGB"
        assert result.getpixel((0, 0)) == (75, 75, 75)


def test_missing_file_reports_path(tmp_path):
    path = tmp_path / "missing.png"
    with pytest.raises(FileNotFoundError, match="Image file not found") as error:
        load_and_resize_image(path)
    assert str(path) in str(error.value)


def test_corrupt_file_reports_path(tmp_path):
    path = tmp_path / "corrupt.png"
    path.write_bytes(b"invalid image contents")
    with pytest.raises(OSError, match="Could not read image") as error:
        load_and_resize_image(path)
    assert str(path) in str(error.value)


def test_normalize_image_returns_float32_with_channels_first():
    with Image.new("RGB", (8, 5)) as image:
        result = normalize_image(image)

    assert result.shape == (3, 5, 8)
    assert result.dtype == torch.float32


def test_normalize_image_matches_expected_channel_values():
    with Image.new("RGB", (4, 2), color=(0, 128, 255)) as image:
        result = normalize_image(image)

    expected = torch.tensor(
        [(0 - 0.485) / 0.229, (128 / 255 - 0.456) / 0.224, (1 - 0.406) / 0.225],
        dtype=torch.float32,
    )
    torch.testing.assert_close(result, expected[:, None, None].expand(3, 2, 4))


def test_normalize_image_is_deterministic():
    with Image.new("RGB", (4, 2), color=(30, 60, 90)) as image:
        assert torch.equal(normalize_image(image), normalize_image(image))


def test_resnet_transforms_return_float32_tensors_with_expected_shape():
    with Image.new("RGB", (224, 224), color=(30, 60, 90)) as image:
        for training in (True, False):
            result = get_resnet_transform(training)(image)
            assert result.shape == (3, 224, 224)
            assert result.dtype == torch.float32


def test_validation_transform_is_deterministic():
    transform = get_resnet_transform(training=False)
    with Image.new("RGB", (224, 224)) as image:
        image.paste((30, 60, 90), (0, 0, 40, 20))
        first = transform(image)
        assert torch.equal(first, transform(image))
        assert torch.equal(first, normalize_image(image))
