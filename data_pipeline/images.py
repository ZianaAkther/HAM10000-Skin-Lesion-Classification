"""Shared image loading and resizing for HAM10000."""

from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms


_IMAGENET_TRANSFORM = transforms.Compose(
    [
        transforms.PILToTensor(),
        transforms.ConvertImageDtype(torch.float32),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def load_and_resize_image(
    image_path: str | Path, size: tuple[int, int] = (224, 224)
) -> Image.Image:
    """Load an image as RGB and resize it to the given (width, height).

    The returned image can be used after the source file is closed.
    Missing files raise FileNotFoundError. Files that Pillow cannot read
    raise OSError with the path and the underlying error.
    """
    path = Path(image_path)
    try:
        with Image.open(path) as source:
            # Conversion reads the pixels while the file is still open.
            rgb_image = source.convert("RGB")
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Image file not found: {path}") from error
    except (OSError, Image.DecompressionBombError) as error:
        raise OSError(f"Could not read image '{path}': {error}") from error

    return rgb_image.resize(size, resample=Image.Resampling.LANCZOS)


def normalize_image(image: Image.Image) -> torch.Tensor:
    """Scale a PIL RGB image to [0, 1] and apply ImageNet normalization.

    Return a float32 tensor in (channels, height, width) order.
    """
    return _IMAGENET_TRANSFORM(image)


def get_resnet_transform(training: bool) -> transforms.Compose:
    """Build a transform for an already resized PIL RGB image."""
    if training:
        return transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                _IMAGENET_TRANSFORM,
            ]
        )
    return _IMAGENET_TRANSFORM
