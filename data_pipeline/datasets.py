"""PyTorch Dataset that serves HAM10000 images (and optional metadata) with labels.

Shared by Model 2 (image only) and Model 3 (image + metadata), so both models read
images with exactly the same resizing, normalization and augmentation.
"""

import torch
from torch.utils.data import Dataset

from data_pipeline.images import get_resnet_transform, load_and_resize_image


class HAM10000Dataset(Dataset):
    """One item = (image, label), or (image, metadata, label) if metadata is given."""

    def __init__(self, df, training, metadata=None):
        self.paths = df["path"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.transform = get_resnet_transform(training)
        self.metadata = None
        if metadata is not None:
            if len(metadata) != len(df):
                raise ValueError("metadata must have one row per image.")
            self.metadata = torch.tensor(metadata.to_numpy(), dtype=torch.float32)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = self.transform(load_and_resize_image(self.paths[index]))
        label = torch.tensor(self.labels[index], dtype=torch.long)
        if self.metadata is None:
            return image, label
        return image, self.metadata[index], label