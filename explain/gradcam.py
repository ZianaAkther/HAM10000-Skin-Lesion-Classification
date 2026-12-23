"""Grad-CAM: show which part of an image a CNN used for its prediction.

Works for Model 2 (model(image)) and Model 3 (model(image, metadata)): the heatmap
always explains the image branch. For our ResNet18 models the target layer is model.layer4.

Method: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via
Gradient-based Localization", ICCV 2017. Implemented from the paper's equations.
"""

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    """Attach to one convolutional layer, then call it on ONE image to get a heatmap."""

    def __init__(self, model, target_layer):
        self.model = model.eval()
        self.activations = None
        self.gradients = None
        self.hook = target_layer.register_forward_hook(self._save_activations)

    def _save_activations(self, module, inputs, output):
        self.activations = output.detach()
        if output.requires_grad:
            output.register_hook(self._save_gradients)

    def _save_gradients(self, grad):
        self.gradients = grad.detach()

    def __call__(self, *inputs, target_class=None):
        """Return (heatmap in [0, 1] at the input's height x width, explained class, probabilities)."""
        if inputs[0].shape[0] != 1:
            raise ValueError("Grad-CAM explains one image at a time (batch size 1).")
        self.model.zero_grad()
        scores = self.model(*inputs)
        probs = torch.softmax(scores, dim=1)[0].detach()
        if target_class is None:
            target_class = int(scores.argmax(dim=1))
        scores[0, target_class].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=inputs[0].shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam.cpu().numpy(), target_class, probs.cpu().numpy()

    def remove(self):
        """Detach from the model, so it behaves normally again."""
        self.hook.remove()


def overlay_heatmap(image, heatmap, alpha=0.4):
    """Blend a [0, 1] heatmap (blue = low, red = high) over an RGB PIL image of the same size."""
    base = np.asarray(image, dtype=np.float32) / 255.0
    colours = matplotlib.colormaps["jet"](heatmap)[..., :3]
    blended = (1 - alpha) * base + alpha * colours
    return (blended * 255).round().astype(np.uint8)