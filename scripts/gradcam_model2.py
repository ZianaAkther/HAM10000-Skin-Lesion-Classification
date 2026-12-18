"""Make the Grad-CAM report figures for Model 2 on selected TEST images.

Run from the repository root, for example on Kaggle (CPU is enough):
    python -m scripts.gradcam_model2 --checkpoint path/to/model2_resnet18_best.pt \
        --data-dir DATA_DIR --predictions results/model2/model2_test_predictions.csv \
        --output-dir /kaggle/working/gradcam

No new evaluation happens here: the cases are chosen from the saved test predictions
with a fixed rule, so anyone re-running it gets the same images.
"""

import argparse
import os

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import torch

from data_pipeline.data import find_images
from data_pipeline.images import load_and_resize_image, normalize_image
from explain.gradcam import GradCAM, overlay_heatmap
from models.resnet18 import build_resnet18

matplotlib.use("Agg")


def parse_args():
    parser = argparse.ArgumentParser(description="Grad-CAM figures for Model 2 on selected test images.")
    parser.add_argument("--checkpoint", required=True, help="path to model2_resnet18_best.pt")
    parser.add_argument("--data-dir", required=True, help="HAM10000 folder with the image folders")
    parser.add_argument("--predictions", required=True, help="model2_test_predictions.csv")
    parser.add_argument("--output-dir", required=True, help="where to save the figures")
    parser.add_argument("--n-errors", type=int, default=4, help="how many melanoma-as-nevus mistakes to show")
    return parser.parse_args()


def select_cases(predictions, class_order, n_errors):
    """Fixed rule: the most confident CORRECT image of each class, and the most
    confident melanomas that were predicted as nevus (the most dangerous mistake)."""
    correct = predictions[predictions["true"] == predictions["pred"]]
    best_correct = (correct.sort_values(["confidence", "image_id"], ascending=[False, True])
                    .groupby("true").head(1)
                    .set_index("true").loc[class_order].reset_index())
    mel_as_nv = predictions[(predictions["true"] == "mel") & (predictions["pred"] == "nv")]
    worst_errors = mel_as_nv.sort_values(["confidence", "image_id"], ascending=[False, True]).head(n_errors)
    return best_correct, worst_errors


def explain(cam, image_path, class_order, target=None):
    """Return the resized photo, its overlay, and the probability of the explained class."""
    image = load_and_resize_image(image_path)
    tensor = normalize_image(image).unsqueeze(0)
    target_idx = None if target is None else class_order.index(target)
    heatmap, cls, probs = cam(tensor, target_class=target_idx)
    return image, overlay_heatmap(image, heatmap), class_order[cls], probs[cls]


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Model 2 on the CPU, with Grad-CAM attached to its last convolution block
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    class_order = checkpoint["class_order"]
    model = build_resnet18(num_classes=len(class_order), pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    cam = GradCAM(model, model.layer4)

    # 2. Pick the cases from the saved test predictions
    predictions = pd.read_csv(args.predictions)
    best_correct, worst_errors = select_cases(predictions, class_order, args.n_errors)
    image_paths = find_images(args.data_dir)

    # 3. Figure A: one confident correct prediction per class (photo above, Grad-CAM below)
    fig, axes = plt.subplots(2, len(best_correct), figsize=(2.6 * len(best_correct), 6.2))
    for col, row in enumerate(best_correct.itertuples()):
        image, overlay, cls, prob = explain(cam, image_paths[row.image_id], class_order)
        axes[0, col].imshow(image)
        axes[0, col].set_title(f"true {row.true}\n{row.image_id}", fontsize=9)
        axes[1, col].imshow(overlay)
        axes[1, col].set_title(f"pred {cls} ({prob:.0%})", fontsize=9)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle("Model 2 Grad-CAM: most confident correct test prediction per class")
    fig.tight_layout()
    fig.savefig(os.path.join(args.output_dir, "model2_gradcam_correct.png"), dpi=200)
    plt.close(fig)

    # 4. Figure B: melanomas predicted as nevus - why nv? and where is the melanoma evidence?
    fig, axes = plt.subplots(len(worst_errors), 3, figsize=(8, 2.8 * len(worst_errors)), squeeze=False)
    for r, row in enumerate(worst_errors.itertuples()):
        image, overlay_pred, cls, prob = explain(cam, image_paths[row.image_id], class_order)
        _, overlay_true, _, prob_true = explain(cam, image_paths[row.image_id], class_order, target="mel")
        axes[r, 0].imshow(image)
        axes[r, 0].set_title(f"{row.image_id} (true mel)", fontsize=9)
        axes[r, 1].imshow(overlay_pred)
        axes[r, 1].set_title(f"why {cls}? ({prob:.0%})", fontsize=9)
        axes[r, 2].imshow(overlay_true)
        axes[r, 2].set_title(f"evidence for mel ({prob_true:.0%})", fontsize=9)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle("Model 2 Grad-CAM: melanomas predicted as nevus (most confident mistakes)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.output_dir, "model2_gradcam_mel_as_nv.png"), dpi=200)
    plt.close(fig)

    # 5. Save which images were used, so the figures can be traced back
    chosen = pd.concat([best_correct.assign(group="correct"), worst_errors.assign(group="mel_as_nv")])
    chosen[["group", "image_id", "true", "pred", "confidence"]].to_csv(
        os.path.join(args.output_dir, "model2_gradcam_cases.csv"), index=False)
    cam.remove()
    print(chosen[["group", "image_id", "true", "pred", "confidence"]].to_string(index=False))
    print("Saved figures to", args.output_dir)


if __name__ == "__main__":
    main()