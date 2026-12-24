# HAM10000-Skin-Lesion-Classification
Explainable skin lesion classification using HOG-SVM, ResNet18, and multimodal deep learning.

## HOG-SVM baseline

The baseline converts images to grayscale, resizes them to 128 × 128 pixels, and extracts 8,100 histogram of oriented gradients (HOG) features. A `StandardScaler` standardizes the features before classification by a class-weighted RBF SVM.

The model was trained on Kaggle CPU using 7,004 training images and evaluated on 1,506 validation images from the [official lesion-separated splits](SPLIT_PROTOCOL.md). The table reports validation results from `artifacts/hog_svm/validation_results.json`. The held-out test set was left unevaluated.

### Model 1 results

| Validation metric | Score |
|---|---:|
| Accuracy | 64.41% |
| Macro F1 | 0.2681 |
| Balanced accuracy | 26.73% |

| Diagnosis | `akiec` | `bcc` | `bkl` | `df` | `mel` | `nv` | `vasc` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Recall | 20.00% | 10.26% | 48.21% | 0.00% | 26.19% | 82.45% | 0.00% |

Performance is biased toward the majority class, `nv`, and the model had zero recall for `df` and `vasc`. The handcrafted grayscale features capture local gradients and omit color information. This project is for educational classification only. Clinical diagnosis is outside its intended use.

### Run training

From the repository root, supply the official CSVs, the two image directories, and a fresh output location. The script uses the frozen preprocessing config by default. Use `--config` to specify its location. Full-mode outputs go under `<output-dir>/full/`.

```bash
python -m models.train_hog_svm --train-csv data/processed/train.csv --val-csv data/processed/val.csv --image-dirs "path/to/HAM10000_images_part_1" "path/to/HAM10000_images_part_2" --output-dir artifacts/hog_svm --mode full
```

### Run inference

The saved baseline pipeline is available locally at `artifacts/hog_svm/hog_svm.joblib`. Local inference on a cached training image succeeded without compatibility warnings.

```python
import joblib
from models.hog_svm import extract_hog_features

pipeline = joblib.load("artifacts/hog_svm/hog_svm.joblib")
features = extract_hog_features("path/to/image.jpg").reshape(1, 8100)
diagnosis_code = pipeline.predict(features)[0]
print(diagnosis_code)
```

## Image-only ResNet18

The [Kaggle training notebook](model2_resnet18.ipynb) fine-tuned an ImageNet-pretrained ResNet18 on the same 7,004 training images. Epoch 20 had the best validation macro F1 (0.7188) across the 1,506 validation images. The [results notebook](model2_results.ipynb) documents the run, and [results/model2](results/model2/) contains the saved metrics, predictions, training history and Grad-CAM figures.

## Multimodal ResNet18

Model 3 combines each lesion image with patient age, sex and localization. It uses the same official lesion-separated splits and image pipeline as Model 2. Age is standardized with the saved training-split mean and standard deviation; missing, zero or infinite ages are filled with the saved training median and flagged. Sex and localization use one-hot features, with missing or unseen values encoded as `unknown`. The model selects its checkpoint using validation macro F1.

The recovered [Colab training notebook](HAM10000_Multimodal_ResNet18.ipynb) records 20 completed epochs. Epoch 19 was selected as the best checkpoint with validation macro F1 `0.725061503724702`; epoch 20 completed with a lower score. The [training history](history.json) contains the per-epoch metrics. The [best checkpoint](results/model3/model3_multimodal_best.pt) is stored through Git LFS. Its SHA-256 is `99668e9fd538c2bdfbf7bee163a1a72c8bf497db53854d1cb5d0bf82005c9f2c`.

Train from the repository root (use the official split CSV directory and HAM10000 image directory):

```bash
python -m scripts.train_model3 --data-dir DATA_DIR --split-dir SPLIT_DIR --output-dir OUTPUT_DIR
```

The training command saves `model3_multimodal_best.pt` and `history.json` in `OUTPUT_DIR`. Evaluate the selected checkpoint on validation first, then test after training decisions are final:

```bash
python -m scripts.evaluate_model3 --checkpoint OUTPUT_DIR/model3_multimodal_best.pt --data-dir DATA_DIR --split-dir SPLIT_DIR --output-dir VAL_OUTPUT --split val
python -m scripts.evaluate_model3 --checkpoint OUTPUT_DIR/model3_multimodal_best.pt --data-dir DATA_DIR --split-dir SPLIT_DIR --output-dir TEST_OUTPUT --split test
```

Each evaluation directory receives `model3_<split>_metrics.json` and `model3_<split>_predictions.csv`. The recovered [validation metrics](results/model3/validation/model3_val_metrics.json), [validation predictions](results/model3/validation/model3_val_predictions.csv), [test metrics](results/model3/test/model3_test_metrics.json), and [test predictions](results/model3/test/model3_test_predictions.csv) are saved under `results/model3/`.

### Model 3 results

| Split | Images | Accuracy | Macro F1 | Balanced accuracy |
|---|---:|---:|---:|---:|
| Validation | 1,506 | 81.6069% | 0.7250615 | 74.9313% |
| Held-out test | 1,505 | 79.1362% | 0.6867420 | 72.4983% |

Metrics were recomputed from the saved predictions and match the recorded values and confusion matrices. The held-out test evaluation followed checkpoint selection on validation. Model 2's validation results remain documented separately in the [Model 2 results](results/model2/) and [results notebook](model2_results.ipynb).

No standalone Model 3 training `provenance.json` was recovered. The saved validation and test metrics do not contain an embedded provenance object.

### Grad-CAM

The shared Grad-CAM helper can accept Model 3's image and metadata inputs when attached to `model.backbone.layer4`. It has not been run with the recovered Model 3 checkpoint, and no Model 3 Grad-CAM visualizations have been generated or saved.
