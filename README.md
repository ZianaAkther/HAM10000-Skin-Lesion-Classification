# HAM10000-Skin-Lesion-Classification
Explainable skin lesion classification using HOG-SVM, ResNet18, and multimodal deep learning.

## HOG-SVM baseline

The baseline converts images to grayscale, resizes them to 128 × 128 pixels, and extracts 8,100 histogram of oriented gradients (HOG) features. A `StandardScaler` standardizes the features before classification by a class-weighted RBF SVM.

The model was trained on Kaggle CPU using 7,004 training images and evaluated on 1,506 validation images from the [official lesion-separated splits](SPLIT_PROTOCOL.md). The table reports validation results from `artifacts/hog_svm/validation_results.json`. The held-out test set was left unevaluated.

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
