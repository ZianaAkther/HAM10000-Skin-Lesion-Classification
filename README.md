# DermaScope

### AI-assisted skin lesion classification

DermaScope is a final-year CSE machine learning project that compares image-based and multimodal approaches for classifying dermoscopic images into seven skin lesion categories. It includes a Streamlit application for exploring saved model predictions and visual explanations. The project is an educational research prototype, not a clinical diagnostic system.

![Python 3.13](https://img.shields.io/badge/Python-3.13-blue) ![Streamlit 1.67.0](https://img.shields.io/badge/Streamlit-1.67.0-FF4B4B)

## Application showcase

### Application overview

![DermaScope application overview](docs/screenshots/app-overview.png)

*The main application screen for uploading an image, selecting a model, and reviewing a result.*

### Model predictions

![Model 1 HOG-SVM prediction](docs/screenshots/model1-prediction.png)

*Model 1 prediction view, including its predicted category and class decision scores.*

![Model 2 ResNet18 prediction](docs/screenshots/model2-predictions.png)

*Model 2 image-only ResNet18 prediction and class probability scores.*

![Model 3 multimodal ResNet18 prediction](docs/screenshots/model3-predictions.png)

*Model 3 prediction view for an image combined with patient metadata.*

### Model explainability

![Model 2 Grad-CAM visualization](docs/screenshots/model2-gradcam.png)

*Model 2 Grad-CAM overlay highlighting image regions that contributed to the prediction.*

![Model 3 Grad-CAM visualization](docs/screenshots/model3-gradcam.png)

*Model 3 Grad-CAM overlay for the image branch of the multimodal model.*

## Project overview

Skin lesion categories can look similar in dermoscopic images, while the available examples are unevenly distributed across categories. This project explores how machine learning can classify those images, and whether patient metadata can complement image features.

The work develops and compares a handcrafted-feature baseline, an image-only deep learning model, and a multimodal deep learning model. Its purpose is educational and research oriented: the application helps demonstrate model outputs and image-based explanations. It is not validated for clinical use and must not be used to diagnose or guide treatment.

## Key features

- Upload a JPEG or PNG image for inference.
- Select one of three saved models: HOG-SVM, ResNet18, or multimodal ResNet18.
- View the predicted class and scores for all seven classes.
- Interpret scores according to model type: CNN outputs are probabilities; HOG-SVM decision scores are not probabilities.
- View Grad-CAM overlays for the two ResNet18 models.
- Enter age, sex, and body location when using the multimodal model.
- Load saved model artifacts at application startup and inference time; the app does not train models.
- Verify model artifact hashes before loading, so the app checks that supplied files match the evaluated model versions.

## Repository structure

```text
.
├── app.py
├── app_utils/                 # Application inference helpers
├── configs/                   # Saved preprocessing configuration
├── data_pipeline/             # Dataset, metadata, image, and split handling
├── docs/screenshots/          # Streamlit application screenshots
├── explain/                   # Grad-CAM implementation
├── models/                    # HOG-SVM and ResNet18 model definitions
├── results/
│   ├── model1/test/            # Model 1 test metrics
│   ├── model2/                 # Model 2 metrics and run outputs
│   └── model3/test/            # Model 3 test metrics and predictions
├── scripts/                   # Training, evaluation, and visualization entry points
├── tests/                     # Project and application tests
├── requirements.txt           # Exact Python package pins
└── SPLIT_PROTOCOL.md          # Official lesion-separated split protocol
```

## Dataset and classification categories

The models use the **HAM10000** dataset (Human Against Machine with 10,000 training images), containing 10,015 dermoscopic image records across seven diagnostic categories. The metadata source and split specification are documented in [SPLIT_PROTOCOL.md](SPLIT_PROTOCOL.md), which cites the [Kaggle HAM10000 dataset, version 2](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000/versions/2).

The classes used by the project are:

| Code | Category |
|---|---|
| `akiec` | Actinic keratosis / intraepithelial carcinoma |
| `bcc` | Basal cell carcinoma |
| `bkl` | Benign keratosis |
| `df` | Dermatofibroma |
| `mel` | Melanoma |
| `nv` | Melanocytic nevus |
| `vasc` | Vascular lesion |

The dataset is class imbalanced: melanocytic nevi (`nv`) make up most records, while some categories have far fewer examples. As a result, overall accuracy can be dominated by performance on the majority class. Macro F1 and balanced accuracy help show how performance is distributed across all categories.

The raw HAM10000 images are obtained externally for training and evaluation; they are not included as a local image dataset in this repository. The Streamlit app itself runs on uploaded images and saved model artifacts.

## Data preprocessing and methodology

All three models use the official lesion-separated split files described in [SPLIT_PROTOCOL.md](SPLIT_PROTOCOL.md):

| Split | Images |
|---|---:|
| Training | 7,004 |
| Validation | 1,506 |
| Test | 1,505 |

Rows are grouped by lesion ID so every image of a lesion belongs to only one split. This reduces the risk of near-duplicate images of the same lesion appearing in training and evaluation. Training data is used to fit models and preprocessing; validation supports model selection, and the held-out test split is reserved for final evaluation.

Metadata preprocessing uses a saved configuration fitted on the training split. Numeric age values are parsed; invalid, missing, zero, and infinite values are treated as missing, filled using the training median, and accompanied by a missing-age indicator. Age is standardized with the training mean and standard deviation. Sex and localization are encoded as one-hot features; missing, invalid, and unseen categories map to `unknown`. No diagnostic label metadata is used as a model input.

Class imbalance is addressed with class weights in the HOG-SVM and both ResNet18 training pipelines. The image-only CNN pipeline converts images to RGB, resizes them to 224 × 224, and applies ImageNet normalization. The HOG-SVM pipeline converts images to grayscale, resizes them to 128 × 128, and extracts histogram of oriented gradients features.

## Models developed

| Model | Architecture | Input | Role |
|---|---|---|---|
| Model 1 | HOG-SVM | Dermoscopic image | Baseline |
| Model 2 | ResNet18 | Dermoscopic image | Image-only deep learning model |
| Model 3 | Multimodal ResNet18 | Image + patient metadata | Multimodal deep learning model |

**Model 1 — HOG-SVM.** A grayscale image is represented by histogram of oriented gradients (HOG) features, standardized, and classified with a class-weighted RBF support vector machine. It provides a traditional machine learning baseline.

**Model 2 — ResNet18.** An ImageNet-pretrained ResNet18 is fine-tuned to predict the seven categories from the dermoscopic image alone.

**Model 3 — Multimodal ResNet18.** A ResNet18 image branch is combined with encoded age, sex, and lesion localization features before classification. This lets the project compare image-only predictions with predictions that also use patient metadata.

## Model performance and evaluation

The table reports metrics from the saved **held-out test** metric files: [Model 1](results/model1/test/model1_test_metrics.json), [Model 2](results/model2/model2_test_metrics.json), and [Model 3](results/model3/test/model3_test_metrics.json). All three report 1,505 test images. Model 1's test split hash matches the official test split in [SPLIT_PROTOCOL.md](SPLIT_PROTOCOL.md).

| Model | Test Accuracy | Test Macro F1 | Test Balanced Accuracy |
|---|---:|---:|---:|
| Model 1 — HOG-SVM | 60.33% | 23.20% | 23.33% |
| Model 2 — ResNet18 | 80.73% | 70.76% | 69.48% |
| Model 3 — Multimodal ResNet18 | 79.14% | 68.67% | 72.50% |

Accuracy measures the share of all test images classified correctly. Macro F1 averages F1 across the seven classes equally, and balanced accuracy averages per-class recall equally. These class-balanced measures are useful alongside accuracy because the dataset is imbalanced. The results show substantially stronger class-balanced performance for both ResNet18 approaches than for the HOG-SVM baseline; Model 3 has the highest balanced accuracy in this comparison, while Model 2 has the highest accuracy and macro F1. The metrics do not establish that one model is universally superior.

Model 1 was evaluated on the held-out test split. However, a saved `model1_test_predictions.csv` is absent, so its saved test metrics cannot currently be independently recomputed from per-image predictions using the files available here.

## Reproducibility

The approved split generator groups images by `lesion_id`, stratifies by diagnosis and lesion image-count band, and uses seed **42** with approximate 70/15/15 split quotas. Its expected CSV counts and SHA-256 hashes are recorded in [SPLIT_PROTOCOL.md](SPLIT_PROTOCOL.md). The same split files are used across all three models so results are comparable.

Training uses the training split to fit parameters. Validation is used for model selection and tuning (including selecting the CNN checkpoint by validation macro F1). The test split is held out until final evaluation and is not used to make training decisions. Model 2 and Model 3 accept seed 42 by default and seed Python's `random`, NumPy, and PyTorch generators; the split generator also uses seed 42, and Model 1's training/evaluation code uses seed 42 for its seeded sampling/SVM settings. These seeds support repeatable setup, but do not guarantee strict determinism across GPU hardware or software environments.

Saved test evaluation files are [Model 1 metrics](results/model1/test/model1_test_metrics.json), [Model 2 metrics and predictions](results/model2/model2_test_metrics.json), and [Model 3 metrics and predictions](results/model3/test/model3_test_metrics.json) and `results/model3/test/model3_test_predictions.csv`. Model 1's per-image test predictions file is not present, as noted above.

## Explainability

Grad-CAM (Gradient-weighted Class Activation Mapping) creates a heatmap from the CNN feature maps and gradients to indicate image regions that contributed to a class prediction. The application overlays this heatmap on the resized image for Model 2 and Model 3. It is a visual aid, not a complete explanation of a model decision.

For Model 3, Grad-CAM explains the **image branch** of the multimodal model. It does not visualize the contribution of age, sex, or localization metadata.

## Application architecture

The Streamlit workflow is:

1. The user selects one of the three models and uploads a JPEG or PNG image.
2. For Model 3, the user can also provide age, sex, and body location.
3. The app validates and preprocesses the input using the same project preprocessing used for model inference.
4. The selected saved artifact is checked and loaded, then performs inference. CNNs return class probabilities; the SVM returns decision scores.
5. The app displays the predicted category and scores. For either CNN model, it also displays a Grad-CAM overlay.

Inference is implemented separately from the Streamlit page in [`app_utils/inference.py`](app_utils/inference.py), while model and data preprocessing code is shared with the training and evaluation pipelines. Models are loaded on demand and cached; no training occurs when the app starts.

## Setup and run

### Requirements

- Python 3.13
- Git LFS, to retrieve the Model 3 checkpoint tracked by Git LFS
- The three model artifacts listed below

Clone the repository, then from its root install the pinned dependencies:

```bash
git lfs install
git lfs pull
python -m venv .venv
```

The Python 3.13 badge reflects the intended runtime stated in `requirements.txt`; the repository has no separate runtime manifest that enforces a Python version. The package dependencies in `requirements.txt` are exact-pinned with `==`, including Streamlit 1.67.0.

Activate the environment, then install the requirements:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

python -m pip install -r requirements.txt
```

The app needs these artifacts at the specified paths. The Model 3 checkpoint is included through Git LFS; Models 1 and 2 must be obtained from their listed sources. The app verifies each file's SHA-256 before loading it.

| Model | Required path | Source | Expected SHA-256 |
|---|---|---|---|
| Model 1 — HOG-SVM | `artifacts/hog_svm/hog_svm.joblib` | `hog_svm.joblib` from the team's `HAM10000-HOG-SVM-full.zip` (Google Drive, 442 MB) | `c2981a71e449c85be5c79e5c1d0377e9d7073e3bfb12c88e7f530538d8f7ac83` |
| Model 2 — ResNet18 | `artifacts/model2/model2_resnet18_best.pt` | [Kaggle model checkpoint](https://www.kaggle.com/datasets/rezuanachowdhury/model2-resnet18-checkpoint) | `77c6073a6986f672337267594adf18c40101b38ef2702b5123315c34fd3a19c1` |
| Model 3 — Multimodal ResNet18 | `results/model3/model3_multimodal_best.pt` | Repository via Git LFS (`git lfs pull`) | `99668e9fd538c2bdfbf7bee163a1a72c8bf497db53854d1cb5d0bf82005c9f2c` |

Start the application from the repository root:

```bash
streamlit run app.py
```

The app opens in a browser. Choose a model, upload a dermoscopic image, and select **Analyze image**. Model 3 also provides metadata inputs. If an artifact is missing or its hash differs, the app reports the issue and the expected source. The raw HAM10000 image dataset is not needed to run the app.

### Run the application tests

From the repository root, run:

```bash
python -m tests.test_app_inference
```

The tests check that image and metadata preprocessing matches the training/evaluation pipeline, reject invalid uploads and patient details, verify temporary upload cleanup and reject missing, mismatched, or Git LFS pointer model files. When the corresponding saved artifacts are available, they also check real inference for all three models, CNN score and Grad-CAM outputs, and an end-to-end Streamlit page flow. Tests requiring an artifact that is absent are reported as skipped.

## Acknowledgements and references

The project uses the HAM10000 dataset and builds its image models and Grad-CAM visualization on established methods. Please cite the dataset publication when using HAM10000:

1. Tschandl, P., Rosendahl, C., & Kittler, H. “The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.” *Scientific Data* 5, 180161 (2018). [doi:10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161).
2. HAM10000 dataset source used for the metadata and images: [Skin Cancer MNIST: HAM10000, Kaggle dataset version 2](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000/versions/2).
3. He, K., Zhang, X., Ren, S., & Sun, J. “Deep Residual Learning for Image Recognition.” *CVPR* (2016). [doi:10.1109/CVPR.2016.90](https://doi.org/10.1109/CVPR.2016.90).
4. Selvaraju, R. R. et al. “Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.” *ICCV* (2017). [doi:10.1109/ICCV.2017.74](https://doi.org/10.1109/ICCV.2017.74).

## Limitations and intended use

DermaScope is an educational research prototype built on HAM10000. Its test results describe performance on this dataset's held-out split and do not establish clinical safety or generalization to other populations, cameras, or settings. Model outputs and Grad-CAM overlays are for learning and demonstration only; they are not medical advice or diagnoses.
