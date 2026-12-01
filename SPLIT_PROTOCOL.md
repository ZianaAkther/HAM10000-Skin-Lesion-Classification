# HAM10000 split protocol

## Source metadata

Use the original `HAM10000_metadata.csv` from Kaggle dataset version 2. The local default is `data/raw/HAM10000_metadata.csv`. It contains 10,015 image rows and seven columns, `lesion_id`, `image_id`, `dx`, `dx_type`, `age`, `sex`, and `localization`. Its SHA-256 is `06aee5e603d313ba69de38263053c792a1dff030eb9c44a96ceb477ceefb99a5`. [Skin Cancer MNIST: HAM10000 on Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000/versions/2)

## Approved assignment

The original algorithm sorted lesions by image count and filled diagnosis-specific image targets. Training received 39.50% multi-image lesions, versus 4.57% in validation and 4.56% in test. The full dataset has 26.18% multi-image lesions.

The approved algorithm in [candidate_splits.py](data_pipeline/candidate_splits.py) groups rows by `lesion_id` and assigns each lesion to exactly one split. It stratifies lesions by diagnosis (`dx`) and image count band (1, 2, or 3+ images), using seed **42** and approximate 70/15/15 quotas within each band. Whole-lesion assignments can shift the image percentages slightly. Small bands prioritize diagnosis coverage and report gaps.

| Official file | Images | Unique lesions | SHA-256 |
|---|---:|---:|---|
| `train.csv` | 7,004 | 5,228 | `c961f9f4804f7c8db88d8256b4a1a880588c497f0eba4188277521336df4d2c6` |
| `val.csv` | 1,506 | 1,121 | `d73f44ac6dab12422955f030b8a7d035f80d83081a702d575745f0380f2b4392` |
| `test.csv` | 1,505 | 1,121 | `e5abdaec099ea6562c0f6ae02090334a12161e95487a7228075ca95213972326` |
| **Total** | **10,015** | **7,470** | |

## Regenerate and verify

From the repository root, point the generator at the original metadata and choose a fresh output directory. The reference run used Python 3.12.10 and pandas 3.1.1. Image files are unnecessary for this step.

Windows PowerShell

```powershell
.\.venv\Scripts\python.exe -m data_pipeline.make_official_splits --input data/raw/HAM10000_metadata.csv --output-dir data/processed/reproduction_check
Get-FileHash data/processed/reproduction_check/*.csv -Algorithm SHA256
```

Google Colab shell, from the repository root

```bash
python -m data_pipeline.make_official_splits --input data/raw/HAM10000_metadata.csv --output-dir data/processed/reproduction_check
sha256sum data/processed/reproduction_check/*.csv
```

Both path arguments can point to other locations. The generator refuses to overwrite existing CSVs. It checks that all original rows and columns are preserved, all splits are nonempty, each image occurs once, each lesion belongs to one split, and every split has all seven classes and the approved counts. It writes UTF-8 CSVs with CRLF line endings and no index column. It checks the SHA-256 of all three outputs before writing. Keep the source row order for byte-for-byte reproduction because the output preserves the input order within each split.

## Model use

Use the same official files in `data/processed/` for HOG-SVM, ResNet18, and ResNet18 + metadata. Fit models and learned preprocessing on training data and use validation for model selection and tuning. Keep the test split untouched until final evaluation. Do not use its results to change the split, preprocessing, or model settings.
