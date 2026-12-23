# Model 2 (ResNet18, image only): reproducibility

## Checkpoint

| | |
|---|---|
| File | `model2_resnet18_best.pt` (44,801,867 bytes) |
| SHA-256 | `77c6073a6986f672337267594adf18c40101b38ef2702b5123315c34fd3a19c1` |
| Kaggle dataset | [`rezuanachowdhury/model2-resnet18-checkpoint`](https://www.kaggle.com/datasets/rezuanachowdhury/model2-resnet18-checkpoint) (private; shared with the team) |
| Contents | `model_state`, `epoch` (20), `class_order` (`akiec, bcc, bkl, df, mel, nv, vasc`), `val_macro_f1` (0.71875), `args` (training settings) |

The checkpoint is not stored in git (`artifacts/` and model files are kept out of the repository).

### Get it

- **In a Kaggle notebook:** Add Input → search `model2-resnet18-checkpoint` → Add. The file appears under `/kaggle/input/`.
- **With the Kaggle CLI** (needs access to the dataset):
  ```
  kaggle datasets download -d rezuanachowdhury/model2-resnet18-checkpoint --unzip
  ```

### Check it

```powershell
Get-FileHash model2_resnet18_best.pt -Algorithm SHA256     # Windows
```
```bash
sha256sum model2_resnet18_best.pt                           # Linux / macOS
```
The hash must equal the SHA-256 above. The automated check:
```powershell
$env:MODEL2_CHECKPOINT = "path\to\model2_resnet18_best.pt"
python -m tests.test_model2_checkpoint
```
It verifies the hash, loads the file with `weights_only=True` into `build_resnet18`, and checks the class order,
epoch and training settings.

## Where each result came from

Full details, including the SHA-256 of every result file, are in [`provenance.json`](provenance.json).

| Step | Code commit | Where | Output |
|---|---|---|---|
| Training | `4a1fc29` | Kaggle, Tesla T4, 2026-12-03 | the checkpoint above; log in `model2_resnet18.ipynb` |
| Validation check, then test **once** | `0d35014` | Kaggle, Tesla T4, 2026-12-17 | `model2_{val,test}_{metrics.json,predictions.csv}` |
| Verification (validation only) | `cf925e8` | Kaggle, Tesla T4, 2026-12-23 | `verification/` |

The verification re-ran the **validation** split with the checkpoint from the Kaggle dataset. The new predictions
file is byte-identical to the committed `model2_val_predictions.csv` (same SHA-256), so the committed results come
from this checkpoint. The test split was not re-run; it was evaluated exactly once, on 2026-12-17.

## Software

- `requirements.txt` pins the versions the tests were verified with locally (Python 3.13, torch 2.15.0, CPU).
- The 2026-12-23 Kaggle verification used Python 3.13.16, torch 2.11.0+cu130, torchvision 0.26.0+cu130,
  numpy 2.1.3, pandas 2.3.3, scikit-learn 1.6.1 (recorded in `verification/model2_val_metrics.json`).
- Package versions were not recorded during the original training and evaluation runs.

## Commands

Validation check (run this first, from the repository root):
```
python -m scripts.evaluate_model2 --checkpoint CHECKPOINT --data-dir DATA_DIR --split-dir SPLIT_DIR --output-dir OUT --split val
```
The test split (`--split test`) has already been evaluated once and must not be re-run for model selection.

Tests:
```
python -m tests.test_model2_results
python -m tests.test_model2_checkpoint
```
