# ML Workflow with Git and DVC

Binary classification project on the UCI Breast Cancer Wisconsin dataset using Git for version control and DVC with Azure Blob Storage for data versioning and pipeline reproducibility.

## Project Structure

```text
data/raw/         # Raw dataset tracked by DVC (dataset.csv.dvc)
data/processed/   # Split and scaled train/test sets (DVC outputs)
models/           # Trained model artifact (model.joblib, DVC output)
src/preprocess.py # Stratified 80/20 split and StandardScaler
src/train.py      # LogisticRegression training and evaluation
.dvc/config       # Public read-only HTTPS DVC remote
dvc.yaml          # Pipeline stage definitions
dvc.lock          # Dependency and output hashes
metrics.json      # Evaluation metrics
requirements.txt  # Python dependencies
```

## Setup

```bash
git clone [https://github.com/kMilos123/lab10_repo.git](https://github.com/kMilos123/lab10_repo.git)
cd lab10_repo
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data Versioning

Dataset: UCI Breast Cancer Wisconsin (Diagnostic) loaded via `scikit-learn` (30 numerical features, binary `target`).

DVC remote: Public read-only Azure Blob Storage container (`https://lab10dvckm2026.blob.core.windows.net/dvc-storage`) configured in `.dvc/config` for anonymous `dvc pull`.

| Version | Git Tag | Rows | Columns | Change |
| :--- | :--- | :---: | :---: | :--- |
| v1 | `data-v1` | 569 | 31 | Original dataset |
| v2 | `data-v2` | 495 | 31 | Removed 74 outlier rows (any feature `abs(z) > 3`) |

Switch dataset version:

```bash
git checkout data-v1 -- data/raw/dataset.csv.dvc
dvc pull
```

## Git Branching

- `main`: stable project branch
- `dev`: integration branch created from `main`
- `feature/preprocessing`: added `src/preprocess.py`
- `feature/model-training`: added `src/train.py`

Feature branches were merged into `dev`, and `dev` into `main`, using `git merge --no-ff` to preserve branch history.

## DVC Pipeline

Defined in `dvc.yaml`:
1. `preprocess`: runs `python src/preprocess.py` (`random_state=42`, `StandardScaler` fit on train only) -> outputs `data/processed/train.csv`, `data/processed/test.csv`.
2. `train`: runs `python src/train.py` (`LogisticRegression(C=0.5, max_iter=1000, random_state=42)`) -> outputs `models/model.joblib`, `metrics.json`.

`dvc repro` execution behavior:
- **Run 1 (initial):** executed `preprocess` and `train`, generating `dvc.lock`.
- **Run 2 (no changes):** skipped both stages (all hashes matched `dvc.lock`).
- **Run 3 (updated `C=0.5` in `src/train.py`):** skipped `preprocess`, re-executed only `train`.

## Experiments

| Experiment | Git Tag | Dataset | Train / Test | Accuracy | Precision | Recall | F1 Score |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Experiment 1 | `experiment-v1` | `data-v1` (569) | 455 / 114 | 0.9825 | 0.9861 | 0.9861 | 0.9861 |
| Experiment 2 | `experiment-v2` | `data-v2` (495) | 396 / 99 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

Removing 74 extreme-outlier rows increased test accuracy from 0.9825 to 1.0000 on the resulting 99-sample test split.

## Reproducing Experiments

Experiment 1:

```bash
git checkout experiment-v1
dvc pull
dvc repro --force
dvc metrics show
git diff metrics.json
```

Experiment 2:

```bash
git restore .
git checkout experiment-v2
dvc pull
dvc repro --force
dvc metrics show
git diff metrics.json
```

Empty output from `git diff metrics.json` confirms identical reproduced metrics for both tags.
