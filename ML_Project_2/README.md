
---

# ML Project 2 — Tree & Ensemble Classifiers

Simple, reproducible experiments on CNF-generated datasets and MNIST using four classifiers:

* Decision Tree
* Bagging (Decision Trees)
* Random Forest
* Gradient Boosting (or HistGradientBoosting where noted)

All CNF datasets live in `all_data/`. Per-model results are written to `results/`. MNIST baselines live in `mnist_ml.py` and write to `mnist_results/`.

---

## Project Structure

```
ML_Project_2/
├─ all_data/                      # train/valid/test CSVs (features + label as last column)
├─ results/                       # CSV outputs for CNF experiments
│  ├─ decision_tree_results.csv
│  ├─ bagging_results.csv
│  ├─ random_forest_results.csv
│  └─ gradient_boosting_results.csv
├─ mnist_results/                 # created automatically for MNIST results
│  └─ results.csv
├─ dt_classifier.py               # Decision Tree runner
├─ bagging_dt_classifier.py       # Bagging (Decision Trees) runner
├─ rf_classifier.py               # Random Forest runner
├─ gb_classifier.py               # Gradient Boosting runner
├─ mnist_ml.py                    # MNIST defaults-only baselines (all four models)
└─ requirements.txt               # pandas, scikit-learn, numpy
```

---

## Setup

> Python 3.10+ recommended.

### 1) Create & activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv venv
.\venv\Scripts\Activate
```

**macOS / Linux (bash/zsh):**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

---

## Run the CNF Experiments (datasets in `all_data/`)

Each script reads the `train_c{i}_d{j}.csv`, `valid_c{i}_d{j}.csv`, and `test_c{i}_d{j}.csv` files (label is the last column), runs the model, and saves metrics to `results/`.

```bash
# Decision Tree
python dt_classifier.py

# Bagging (Decision Trees)
python bagging_dt_classifier.py

# Random Forest
python rf_classifier.py

# Gradient Boosting
python gb_classifier.py
```

**Outputs (CSV in `results/`):**

* `decision_tree_results.csv`
* `bagging_results.csv`
* `random_forest_results.csv`
* `gradient_boosting_results.csv`

Each row typically includes the dataset tag (e.g., `c500_d100`), best hyperparameters (if tuning was used), validation metric used for selection, and **test** accuracy/F1 as required.

---

## Run MNIST Baselines (no tuning)

`mnist_ml.py` downloads MNIST via OpenML, normalizes to `[0,1]`, uses the canonical split (60k train / 10k test), trains **all four** classifiers with default settings, and writes accuracies.

```bash
python mnist_ml.py
```

**Output:**

* CSV at `mnist_results/results.csv` with model name and **test classification accuracy**.

---

## Notes

* Place all CNF CSVs inside `all_data/` before running the CNF scripts.
* Results folders are created automatically if missing.
* Random seeds are set inside scripts where relevant for reproducibility (when tuning was used).
* If you only need MNIST defaults, you can run just `mnist_ml.py`.

---

## Requirements

`requirements.txt` (example):

```
pandas>=2.0
scikit-learn>=1.3
numpy>=1.24
```

---

## Reproducibility Tips

* Keep `all_data/` filenames consistent with the `train_c{i}_d{j}.csv / valid_c{i}_d{j}.csv / test_c{i}_d{j}.csv` pattern.
* If you modify hyperparameter grids, record them in your report and re-run each script for a clean set of results.
* Commit the `results/*.csv` and `mnist_results/results.csv` so others can compare without re-running.
