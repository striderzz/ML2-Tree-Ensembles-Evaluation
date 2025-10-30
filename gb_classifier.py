# gb_classifier_fast.py
import os, json, time
import numpy as np
import pandas as pd
from itertools import product
from typing import Tuple, Dict, List

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score

# ----------------------------
# CONFIG
# ----------------------------
DATA_DIR = "all_data"     # folder containing CSVs
OUT_DIR  = "results"      # where outputs go
CLAUSES = [300, 500, 1000, 1500, 1800]
DATA_SIZES = [100, 1000, 5000]
RANDOM_STATE = 42

# Choose one: "16" or "12"
CONFIG_MODE = "12"   # <-- change to "12" for a 12-config grid

if CONFIG_MODE == "16":
    # 4 x 2 x 2 = 16 configs
    PARAM_GRID: Dict[str, List] = {
        "n_estimators":  [100, 200, 300, 400],
        "learning_rate": [0.05, 0.10],
        "max_depth":     [2, 3],
    }
elif CONFIG_MODE == "12":
    # 3 x 2 x 2 = 12 configs
    PARAM_GRID: Dict[str, List] = {
        "n_estimators":  [150, 250, 350],
        "learning_rate": [0.05, 0.10],
        "max_depth":     [2, 3],
    }
else:
    raise ValueError("CONFIG_MODE must be '16' or '12'.")

FIXED_KWARGS = {
    "subsample": 0.9,               # small stochasticity; fixed
    "random_state": RANDOM_STATE,
}

# ----------------------------
# HELPERS
# ----------------------------
def _looks_like_header(cols) -> bool:
    numericish = 0
    for c in cols:
        try:
            float(c); numericish += 1
        except Exception:
            pass
    return numericish < 0.5 * len(cols)

def load_xy_smart(csv_path: str) -> Tuple[pd.DataFrame, pd.Series]:
    probe = pd.read_csv(csv_path, nrows=1)
    use_header = _looks_like_header(probe.columns)
    df = pd.read_csv(csv_path, header=0 if use_header else None)
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]
    return X, y

def align_splits(X_tr: pd.DataFrame, X_val: pd.DataFrame, X_test: pd.DataFrame):
    all_cols = list(pd.Index(X_tr.columns).union(X_val.columns).union(X_test.columns))
    def _reindex(M): return M.reindex(columns=all_cols, fill_value=0)
    return _reindex(X_tr), _reindex(X_val), _reindex(X_test)

def tune_with_validation(X_tr: np.ndarray, y_tr: np.ndarray,
                         X_val: np.ndarray, y_val: np.ndarray):
    keys = list(PARAM_GRID.keys())
    values_list = [PARAM_GRID[k] for k in keys]
    best_params, best_f1 = None, -1.0
    tried = 0

    for vals in product(*values_list):
        params = dict(zip(keys, vals))
        clf = GradientBoostingClassifier(**FIXED_KWARGS, **params)
        clf.fit(X_tr, y_tr)
        pred_val = clf.predict(X_val)
        f1 = f1_score(y_val, pred_val, average="macro")
        tried += 1
        if f1 > best_f1:
            best_f1 = f1
            best_params = params
    return best_params, best_f1, tried

# ----------------------------
# MAIN
# ----------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []

    for c in CLAUSES:
        for d in DATA_SIZES:
            tag = f"c{c}_d{d}"
            train_path = os.path.join(DATA_DIR, f"train_c{c}_d{d}.csv")
            valid_path = os.path.join(DATA_DIR, f"valid_c{c}_d{d}.csv")
            test_path  = os.path.join(DATA_DIR, f"test_c{c}_d{d}.csv")

            missing = [p for p in (train_path, valid_path, test_path) if not os.path.exists(p)]
            if missing:
                print(f"[SKIP] Missing file(s) for {tag}: " + ", ".join(os.path.basename(m) for m in missing))
                continue

            print(f"\n=== Dataset {tag} ===")

            # Load and align
            X_tr_df, y_tr = load_xy_smart(train_path)
            X_val_df, y_val = load_xy_smart(valid_path)
            X_test_df, y_test = load_xy_smart(test_path)
            X_tr_df, X_val_df, X_test_df = align_splits(X_tr_df, X_val_df, X_test_df)

            # To numpy
            X_tr, X_val, X_test = X_tr_df.to_numpy(), X_val_df.to_numpy(), X_test_df.to_numpy()
            y_tr, y_val, y_test = np.asarray(y_tr), np.asarray(y_val), np.asarray(y_test)

            # Tune
            t0 = time.perf_counter()
            best_params, best_val_f1, tried = tune_with_validation(X_tr, y_tr, X_val, y_val)
            t1 = time.perf_counter()
            print(f"Tried {tried} configs; best VALID F1={best_val_f1:.4f}")
            print("Best params:", {**best_params, **{"subsample": FIXED_KWARGS["subsample"]}})

            # Retrain on train+valid
            X_tr_full = np.vstack([X_tr, X_val])
            y_tr_full = np.concatenate([y_tr, y_val])

            final_clf = GradientBoostingClassifier(**FIXED_KWARGS, **best_params)
            final_clf.fit(X_tr_full, y_tr_full)

            # Evaluate on test
            y_pred = final_clf.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average="macro")
            print(f"Test Acc: {acc:.4f} | Test F1: {f1:.4f}")

            record_params = {**best_params, "subsample": FIXED_KWARGS["subsample"]}
            rows.append({
                "dataset": tag,
                "best_params": json.dumps(record_params),
                "valid_f1_macro": round(float(best_val_f1), 6),
                "test_accuracy": round(float(acc), 6),
                "test_f1_macro": round(float(f1), 6),
                "configs_tried": tried,
                "tune_seconds": round(t1 - t0, 3),
            })

    # Save + pretty print
    if rows:
        out_df = pd.DataFrame(rows).sort_values(by=["dataset"]).reset_index(drop=True)
        csv_path = os.path.join(OUT_DIR, "gradient_boosting_results.csv")
        out_df.to_csv(csv_path, index=False)

        def _params_to_str(s: str) -> str:
            p = json.loads(s)
            order = ["n_estimators","learning_rate","max_depth","subsample"]
            items = [f"{k}={p[k]}" for k in order if k in p]
            items += [f"{k}={v}" for k, v in p.items() if k not in order]
            return ", ".join(items)

        display_df = out_df.copy()
        display_df["best_params"] = display_df["best_params"].apply(_params_to_str)
        pd.set_option("display.max_colwidth", 140)
        pd.set_option("display.width", 200)

        print("\n=== Summary: Gradient Boosting (train+valid → test) ===")
        print(display_df.rename(columns={
            "dataset": "Dataset",
            "best_params": "Best Params",
            "valid_f1_macro": "Valid F1",
            "test_accuracy": "Test Acc",
            "test_f1_macro": "Test F1",
            "configs_tried": "Tried",
            "tune_seconds": "Tune (s)"
        }).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

        print(f"\nSaved CSV → {csv_path}")
    else:
        print("\nNo datasets were processed. Check file names/paths.")

if __name__ == "__main__":
    main()
