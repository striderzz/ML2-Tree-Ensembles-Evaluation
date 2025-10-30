# bagging_dt_bagonly.py
import os
import json
import time
import numpy as np
import pandas as pd
from itertools import product
from typing import Tuple, Dict, List, Any

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import accuracy_score, f1_score

# ----------------------------
# CONFIG
# ----------------------------
DATA_DIR = "all_data"
OUT_DIR  = "results"
CLAUSES = [300, 500, 1000, 1500, 1800]
DATA_SIZES = [100, 1000, 5000]
RANDOM_STATE = 42
N_JOBS = -1  # parallelize across estimators

# (Optional) If you already chose best DT params earlier, paste them here:
# e.g., BASE_TREE_PARAMS = {"criterion":"gini","splitter":"best","max_depth":None,"min_samples_split":2,"min_samples_leaf":1}
BASE_TREE_PARAMS: Dict[str, Any] = {}  # keep empty to use sklearn defaults

# Tune ONLY Bagging hyperparameters
BAG_GRID: Dict[str, List[Any]] = {
    "n_estimators": [50, 100, 200],
    "max_samples": [0.5, 0.75, 1.0],
    "max_features": [0.5, 0.75, 1.0],
    "bootstrap": [True],               # keep True so OOB is available
    "bootstrap_features": [False, True],
    "oob_score": [False, True],        # valid only when bootstrap=True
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

def _valid_bag_combo(b: Dict[str, Any]) -> bool:
    if b.get("oob_score", False) and not b.get("bootstrap", True):
        return False
    return True

def tune_bagging_only(
    X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray
):
    best, best_f1, tried = None, -1.0, 0
    keys = list(BAG_GRID.keys())
    vals = [BAG_GRID[k] for k in keys]

    base_tree = DecisionTreeClassifier(random_state=RANDOM_STATE, **BASE_TREE_PARAMS)

    for v in product(*vals):
        bag_params = dict(zip(keys, v))
        if not _valid_bag_combo(bag_params):
            continue

        clf = BaggingClassifier(
            estimator=base_tree,
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
            **bag_params
        )
        clf.fit(X_tr, y_tr)
        pred_val = clf.predict(X_val)
        f1 = f1_score(y_val, pred_val, average="macro")

        tried += 1
        if f1 > best_f1:
            best_f1 = f1
            best = bag_params

    return best, best_f1, tried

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
            test_path  = os.path.join(DATA_DIR,  f"test_c{c}_d{d}.csv")

            missing = [p for p in (train_path, valid_path, test_path) if not os.path.exists(p)]
            if missing:
                print(f"[SKIP] Missing file(s) for {tag}: " + ", ".join(os.path.basename(m) for m in missing))
                continue

            print(f"\n=== Dataset {tag} ===")

            # Load & align
            X_tr_df, y_tr = load_xy_smart(train_path)
            X_val_df, y_val = load_xy_smart(valid_path)
            X_test_df, y_test = load_xy_smart(test_path)
            X_tr_df, X_val_df, X_test_df = align_splits(X_tr_df, X_val_df, X_test_df)

            # To numpy
            X_tr, X_val, X_test = X_tr_df.to_numpy(), X_val_df.to_numpy(), X_test_df.to_numpy()
            y_tr, y_val, y_test = np.asarray(y_tr), np.asarray(y_val), np.asarray(y_test)

            # Tune ONLY bagging
            t0 = time.perf_counter()
            best_bag, best_val_f1, tried = tune_bagging_only(X_tr, y_tr, X_val, y_val)
            t1 = time.perf_counter()

            print(f"Tried {tried} bagging configs; best VALID F1={best_val_f1:.4f}")
            print("Best Bagging params:", best_bag)
            print("Fixed Tree params  :", {"random_state": RANDOM_STATE, **BASE_TREE_PARAMS} if BASE_TREE_PARAMS else "sklearn defaults")

            # Retrain on train+valid with best bagging params
            X_tr_full = np.vstack([X_tr, X_val])
            y_tr_full = np.concatenate([y_tr, y_val])

            base_tree = DecisionTreeClassifier(random_state=RANDOM_STATE, **BASE_TREE_PARAMS)
            final_clf = BaggingClassifier(
                estimator=base_tree,
                random_state=RANDOM_STATE,
                n_jobs=N_JOBS,
                **best_bag
            )
            final_clf.fit(X_tr_full, y_tr_full)

            # Evaluate on test
            y_pred = final_clf.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average="macro")
            print(f"Test Accuracy: {acc:.4f} | Test F1 (macro): {f1:.4f}")

            rows.append({
                "dataset": tag,
                "fixed_tree_params": json.dumps(BASE_TREE_PARAMS if BASE_TREE_PARAMS else {"sklearn_defaults": True}),
                "best_bagging_params": json.dumps(best_bag),
                "valid_f1_macro": round(float(best_val_f1), 6),
                "test_accuracy": round(float(acc), 6),
                "test_f1_macro": round(float(f1), 6),
                "tune_seconds": round(t1 - t0, 3),
                "configs_tried": tried,
            })

    # Save + pretty print
    if rows:
        out_df = pd.DataFrame(rows).sort_values(by=["dataset"]).reset_index(drop=True)
        csv_path = os.path.join(OUT_DIR, "bagging_results.csv")
        out_df.to_csv(csv_path, index=False)

        def _fmt_params(d: dict, order: List[str]) -> str:
            return ", ".join([f"{k}={d[k]}" for k in order if k in d] +
                             [f"{k}={v}" for k, v in d.items() if k not in order])

        display_df = out_df.copy()
        display_df["best_bagging_params"] = display_df["best_bagging_params"].apply(
            lambda s: _fmt_params(json.loads(s),
                ["n_estimators","max_samples","max_features","bootstrap","bootstrap_features","oob_score"])
        )
        display_df["fixed_tree_params"] = display_df["fixed_tree_params"].apply(
            lambda s: _fmt_params(json.loads(s), ["criterion","splitter","max_depth","min_samples_split","min_samples_leaf","sklearn_defaults"])
        )

        pd.set_option("display.max_colwidth", 160)
        pd.set_option("display.width", 220)

        print("\n=== Summary: Bagging over fixed DecisionTree (train+valid → test) ===")
        print(display_df.rename(columns={
            "dataset": "Dataset",
            "fixed_tree_params": "Fixed Tree Params",
            "best_bagging_params": "Best Bagging Params",
            "valid_f1_macro": "Valid F1 (macro)",
            "test_accuracy": "Test Acc",
            "test_f1_macro": "Test F1 (macro)",
            "configs_tried": "Tried",
            "tune_seconds": "Tune (s)",
        }).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

        print(f"\nSaved CSV → {csv_path}")
    else:
        print("\nNo datasets were processed. Check file names/paths.")

if __name__ == "__main__":
    main()
