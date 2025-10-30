"""
Run tuned classifiers on MNIST and save test classification accuracy to mnist_results/results.csv
"""

import os
import json
import warnings
from itertools import product
import numpy as np
import pandas as pd

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score

RANDOM_STATE = 42
OUT_CSV = "mnist_results/results.csv"

def load_mnist():
    print("Downloading MNIST from OpenML (first run may take a minute)...")
    X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
    X = X.astype(np.float32) / 255.0
    y = y.astype(np.int64)

    X_train, X_test = X[:60000], X[60000:]
    y_train, y_test = y[:60000], y[60000:]

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=10000, random_state=RANDOM_STATE, stratify=y_train
    )
    return X_tr, X_val, X_test, y_tr, y_val, y_test, X_train, y_train


def grid_dicts(param_grid):
    keys = list(param_grid.keys())
    vals = [param_grid[k] for k in keys]
    return [dict(zip(keys, combo)) for combo in product(*vals)]


def fit_predict_score(clf, X_tr, y_tr, X_val, y_val):
    clf.fit(X_tr, y_tr)
    pred = clf.predict(X_val)
    return accuracy_score(y_val, pred)


def tune_and_eval(model_name, base_builder, param_grid, X_tr, y_tr, X_val, y_val, X_train_full, y_train_full, X_test, y_test):
    configs = grid_dicts(param_grid)
    best_params, best_val = None, -1.0

    for params in configs:
        clf = base_builder(**params)
        val_acc = fit_predict_score(clf, X_tr, y_tr, X_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_params = params

    best_clf = base_builder(**best_params)
    best_clf.fit(X_train_full, y_train_full)
    test_acc = accuracy_score(y_test, best_clf.predict(X_test))

    print(f"{model_name}: Test Accuracy = {test_acc:.4f}")
    return {"model": model_name, "test_accuracy": float(test_acc)}


def main():
    warnings.filterwarnings("ignore")

    X_tr, X_val, X_test, y_tr, y_val, y_test, X_train_full, y_train_full = load_mnist()

    # Decision Tree
    dt_grid = {
        "criterion": ["gini", "entropy"],
        "max_depth": [10, 20, None],
        "min_samples_split": [2, 10],
    }
    def dt_builder(**params):
        return DecisionTreeClassifier(random_state=RANDOM_STATE, **params)

    # Bagging (DecisionTree base)
    def bag_builder(**params):
        dt = DecisionTreeClassifier(random_state=RANDOM_STATE)
        try:
            return BaggingClassifier(estimator=dt, random_state=RANDOM_STATE, n_jobs=-1, **params)
        except TypeError:
            return BaggingClassifier(base_estimator=dt, random_state=RANDOM_STATE, n_jobs=-1, **params)

    bag_grid = {
        "n_estimators": [50, 100, 200],
        "max_samples": [0.5, 1.0],
        "bootstrap": [True, False],
    }

    # Random Forest
    rf_grid = {
        "n_estimators": [100, 200, 400],
        "max_depth": [None, 20],
        "max_features": ["sqrt", 0.5],
    }
    def rf_builder(**params):
        return RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **params)

    # HistGradientBoosting
    hgb_grid = {
        "learning_rate": [0.05, 0.10, 0.20],
        "max_depth": [None, 6],
        "max_iter": [150, 300],
    }
    def hgb_builder(**params):
        return HistGradientBoostingClassifier(early_stopping=False, random_state=RANDOM_STATE, **params)

    results = []
    results.append(tune_and_eval("DecisionTree", dt_builder, dt_grid, X_tr, y_tr, X_val, y_val, X_train_full, y_train_full, X_test, y_test))
    results.append(tune_and_eval("Bagging(DecisionTree)", bag_builder, bag_grid, X_tr, y_tr, X_val, y_val, X_train_full, y_train_full, X_test, y_test))
    results.append(tune_and_eval("RandomForest", rf_builder, rf_grid, X_tr, y_tr, X_val, y_val, X_train_full, y_train_full, X_test, y_test))
    results.append(tune_and_eval("HistGradientBoosting", hgb_builder, hgb_grid, X_tr, y_tr, X_val, y_val, X_train_full, y_train_full, X_test, y_test))

    df = pd.DataFrame(results).sort_values("test_accuracy", ascending=False).reset_index(drop=True)

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    print("\n=== Final Test Classification Accuracy (MNIST 10K) ===")
    print(df.to_string(index=False))
    print(f"\nSaved results CSV to: {OUT_CSV}")


if __name__ == "__main__":
    main()
