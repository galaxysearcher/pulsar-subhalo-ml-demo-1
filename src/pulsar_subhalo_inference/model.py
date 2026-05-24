"""
Baseline ensemble model and validation metrics.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split


TARGET_NAMES = ["log10_mass_ratio", "x_kpc", "y_kpc", "z_kpc"]


@dataclass
class TrainResult:
    """Training metrics and one representative prediction."""
    metrics: Dict[str, float]
    example_prediction: Dict[str, list]


def _tree_predictions(model: RandomForestRegressor, X: np.ndarray) -> np.ndarray:
    """Return predictions from every tree in the ensemble."""
    return np.stack([tree.predict(X) for tree in model.estimators_], axis=0)


def train_baseline(X: np.ndarray, y: np.ndarray, seed: int = 42) -> TrainResult:
    """Train an ensemble baseline and compute error and coverage metrics."""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=seed)

    model = RandomForestRegressor(
        n_estimators=80,
        min_samples_leaf=2,
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred, multioutput="raw_values"))
    mae = mean_absolute_error(y_test, y_pred, multioutput="raw_values")

    trees = _tree_predictions(model, X_test)
    sigma = trees.std(axis=0) + 1e-9
    abs_err = np.abs(y_pred - y_test)

    coverage_1sigma = (abs_err <= sigma).mean(axis=0)
    coverage_2sigma = (abs_err <= 2.0 * sigma).mean(axis=0)

    metrics = {}
    for i, name in enumerate(TARGET_NAMES):
        metrics[f"rmse_{name}"] = float(rmse[i])
        metrics[f"mae_{name}"] = float(mae[i])
        metrics[f"coverage_1sigma_{name}"] = float(coverage_1sigma[i])
        metrics[f"coverage_2sigma_{name}"] = float(coverage_2sigma[i])

    metrics["n_train"] = int(X_train.shape[0])
    metrics["n_test"] = int(X_test.shape[0])

    example = {
        "target_names": TARGET_NAMES,
        "truth": y_test[0].round(4).tolist(),
        "prediction": y_pred[0].round(4).tolist(),
        "uncertainty_sigma": sigma[0].round(4).tolist(),
    }
    return TrainResult(metrics=metrics, example_prediction=example)
