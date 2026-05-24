"""
Feature extraction for synthetic pulsar-network time series.
"""
from __future__ import annotations

import numpy as np


def summarize_network(xyz: np.ndarray, acc: np.ndarray, jerk: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """
    Convert one simulated pulsar network into a compact feature vector.

    The summary uses transparent network statistics so every output can be traced
    back to the generated signal.
    """
    final_acc = acc[-1]
    mean_acc = acc.mean(axis=0)
    std_acc = acc.std(axis=0)
    final_jerk = jerk[-1]

    k = min(10, final_acc.shape[0])
    top_idx = np.argsort(np.abs(final_acc))[-k:]
    top_xyz = xyz[top_idx]

    features = [
        float(final_acc.mean()),
        float(final_acc.std()),
        float(final_acc.max()),
        float(final_acc.min()),
        float(mean_acc.mean()),
        float(std_acc.mean()),
        float(final_jerk.mean()),
        float(final_jerk.std()),
        float(sigma[-1].mean()),
        float(np.linalg.norm(top_xyz.mean(axis=0))),
        *top_xyz.mean(axis=0).tolist(),
        *top_xyz.std(axis=0).tolist(),
    ]
    return np.asarray(features, dtype=float)


def make_dataset(n_samples: int = 240, seed: int = 42, n_pulsars: int = 128):
    """Generate a feature matrix and target matrix."""
    from .synthetic import SynthConfig, sample_subhalo, simulate_time_series, target_vector

    rng = np.random.default_rng(seed)
    cfg = SynthConfig(n_pulsars=n_pulsars)
    X, y = [], []

    for i in range(n_samples):
        sub = sample_subhalo(rng)
        sim = simulate_time_series(cfg, sub, seed=seed + i)
        X.append(summarize_network(sim["xyz_kpc"], sim["acc"], sim["jerk"], sim["sigma"]))
        y.append(target_vector(sub))

    return np.vstack(X), np.vstack(y)
