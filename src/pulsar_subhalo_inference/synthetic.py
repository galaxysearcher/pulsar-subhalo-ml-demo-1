"""
Synthetic pulsar-timing perturbation generator.

The module creates a pulsar catalog, injects a moving compact mass perturbation,
and returns acceleration-like time-series features for inference experiments.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict

import numpy as np


@dataclass(frozen=True)
class SubhaloParams:
    """Parameters for one injected synthetic subhalo."""
    log10_mass_ratio: float = 0.0
    pos_kpc: np.ndarray = field(default_factory=lambda: np.array([0.5, 0.3, 0.1], dtype=float))
    vel_kpc_per_year: np.ndarray = field(default_factory=lambda: np.array([0.02, -0.01, 0.0], dtype=float))


@dataclass(frozen=True)
class SynthConfig:
    """Simulation controls."""
    n_pulsars: int = 128
    years: int = 8
    cadence_days: int = 30
    noise_sigma: float = 2e-10
    box_kpc: float = 5.0


def generate_catalog(cfg: SynthConfig, seed: int) -> np.ndarray:
    """Generate pulsar positions in a cubic kpc-scale volume."""
    rng = np.random.default_rng(seed)
    return rng.uniform(-cfg.box_kpc, cfg.box_kpc, size=(cfg.n_pulsars, 3))


def sample_subhalo(rng: np.random.Generator) -> SubhaloParams:
    """Sample one compact mass configuration for a synthetic run."""
    log10_mass_ratio = rng.uniform(-0.5, 0.7)
    pos = rng.uniform(-1.5, 1.5, size=3)
    vel = rng.normal(0.0, 0.02, size=3)
    return SubhaloParams(log10_mass_ratio=log10_mass_ratio, pos_kpc=pos, vel_kpc_per_year=vel)


def simulate_time_series(cfg: SynthConfig, sub: SubhaloParams, seed: int) -> Dict[str, np.ndarray]:
    """Simulate pulsar-network response for one injected subhalo."""
    rng = np.random.default_rng(seed)
    steps = int((cfg.years * 365) // cfg.cadence_days)
    xyz = generate_catalog(cfg, seed=seed + 1000)
    acc = np.zeros((steps, cfg.n_pulsars), dtype=float)
    sigma = np.full_like(acc, cfg.noise_sigma)

    mass_msun = 1e7 * (10 ** sub.log10_mass_ratio)
    for t in range(steps):
        year = t * cfg.cadence_days / 365.0
        pos = sub.pos_kpc + sub.vel_kpc_per_year * year
        r_vecs = xyz - pos
        r_norm = np.linalg.norm(r_vecs, axis=1) + 1e-6

        signal = (4.302e-6 * mass_msun) / (r_norm ** 2)
        seasonal = 1e-10 * math.sin(2 * math.pi * t / 24.0)
        acc[t] = signal + seasonal + rng.normal(0.0, cfg.noise_sigma, size=cfg.n_pulsars)

    jerk = np.gradient(acc, axis=0) / (cfg.cadence_days / 365.0)
    return {"xyz_kpc": xyz, "acc": acc, "sigma": sigma, "jerk": jerk}


def target_vector(sub: SubhaloParams) -> np.ndarray:
    """Return the model target vector."""
    return np.array([sub.log10_mass_ratio, *sub.pos_kpc], dtype=float)
