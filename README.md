# Pulsar Subhalo Inference Pipeline

Synthetic pulsar-timing workflow for estimating compact subhalo parameters from structured timing perturbations.

The project implements a complete, runnable pipeline:

```text
synthetic pulsar network → timing perturbation features → baseline inference model → uncertainty estimate → validation output
```

## What the workflow estimates

The target vector is:

```text
[log10(M / 1e7 Msun), x_kpc, y_kpc, z_kpc]
```

Where:

- `log10(M / 1e7 Msun)` represents the compact mass scale.
- `x_kpc`, `y_kpc`, and `z_kpc` represent the injected subhalo position.

## Method

1. Generate a synthetic pulsar catalog in 3D space.
2. Inject a moving compact mass perturbation.
3. Simulate acceleration-like timing features across the pulsar network.
4. Summarize the network response into transparent statistical features.
5. Train a random-forest ensemble baseline.
6. Report RMSE, MAE, and uncertainty coverage from ensemble dispersion.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python scripts/run_smoke.py
```

The smoke run writes:

```text
results/smoke_result.json
```

## Run tests

```bash
pytest
```

## Repository structure

```text
src/pulsar_subhalo_inference/
  synthetic.py      # pulsar catalog and perturbation generator
  features.py       # feature extraction from network time series
  model.py          # ensemble baseline and uncertainty metrics

scripts/
  run_smoke.py      # end-to-end workflow

tests/
  test_smoke.py     # reproducibility and output checks

docs/
  methodology.md    # model structure and data flow
  validation_plan.md # next validation gates
```

## Assumptions and next steps

The current generator uses a compact acceleration-like perturbation model to support fast iteration. The uncertainty estimate is based on ensemble spread and should be calibrated against stronger baselines in future versions.

Planned extensions:

- Train / validation / test splits across larger trajectory families.
- Calibration curves for uncertainty coverage.
- Baseline comparisons against linear models, MLPs, and temporal graph networks.
- No-subhalo and low-mass ablation cases.
- Unit provenance and stronger physical parameter controls.

## Research workflow

This repository implements a compact synthetic pulsar-timing workflow for subhalo parameter estimation. It generates structured timing signals, extracts features, estimates hidden parameters, quantifies uncertainty, and records validation outputs for repeatable review.
