# Validation Plan

## Current validation

The current repository includes:

- deterministic synthetic generation through fixed seeds
- unit tests for dataset shape and baseline training
- a smoke-run script that writes metrics to `results/smoke_result.json`
- uncertainty coverage metrics for each target dimension

## Next validation gates

1. **Dataset split discipline**  
   Add train, validation, and held-out test splits across larger trajectory families.

2. **Ablation cases**  
   Add no-subhalo, low-mass, high-noise, sparse-pulsar, and shifted-observer cases.

3. **Uncertainty calibration**  
   Add reliability curves, expected calibration error, and coverage acceptance thresholds.

4. **Model comparison**  
   Compare linear regression, random forest, MLP, and temporal graph networks.

5. **Physics controls**  
   Make units, perturbation constants, cadence, noise, and geometry configurable.

6. **Result figures**  
   Generate prediction-vs-truth plots and coverage plots from the smoke result.

7. **Continuous validation**  
   Add a GitHub Actions workflow for the smoke test and unit tests.

## Decision criteria for the next version

A stronger version should show stable performance across multiple random seeds, improved uncertainty coverage, and clear behavior on ablation cases.
