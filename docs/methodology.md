# Methodology

## Objective

Estimate a compact subhalo parameter vector from synthetic pulsar-network timing perturbations.

```text
[log10(M / 1e7 Msun), x_kpc, y_kpc, z_kpc]
```

## Data flow

1. A pulsar catalog is sampled in a cubic kpc-scale volume.
2. A compact mass is sampled with position, velocity, and mass-scale parameters.
3. The generator computes acceleration-like perturbation signals at each pulsar across time.
4. First-difference dynamics are represented through a jerk-like feature.
5. Network-level summary statistics are extracted from the strongest affected pulsars.
6. A random-forest ensemble estimates the target vector.
7. Ensemble dispersion is reported as the current uncertainty estimate.

## Feature families

- Final network acceleration summary
- Mean and variance across the time series
- Jerk summary at the final time step
- Measurement-noise summary
- Spatial statistics of the strongest affected pulsars

## Metrics

The smoke run reports:

- RMSE per target dimension
- MAE per target dimension
- 1-sigma coverage per target dimension
- 2-sigma coverage per target dimension
- One representative prediction with truth and uncertainty values

## Interpretation

The current workflow is designed to make the inference path inspectable. The next technical step is calibration: compare the ensemble dispersion against empirical error distributions and add coverage gates that can fail when uncertainty is overconfident.
