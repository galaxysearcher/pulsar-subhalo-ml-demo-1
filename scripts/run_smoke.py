from __future__ import annotations

import json
from pathlib import Path

from pulsar_subhalo_inference.features import make_dataset
from pulsar_subhalo_inference.model import train_baseline


def main() -> None:
    X, y = make_dataset(n_samples=120, seed=7, n_pulsars=96)
    result = train_baseline(X, y, seed=7)

    out = {
        "run": "pulsar-subhalo-inference-smoke",
        "model": "RandomForestRegressor ensemble baseline",
        "metrics": result.metrics,
        "example_prediction": result.example_prediction,
        "assumptions": [
            "Synthetic acceleration-like perturbation model",
            "Tree-ensemble dispersion used as the current uncertainty estimate",
            "Fast smoke-run configuration for repeatable local validation"
        ],
    }

    Path("results").mkdir(exist_ok=True)
    Path("results/smoke_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
