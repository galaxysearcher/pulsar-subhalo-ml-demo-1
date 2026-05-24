from pulsar_subhalo_inference.features import make_dataset
from pulsar_subhalo_inference.model import train_baseline


def test_dataset_shapes():
    X, y = make_dataset(n_samples=12, seed=1, n_pulsars=24)
    assert X.shape[0] == 12
    assert y.shape == (12, 4)
    assert X.shape[1] >= 10


def test_baseline_training_runs():
    X, y = make_dataset(n_samples=40, seed=2, n_pulsars=32)
    result = train_baseline(X, y, seed=2)
    assert result.metrics["n_train"] == 30
    assert result.metrics["n_test"] == 10
    assert "rmse_log10_mass_ratio" in result.metrics
    assert len(result.example_prediction["prediction"]) == 4
