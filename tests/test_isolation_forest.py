import numpy as np
import pytest

from fakenumdetect.ml.ModuleIsolationForest import (
    build_isolation_forest,
    fit_isolation_forest,
    predict_anomaly_labels,
    anomaly_suspicion_score,
)


@pytest.fixture
def synthetic_data():
    """Dados sinteticos: cluster normal + alguns outliers evidentes.

    Usado SOMENTE para validar que o pipeline funciona mecanicamente.
    Nao representa os datasets reais do projeto.
    """
    rng = np.random.default_rng(42)
    normal = rng.normal(loc=50, scale=2, size=(200, 1))
    outliers = np.array([[150.0], [160.0], [-40.0]])
    X = np.vstack([normal, outliers])
    outlier_idx = np.arange(len(normal), len(normal) + len(outliers))
    return X, outlier_idx


def test_build_isolation_forest_default_params():
    model = build_isolation_forest()
    assert model.n_estimators == 100
    assert model.random_state == 42


def test_fit_and_predict_labels(synthetic_data):
    X, outlier_idx = synthetic_data
    model = build_isolation_forest(contamination=0.02, random_state=42)
    fit_isolation_forest(model, X)

    labels = predict_anomaly_labels(model, X)
    assert set(np.unique(labels)).issubset({-1, 1})

    # ao menos os outliers evidentes devem ser marcados como anomalia (-1)
    assert (labels[outlier_idx] == -1).sum() >= 2


def test_anomaly_suspicion_score_range(synthetic_data):
    X, outlier_idx = synthetic_data
    model = build_isolation_forest(contamination=0.02, random_state=42)
    fit_isolation_forest(model, X)

    scores = anomaly_suspicion_score(model, X)
    assert scores.min() >= 0.0
    assert scores.max() <= 1.0

    # outliers evidentes devem ter score de suspeicao mais alto que a media geral
    assert scores[outlier_idx].mean() > scores.mean()


def test_fit_accepts_1d_input():
    rng = np.random.default_rng(0)
    X = rng.normal(size=50)
    model = build_isolation_forest(random_state=0)
    fit_isolation_forest(model, X)
    labels = predict_anomaly_labels(model, X)
    assert len(labels) == 50