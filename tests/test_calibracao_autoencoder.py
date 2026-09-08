import os

import pytest
from sklearn.preprocessing import StandardScaler

from fakenumdetect.preprocessamento.ModuleLoaderADBench import load_adbench
from fakenumdetect.ml.ModuleAutoencoder import (
    calibrate_autoencoder,
    reconstruction_error,
    determine_threshold_mad,
)
from fakenumdetect.avaliacao.ModuleMetricas import evaluate

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "4_breastw.npz")


def test_calibrate_autoencoder_end_to_end_breastw():
    """Teste de integracao real: calibra hiperparametros do AE via perda
    de validacao (sem labels), usa threshold mediana+MAD (ver achado
    documentado em test_autoencoder.py) e avalia no teste real."""
    bundle = load_adbench(FIXTURE_PATH)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(bundle.X_train)
    X_val = scaler.transform(bundle.X_val)
    X_test = scaler.transform(bundle.X_test)

    calib = calibrate_autoencoder(
        X_train, X_val,
        param_grid={"hidden_cap": [8, 16, 32], "dropout": [0.0, 0.1]},
        epochs=100, patience=10,
    )
    assert calib["params"]["hidden_cap"] in (8, 16, 32)
    assert calib["params"]["dropout"] in (0.0, 0.1)

    model = calib["model"]
    threshold = determine_threshold_mad(model, X_val, k=3.0)
    test_errors = reconstruction_error(model, X_test)
    result = evaluate(bundle.y_test, test_errors, threshold=threshold)

    # desempenho forte confirmado empiricamente (breastw e um dataset "facil")
    assert result["f1"] > 0.9
    assert result["pr_auc"] > 0.9
