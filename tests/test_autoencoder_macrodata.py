import os

import pytest
from sklearn.preprocessing import StandardScaler

from fakenumdetect.preprocessamento.ModuleLoaderMacrOData import load_macrodata
from fakenumdetect.preprocessamento.ModuleDatasetBundle import split_train_for_pseudo_validation
from fakenumdetect.ml.ModuleAutoencoder import (
    calibrate_autoencoder,
    reconstruction_error,
    determine_threshold_mad,
)
from fakenumdetect.avaliacao.ModuleMetricas import evaluate

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "AcademicAnomaly.npz")


@pytest.fixture
def bundle():
    return load_macrodata(FIXTURE_PATH)


def test_calibrate_autoencoder_macrodata_end_to_end(bundle):
    """Teste de integracao real: MacrOData nao tem validacao propria,
    entao usamos pseudo-validacao (mesma solucao adotada para o Isolation
    Forest). Achado documentado: o Autoencoder supera o Isolation Forest
    neste dataset especifico (F1 ~0.59 vs ~0.40, PR-AUC ~0.81 vs ~0.76) --
    ver results/results_autoencoder.jsonl e results_isolation_forest.jsonl
    para o comparativo completo."""
    train_sub_idx, pseudo_val_idx = split_train_for_pseudo_validation(
        len(bundle.train_idx), val_fraction=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_sub = scaler.fit_transform(bundle.X_train[train_sub_idx])
    X_pseudo_val = scaler.transform(bundle.X_train[pseudo_val_idx])
    X_test = scaler.transform(bundle.X_test)

    calib = calibrate_autoencoder(
        X_train_sub, X_pseudo_val,
        param_grid={"hidden_cap": [16, 32, 64], "dropout": [0.0, 0.1]},
        epochs=100, patience=10,
    )
    model = calib["model"]

    threshold = determine_threshold_mad(model, X_pseudo_val, k=3.0)
    test_errors = reconstruction_error(model, X_test)
    result = evaluate(bundle.y_test, test_errors, threshold=threshold)

    # faixa confirmada empiricamente, melhor que o IF neste dataset, mas
    # ainda bem abaixo do desempenho no breastw (dataset mais dificil)
    assert result["pr_auc"] > 0.6
    assert 0.0 <= result["f1"] <= 1.0
