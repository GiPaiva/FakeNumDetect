import os

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from fakenumdetect.pontuacao.ModuleScoreUnificado import (
    normalize_score,
    unified_score_average,
    unified_score_weighted,
)
from fakenumdetect.preprocessamento.ModuleLoaderADBench import load_adbench
from fakenumdetect.ml.ModuleIsolationForest import calibrate_isolation_forest, raw_suspicion_score
from fakenumdetect.ml.ModuleAutoencoder import calibrate_autoencoder, reconstruction_error
from fakenumdetect.estatisticas.ModuleBenford import benford_record_suspicion_score
from fakenumdetect.avaliacao.ModuleMetricas import evaluate

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "4_breastw.npz")


def test_normalize_score_range():
    score = np.array([5.0, 10.0, 15.0, 20.0])
    normalized = normalize_score(score)
    assert normalized.min() == 0.0
    assert normalized.max() == 1.0


def test_normalize_score_constant_returns_zeros():
    score = np.array([3.0, 3.0, 3.0])
    normalized = normalize_score(score)
    assert (normalized == 0.0).all()


def test_unified_score_average_basic():
    s1 = np.array([0.0, 1.0])
    s2 = np.array([1.0, 0.0])
    combined = unified_score_average([s1, s2])
    assert np.allclose(combined, [0.5, 0.5])


def test_unified_score_average_empty_raises():
    with pytest.raises(ValueError):
        unified_score_average([])


def test_unified_score_weighted_basic():
    s1 = np.array([0.0, 1.0])
    s2 = np.array([1.0, 0.0])
    combined = unified_score_weighted([s1, s2], weights=[3.0, 1.0])
    # peso 3:1 -> combinado deve puxar mais para s1
    assert combined[0] < combined[1]


def test_unified_score_weighted_mismatched_lengths_raises():
    with pytest.raises(ValueError):
        unified_score_weighted([np.array([1.0])], weights=[1.0, 2.0])


def test_unified_score_weighted_zero_sum_raises():
    with pytest.raises(ValueError):
        unified_score_weighted([np.array([1.0]), np.array([2.0])], weights=[0.0, 0.0])


def test_unified_score_end_to_end_real_data_breastw():
    """Teste de integracao real: combina Isolation Forest + Autoencoder +
    Benford (score por registro) no breastw.

    ACHADO DOCUMENTADO (nao um requisito de desempenho): a media simples
    NAO supera necessariamente o melhor metodo individual quando um dos
    metodos ja e muito forte sozinho (confirmado tambem no MacrOData, com
    a estrategia de MAXIMO, ver notas do projeto). Por isso este teste
    verifica que o mecanismo funciona corretamente (PR-AUC valido, sem
    erro), NAO que o combinado supera os individuais, isso seria uma
    afirmacao empiricamente falsa."""
    bundle = load_adbench(FIXTURE_PATH)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(bundle.X_train)
    X_val_scaled = scaler.transform(bundle.X_val)
    X_test_scaled = scaler.transform(bundle.X_test)

    if_calib = calibrate_isolation_forest(
        bundle.X_train, bundle.X_val,
        param_grid={"n_estimators": [50, 100], "contamination": [0.01, 0.05]},
    )
    ae_calib = calibrate_autoencoder(
        X_train_scaled, X_val_scaled,
        param_grid={"hidden_cap": [8, 16], "dropout": [0.0, 0.1]},
        epochs=50, patience=8,
    )

    if_scores = raw_suspicion_score(if_calib["model"], bundle.X_test)
    ae_scores = reconstruction_error(ae_calib["model"], X_test_scaled)
    benford_scores = benford_record_suspicion_score(bundle.X_test)

    combined = unified_score_average([if_scores, ae_scores, benford_scores])
    result = evaluate(bundle.y_test, combined, threshold=0)

    # o mecanismo deve funcionar e produzir um PR-AUC valido e razoavel
    # (nao necessariamente o melhor entre os individuais, ver docstring)
    assert 0.0 <= result["pr_auc"] <= 1.0
    assert result["pr_auc"] > 0.8  # ainda assim, desempenho solido no absoluto
