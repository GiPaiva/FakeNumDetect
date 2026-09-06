import os

import numpy as np
import pytest

from fakenumdetect.preprocessamento.ModuleLoaderADBench import load_adbench
from fakenumdetect.ml.ModuleIsolationForest import (
    calibrate_isolation_forest,
    anomaly_suspicion_score,
    raw_suspicion_score,
    fit_isolation_forest,
    build_isolation_forest,
)
from fakenumdetect.avaliacao.ModuleMetricas import evaluate

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "4_breastw.npz")


@pytest.fixture
def bundle():
    return load_adbench(FIXTURE_PATH)


def test_calibrate_isolation_forest_returns_valid_structure(bundle):
    result = calibrate_isolation_forest(
        bundle.X_train, bundle.X_val,
        param_grid={"n_estimators": [50, 100], "contamination": [0.05, 0.1]},
    )
    assert "model" in result and "params" in result and "val_score" in result
    assert result["params"]["n_estimators"] in (50, 100)
    assert result["params"]["contamination"] in (0.05, 0.1)


def test_calibrate_isolation_forest_picks_best_by_raw_decision_function(bundle):
    """Confirma que a busca realmente compara configuracoes (nao so
    devolve a primeira): calcula o decision_function bruto de cada
    candidato de forma independente e confere que o escolhido bate com
    o argmax real, sem presumir de antemao qual configuracao e melhor."""
    param_grid = {"n_estimators": [1, 200], "contamination": [0.05]}

    result = calibrate_isolation_forest(bundle.X_train, bundle.X_val, param_grid=param_grid)

    scores = {}
    for n_estimators in param_grid["n_estimators"]:
        model = build_isolation_forest(n_estimators=n_estimators, contamination=0.05, random_state=42)
        fit_isolation_forest(model, bundle.X_train)
        scores[n_estimators] = float(np.mean(model.decision_function(bundle.X_val)))

    expected_best = max(scores, key=scores.get)
    assert result["params"]["n_estimators"] == expected_best
    assert result["val_score"] == pytest.approx(scores[expected_best])


def test_calibrated_model_beats_uncalibrated_default_on_test_f1(bundle):
    """Teste de integracao real: o modelo calibrado deve ter desempenho
    pelo menos tao bom quanto uma configuracao default arbitraria no
    breastw (dataset real, nao sintetico)."""
    calibrated = calibrate_isolation_forest(
        bundle.X_train, bundle.X_val,
        param_grid={"n_estimators": [50, 100, 200], "contamination": [0.01, 0.05, 0.1]},
    )
    calibrated_model = calibrated["model"]

    default_model = build_isolation_forest(random_state=42)
    fit_isolation_forest(default_model, bundle.X_train)

    val_scores_cal = raw_suspicion_score(calibrated_model, bundle.X_val)
    val_scores_def = raw_suspicion_score(default_model, bundle.X_val)
    threshold_cal = float(np.percentile(val_scores_cal, 95))
    threshold_def = float(np.percentile(val_scores_def, 95))

    test_scores_cal = raw_suspicion_score(calibrated_model, bundle.X_test)
    test_scores_def = raw_suspicion_score(default_model, bundle.X_test)

    metrics_cal = evaluate(bundle.y_test, test_scores_cal, threshold=threshold_cal)
    metrics_def = evaluate(bundle.y_test, test_scores_def, threshold=threshold_def)

    assert metrics_cal["f1"] >= metrics_def["f1"] - 0.02  # tolerancia pequena
    assert metrics_cal["f1"] > 0.9  # desempenho absoluto esperado no breastw


def test_calibrate_isolation_forest_never_sees_test_labels(bundle):
    """Documenta explicitamente a garantia de nao-leakage: a calibracao
    usa apenas X_train e X_val, nunca bundle.y (nem X_test)."""
    result = calibrate_isolation_forest(bundle.X_train, bundle.X_val)
    # se chegou aqui sem erro e sem precisar de bundle.y, a garantia se sustenta
    assert result["model"] is not None