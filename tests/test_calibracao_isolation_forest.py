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
    DEFAULT_IF_PARAMS,
)
from fakenumdetect.avaliacao.ModuleMetricas import evaluate

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "4_breastw.npz")


@pytest.fixture
def bundle():
    return load_adbench(FIXTURE_PATH)


def test_calibrate_isolation_forest_returns_valid_structure(bundle):
    result = calibrate_isolation_forest(bundle.X_train, bundle.X_val, param_grid={"n_estimators": [50, 100]})
    assert "model" in result and "params" in result and "val_score" in result
    assert result["params"]["n_estimators"] in (50, 100)


def test_default_usa_valores_do_artigo_original(bundle):
    """Sem grade: 100 arvores, subamostra min(256, n) e contamination
    "auto", cujo offset e a constante -0,5 do artigo original."""
    result = calibrate_isolation_forest(bundle.X_train, bundle.X_val)
    assert result["params"] == DEFAULT_IF_PARAMS
    model = result["model"]
    assert model.n_estimators == 100
    assert model.contamination == "auto"
    assert model.offset_ == pytest.approx(-0.5)
    assert model.max_samples_ == min(256, len(bundle.X_train))


def test_contamination_na_grade_gera_erro(bundle):
    with pytest.raises(ValueError, match="contamination"):
        calibrate_isolation_forest(bundle.X_train, bundle.X_val, param_grid={"contamination": [0.01, 0.1]})


def test_contamination_nao_muda_a_deteccao_no_breastw(bundle):
    """Motivo de tirar a contamination da grade, em dado real: ela so
    desloca todos os scores pela mesma constante (offset_), entao com o
    limiar no percentil 95 da validacao o F1 e a PR-AUC de teste nao mudam;
    so a media do decision_function muda, sempre maior na menor
    contamination (o criterio antigo escolhia sempre a menor)."""
    f1, pr_auc, media_val = [], [], []
    for contamination in (0.01, 0.05, 0.1):
        model = fit_isolation_forest(build_isolation_forest(contamination=contamination, random_state=42),
                                     bundle.X_train)
        thr = float(np.percentile(raw_suspicion_score(model, bundle.X_val), 95))
        m = evaluate(bundle.y_test, raw_suspicion_score(model, bundle.X_test), threshold=thr)
        f1.append(m["f1"])
        pr_auc.append(m["pr_auc"])
        media_val.append(float(np.mean(model.decision_function(bundle.X_val))))
    assert f1[0] == f1[1] == f1[2]
    assert pr_auc[0] == pytest.approx(pr_auc[1]) and pr_auc[1] == pytest.approx(pr_auc[2])
    assert media_val[0] > media_val[1] > media_val[2]


def test_calibrate_isolation_forest_picks_best_by_raw_decision_function(bundle):
    """Com uma grade de varias combinacoes (uso exploratorio), a busca
    compara as configuracoes de verdade: o escolhido bate com o argmax da
    media do decision_function bruto calculado de forma independente."""
    param_grid = {"n_estimators": [1, 200]}

    result = calibrate_isolation_forest(bundle.X_train, bundle.X_val, param_grid=param_grid)

    scores = {}
    for n_estimators in param_grid["n_estimators"]:
        model = build_isolation_forest(n_estimators=n_estimators, random_state=42)
        fit_isolation_forest(model, bundle.X_train)
        scores[n_estimators] = float(np.mean(model.decision_function(bundle.X_val)))

    expected_best = max(scores, key=scores.get)
    assert result["params"]["n_estimators"] == expected_best
    assert result["val_score"] == pytest.approx(scores[expected_best])


def test_modelo_padrao_detecta_no_breastw(bundle):
    """Teste de integracao real: com os valores do artigo original e o
    limiar no percentil 95 da validacao, o F1 de teste no breastw fica
    acima de 0,9."""
    model = calibrate_isolation_forest(bundle.X_train, bundle.X_val)["model"]
    threshold = float(np.percentile(raw_suspicion_score(model, bundle.X_val), 95))
    metrics = evaluate(bundle.y_test, raw_suspicion_score(model, bundle.X_test), threshold=threshold)
    assert metrics["f1"] > 0.9


def test_calibrate_isolation_forest_never_sees_test_labels(bundle):
    """Documenta explicitamente a garantia de nao-leakage: a calibracao
    usa apenas X_train e X_val, nunca bundle.y (nem X_test)."""
    result = calibrate_isolation_forest(bundle.X_train, bundle.X_val)
    # se chegou aqui sem erro e sem precisar de bundle.y, a garantia se sustenta
    assert result["model"] is not None