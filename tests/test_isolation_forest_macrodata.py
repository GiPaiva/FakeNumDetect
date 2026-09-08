import os

import numpy as np
import pytest

from fakenumdetect.preprocessamento.ModuleLoaderMacrOData import load_macrodata
from fakenumdetect.preprocessamento.ModuleDatasetBundle import split_train_for_pseudo_validation
from fakenumdetect.ml.ModuleIsolationForest import (
    calibrate_isolation_forest,
    raw_suspicion_score,
    build_isolation_forest,
    fit_isolation_forest,
)
from fakenumdetect.avaliacao.ModuleMetricas import evaluate, find_best_f1_threshold

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "AcademicAnomaly.npz")


@pytest.fixture
def bundle():
    return load_macrodata(FIXTURE_PATH)


def test_isolation_forest_macrodata_end_to_end(bundle):
    """Teste de integracao real (nao sintetico): MacrOData nao tem split
    de validacao proprio, entao usamos `split_train_for_pseudo_validation`
    (documentado como a solucao adotada para esse caso) antes de calibrar.

    Achado documentado nesta suite (ver conversa/registro do projeto):
    MacrOData e um dataset genuinamente mais dificil que o ADBench/breastw
    para o Isolation Forest, PR-AUC fica na faixa de 0.7-0.8, nao acima
    de 0.95 como no breastw. Isso NAO e um bug, e reportado como achado
    real (dataset de sistema de controle industrial, tipo de anomalia
    mais sutil que outliers estatisticos simples).
    """
    train_sub_idx, pseudo_val_idx = split_train_for_pseudo_validation(
        len(bundle.train_idx), val_fraction=0.2, random_state=42
    )
    X_train_sub = bundle.X_train[train_sub_idx]
    X_pseudo_val = bundle.X_train[pseudo_val_idx]

    calib = calibrate_isolation_forest(
        X_train_sub, X_pseudo_val,
        param_grid={"n_estimators": [50, 100, 200], "contamination": [0.01, 0.05, 0.1]},
    )
    model = calib["model"]

    pseudo_val_scores = raw_suspicion_score(model, X_pseudo_val)
    threshold = float(np.percentile(pseudo_val_scores, 95))
    test_scores = raw_suspicion_score(model, bundle.X_test)

    result = evaluate(bundle.y_test, test_scores, threshold=threshold)

    # faixa de desempenho confirmada empiricamente para este dataset (nao > 0.95 como breastw)
    assert result["pr_auc"] > 0.6
    assert 0.0 <= result["f1"] <= 1.0


def test_isolation_forest_macrodata_threshold_percentile_sensitivity(bundle):
    """Teste de REGRESSAO/documentacao: confirma o achado de que o F1 e
    sensivel ao nivel do percentil escolhido para o threshold neste
    dataset especifico, percentis mais baixos (90) tendem a dar recall
    e F1 maiores que percentis mais altos (97.5), dado que a pseudo-val
    so tem inliers. Isso documenta uma limitacao real da calibracao
    nao-supervisionada, nao um bug a ser corrigido."""
    train_sub_idx, pseudo_val_idx = split_train_for_pseudo_validation(
        len(bundle.train_idx), val_fraction=0.2, random_state=42
    )
    X_train_sub = bundle.X_train[train_sub_idx]
    X_pseudo_val = bundle.X_train[pseudo_val_idx]

    calib = calibrate_isolation_forest(
        X_train_sub, X_pseudo_val,
        param_grid={"n_estimators": [50, 100, 200], "contamination": [0.01, 0.05, 0.1]},
    )
    model = calib["model"]
    pseudo_val_scores = raw_suspicion_score(model, X_pseudo_val)
    test_scores = raw_suspicion_score(model, bundle.X_test)

    f1_p90 = evaluate(bundle.y_test, test_scores, threshold=float(np.percentile(pseudo_val_scores, 90)))["f1"]
    f1_p975 = evaluate(bundle.y_test, test_scores, threshold=float(np.percentile(pseudo_val_scores, 97.5)))["f1"]

    # documenta a sensibilidade, nao afirma qual e "melhor" em absoluto
    assert f1_p90 != f1_p975