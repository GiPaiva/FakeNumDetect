import os

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from fakenumdetect.ml.ModuleAutoencoder import (
    calibrate_autoencoder,
    determine_threshold_mad,
    reconstruction_error,
    treinar_autoencoder_aparado,
)
from fakenumdetect.avaliacao.ModuleMetricas import evaluate
from fakenumdetect.preprocessamento.ModuleLoaderADBench import load_adbench

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "4_breastw.npz")
GRID = {"hidden_cap": [8], "dropout": [0.0]}  # mesma configuracao dos experimentos no breastw
KW = dict(param_grid=GRID, epochs=50, patience=5, sparsity_lambda=0.01)


@pytest.fixture(scope="module")
def breastw():
    bundle = load_adbench(FIXTURE_PATH)
    scaler = StandardScaler()
    return (scaler.fit_transform(bundle.X_train), scaler.transform(bundle.X_val),
            scaler.transform(bundle.X_test), bundle.y_test)


@pytest.fixture(scope="module")
def aparado(breastw):
    X_train, X_val, _, _ = breastw
    return treinar_autoencoder_aparado(X_train, X_val, **KW)


@pytest.fixture(scope="module")
def contaminado():
    """Treino do breastw com 10% de anomalias REAIS do teste misturadas.
    O scaler e ajustado no treino contaminado, como seria na pratica."""
    bundle = load_adbench(FIXTURE_PATH)
    rng = np.random.default_rng(42)
    anom = np.where(bundle.y_test == 1)[0]
    n_inj = int(round(0.10 * len(bundle.X_train)))
    injetadas = bundle.X_test[rng.choice(anom, size=n_inj, replace=False)]
    X_tr = np.vstack([bundle.X_train, injetadas])
    eh_anomalia = np.r_[np.zeros(len(bundle.X_train), bool), np.ones(n_inj, bool)]
    scaler = StandardScaler().fit(X_tr)
    return scaler.transform(X_tr), scaler.transform(bundle.X_val), eh_anomalia


def test_estrutura_e_contagens_consistentes(breastw, aparado):
    X_train = breastw[0]
    m = aparado["mantidos"]
    assert len(m) == len(np.unique(m)) and m.min() >= 0 and m.max() < len(X_train)
    assert len(X_train) - len(m) == sum(aparado["removidos_por_rodada"])
    assert all(r > 0 for r in aparado["removidos_por_rodada"])
    assert aparado["parada"] in ("estavel", "max_rodadas")
    assert 1 <= aparado["rodadas"] <= 5
    # cada rodada com remocao e seguida de um novo treino
    assert aparado["rodadas"] == len(aparado["removidos_por_rodada"]) + 1


def test_uma_rodada_equivale_ao_ae_unico(breastw):
    X_train, X_val, X_test, _ = breastw
    r = treinar_autoencoder_aparado(X_train, X_val, max_rodadas=1, **KW)
    unico = calibrate_autoencoder(X_train, X_val, **KW)["model"]
    assert r["rodadas"] == 1 and r["parada"] == "max_rodadas" and r["removidos_por_rodada"] == []
    assert len(r["mantidos"]) == len(X_train)
    np.testing.assert_allclose(reconstruction_error(r["model"], X_test), reconstruction_error(unico, X_test))


def test_remove_registros_acima_de_3_mad_do_proprio_treino(breastw):
    # com 2 treinos, os removidos sao exatamente os acima do limiar do 1o modelo no treino
    X_train, X_val, _, _ = breastw
    r = treinar_autoencoder_aparado(X_train, X_val, max_rodadas=2, **KW)
    primeiro = calibrate_autoencoder(X_train, X_val, **KW)["model"]
    acima = reconstruction_error(primeiro, X_train) > determine_threshold_mad(primeiro, X_train, k=3.0)
    np.testing.assert_array_equal(r["mantidos"], np.where(~acima)[0])


def test_remove_mais_anomalias_reais_que_registros_normais(contaminado):
    X_tr, X_val, eh_anomalia = contaminado
    r = treinar_autoencoder_aparado(X_tr, X_val, **KW)
    removido = np.ones(len(X_tr), bool)
    removido[r["mantidos"]] = False
    taxa_anom = removido[eh_anomalia].mean()
    taxa_norm = removido[~eh_anomalia].mean()
    assert taxa_anom > 0.5
    assert taxa_anom > 5 * taxa_norm


def test_reprodutivel_com_mesma_semente(breastw, aparado):
    X_train, X_val, X_test, _ = breastw
    outro = treinar_autoencoder_aparado(X_train, X_val, **KW)
    np.testing.assert_array_equal(outro["mantidos"], aparado["mantidos"])
    np.testing.assert_allclose(reconstruction_error(outro["model"], X_test),
                               reconstruction_error(aparado["model"], X_test))


def test_nao_quebra_deteccao_breastw(breastw, aparado):
    # breastw e o caso facil do projeto (AE unico com F1 ~0,94)
    _, X_val, X_test, y_test = breastw
    erro = reconstruction_error(aparado["model"], X_test)
    m = evaluate(y_test, erro, threshold=determine_threshold_mad(aparado["model"], X_val, k=3.0))
    assert m["f1"] > 0.85
    assert m["pr_auc"] > 0.90


def test_max_rodadas_invalido(breastw):
    X_train, X_val, _, _ = breastw
    with pytest.raises(ValueError):
        treinar_autoencoder_aparado(X_train, X_val, max_rodadas=0, **KW)
