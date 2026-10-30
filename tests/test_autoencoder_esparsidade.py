import os

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from fakenumdetect.ml.ModuleAutoencoder import (
    DEFAULT_SPARSITY_LAMBDA,
    build_autoencoder,
    train_autoencoder,
    reconstruction_error,
    latent_sparsity,
    calibrate_autoencoder,
    choose_sparsity_lambda,
)
from fakenumdetect.preprocessamento.ModuleLoaderADBench import load_adbench

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "4_breastw.npz")


@pytest.fixture(scope="module")
def breastw():
    bundle = load_adbench(FIXTURE_PATH)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(bundle.X_train)
    X_val = scaler.transform(bundle.X_val)
    return X_train, X_val


def _treinar(X_train, X_val, **kw):
    model = build_autoencoder(X_train.shape[1], hidden_cap=8, dropout=0.0)
    return train_autoencoder(model, X_train, X_val, epochs=100, patience=10, **kw)


def test_padrao_e_sparse_autoencoder(breastw):
    # o padrao da biblioteca e um Sparse Autoencoder (lambda > 0), e treinar
    # sem passar lambda equivale a passar DEFAULT_SPARSITY_LAMBDA
    X_train, X_val = breastw
    assert DEFAULT_SPARSITY_LAMBDA > 0
    padrao = _treinar(X_train, X_val)
    explicito = _treinar(X_train, X_val, sparsity_lambda=DEFAULT_SPARSITY_LAMBDA)
    np.testing.assert_array_equal(reconstruction_error(padrao["model"], X_val),
                                  reconstruction_error(explicito["model"], X_val))


def test_lambda_zero_e_deterministico(breastw):
    # lambda=0 continua disponivel (autoencoder comum) e reproduzivel, e o
    # que permite reproduzir os resultados antigos do projeto
    X_train, X_val = breastw
    a = _treinar(X_train, X_val, sparsity_lambda=0.0)
    b = _treinar(X_train, X_val, sparsity_lambda=0.0)
    np.testing.assert_array_equal(reconstruction_error(a["model"], X_val),
                                  reconstruction_error(b["model"], X_val))


def test_esparsidade_aumenta_fracao_de_ativacoes_inativas_dado_real(breastw):
    X_train, X_val = breastw
    sem = latent_sparsity(_treinar(X_train, X_val, sparsity_lambda=0.0)["model"], X_val)
    com = latent_sparsity(_treinar(X_train, X_val, sparsity_lambda=1.0)["model"], X_val)
    assert com["fracao_inativa"] > sem["fracao_inativa"]
    assert com["ativacao_media"] < sem["ativacao_media"]


def test_latent_sparsity_campos_e_faixas(breastw):
    X_train, X_val = breastw
    r = latent_sparsity(_treinar(X_train, X_val)["model"], X_val)
    assert 0.0 <= r["fracao_inativa"] <= 1.0
    assert r["ativacao_media"] >= 0.0
    assert 0 <= r["unidades_mortas"] <= r["n_unidades_latentes"]
    assert r["n_unidades_latentes"] == 4  # breastw: 9 features -> h2 = max(9//8, 4) = 4


def test_lambda_negativo_e_rejeitado(breastw):
    X_train, X_val = breastw
    with pytest.raises(ValueError):
        _treinar(X_train, X_val, sparsity_lambda=-0.1)


def test_calibrate_rejeita_lambda_no_grid(breastw):
    X_train, X_val = breastw
    with pytest.raises(ValueError, match="sparsity_lambda"):
        calibrate_autoencoder(X_train, X_val, param_grid={"hidden_cap": [8], "sparsity_lambda": [0.0, 0.1]})


def test_calibrate_registra_lambda_nos_params(breastw):
    X_train, X_val = breastw
    r = calibrate_autoencoder(X_train, X_val, param_grid={"hidden_cap": [8], "dropout": [0.0]},
                              epochs=20, patience=5, sparsity_lambda=0.01)
    assert r["params"]["sparsity_lambda"] == 0.01


def test_choose_sparsity_lambda_respeita_tolerancia_dado_real(breastw):
    X_train, X_val = breastw
    r = choose_sparsity_lambda(X_train, X_val, {"hidden_cap": 8, "dropout": 0.0},
                               lambdas=(0.01, 1.0), tolerancia=0.10)
    curva = {c["sparsity_lambda"]: c["val_loss"] for c in r["curva"]}
    assert 0.0 in curva  # lambda=0 sempre entra como referencia
    base = curva[0.0]
    escolhido = r["sparsity_lambda"]
    assert curva[escolhido] <= base * 1.10
    # e o MAIOR lambda dentro da tolerancia
    assert all(lam <= escolhido for lam, v in curva.items() if v <= base * 1.10)
    # no breastw, lambda=1.0 piora a reconstrucao bem mais que 10%
    assert curva[1.0] > base * 1.10
    assert escolhido == 0.01


def test_choose_sparsity_lambda_tolerancia_negativa_rejeitada(breastw):
    X_train, X_val = breastw
    with pytest.raises(ValueError):
        choose_sparsity_lambda(X_train, X_val, {"hidden_cap": 8}, tolerancia=-0.1)
