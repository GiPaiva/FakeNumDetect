import os

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from fakenumdetect.ml.ModuleAutoencoder import (
    calibrate_autoencoder,
    reconstruction_error,
    treinar_ensemble_autoencoders,
    pontuar_ensemble_autoencoders,
)
from fakenumdetect.avaliacao.ModuleMetricas import evaluate
from fakenumdetect.preprocessamento.ModuleLoaderADBench import load_adbench

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "4_breastw.npz")
GRID = {"hidden_cap": [8], "dropout": [0.0]}  # mesma configuracao dos experimentos no breastw


@pytest.fixture(scope="module")
def breastw():
    bundle = load_adbench(FIXTURE_PATH)
    scaler = StandardScaler()
    return (scaler.fit_transform(bundle.X_train), scaler.transform(bundle.X_val),
            scaler.transform(bundle.X_test), bundle.y_test)


@pytest.fixture(scope="module")
def ensemble(breastw):
    X_train, X_val, _, _ = breastw
    return treinar_ensemble_autoencoders(X_train, X_val, param_grid=GRID, n_modelos=3,
                                         fracao=0.5, epochs=50, patience=5, sparsity_lambda=0.01)


def test_subconjuntos_distintos_e_do_tamanho_certo(breastw, ensemble):
    X_train = breastw[0]
    esperado = int(round(0.5 * len(X_train)))
    assert len(ensemble["modelos"]) == len(ensemble["limiares"]) == len(ensemble["indices"]) == 3
    for idx in ensemble["indices"]:
        assert len(idx) == esperado == len(np.unique(idx))
        assert idx.min() >= 0 and idx.max() < len(X_train)
    a, b, c = (set(i.tolist()) for i in ensemble["indices"])
    assert a != b and b != c and a != c


def test_votacao_majoritaria_bate_com_contagem_manual(breastw, ensemble):
    X_test = breastw[2]
    r = pontuar_ensemble_autoencoders(ensemble, X_test)
    manual = sum((reconstruction_error(m, X_test) >= l).astype(int)
                 for m, l in zip(ensemble["modelos"], ensemble["limiares"]))
    np.testing.assert_array_equal(r["votos"], manual)
    np.testing.assert_array_equal(r["sinalizado"], manual >= 2)  # maioria de 3
    assert r["score"].shape == (len(X_test),)
    assert set(np.unique(r["votos"])) <= {0, 1, 2, 3}


def test_reprodutivel_com_mesma_semente(breastw, ensemble):
    X_train, X_val, X_test, _ = breastw
    outro = treinar_ensemble_autoencoders(X_train, X_val, param_grid=GRID, n_modelos=3,
                                          fracao=0.5, epochs=50, patience=5, sparsity_lambda=0.01)
    np.testing.assert_array_equal(pontuar_ensemble_autoencoders(ensemble, X_test)["score"],
                                  pontuar_ensemble_autoencoders(outro, X_test)["score"])


def test_ensemble_detecta_anomalias_reais_breastw(breastw, ensemble):
    # breastw e o caso facil do projeto (AE unico com F1 ~0,94); o ensemble
    # nao pode quebrar isso
    _, _, X_test, y_test = breastw
    r = pontuar_ensemble_autoencoders(ensemble, X_test)
    f1 = evaluate(y_test, r["votos"], threshold=2)["f1"]
    pr_auc = evaluate(y_test, r["score"], threshold=1.0)["pr_auc"]
    assert f1 > 0.85
    assert pr_auc > 0.90


def test_um_modelo_com_fracao_um_equivale_ao_ae_unico(breastw):
    X_train, X_val, X_test, _ = breastw
    ens = treinar_ensemble_autoencoders(X_train, X_val, param_grid=GRID, n_modelos=1, fracao=1.0,
                                        epochs=50, patience=5, sparsity_lambda=0.01)
    unico = calibrate_autoencoder(X_train, X_val, param_grid=GRID, epochs=50, patience=5,
                                  sparsity_lambda=0.01)["model"]
    np.testing.assert_allclose(reconstruction_error(ens["modelos"][0], X_test),
                               reconstruction_error(unico, X_test), rtol=1e-6)


def test_weight_decay_do_grid_chega_ao_treino(breastw):
    # a mitigacao (ii) depende de weight_decay ser configuravel pelo grid
    X_train, X_val, X_test, _ = breastw
    fraco = calibrate_autoencoder(X_train, X_val, param_grid={**GRID, "weight_decay": [1e-5]},
                                  epochs=30, patience=5)["model"]
    forte = calibrate_autoencoder(X_train, X_val, param_grid={**GRID, "weight_decay": [1e-1]},
                                  epochs=30, patience=5)["model"]
    padrao = calibrate_autoencoder(X_train, X_val, param_grid=GRID, epochs=30, patience=5)["model"]
    np.testing.assert_array_equal(reconstruction_error(fraco, X_test), reconstruction_error(padrao, X_test))
    assert not np.allclose(reconstruction_error(fraco, X_test), reconstruction_error(forte, X_test))


@pytest.mark.parametrize("kw", [{"n_modelos": 0}, {"fracao": 0.0}, {"fracao": 1.5}, {"fracao": 0.001}])
def test_parametros_invalidos(breastw, kw):
    X_train, X_val, _, _ = breastw
    with pytest.raises(ValueError):
        treinar_ensemble_autoencoders(X_train, X_val, param_grid=GRID, epochs=1, **kw)
