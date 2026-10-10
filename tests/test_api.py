import os

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from fakenumdetect import FakeNumDetect, ResultadoDeteccao
from fakenumdetect.avaliacao.ModuleMetricas import evaluate
from fakenumdetect.estatisticas.ModuleAnaliseColunas import analisar_colunas
from fakenumdetect.estatisticas.ModuleBenford import benford_record_suspicion_score
from fakenumdetect.estatisticas.ModuleConsistenciaArredondamento import comparar_arredondamento
from fakenumdetect.ml.ModuleAutoencoder import calibrate_autoencoder, choose_sparsity_lambda, reconstruction_error
from fakenumdetect.ml.ModuleIsolationForest import calibrate_isolation_forest, raw_suspicion_score
from fakenumdetect.pontuacao.ModuleScoreUnificado import (
    calibrar_k_sigmoide,
    normalize_isolation_forest,
    normalize_score_sigmoide,
    unified_score_average,
)
from fakenumdetect.preprocessamento.ModuleDatasetBundle import split_train_for_pseudo_validation
from fakenumdetect.preprocessamento.ModuleLoaderADBench import load_adbench
from fakenumdetect.preprocessamento.ModuleLoaderShu2012 import load_shu2012

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
# mesma configuracao do breastw nos experimentos, com menos epocas para o teste
CONFIG = dict(parametros_if={"n_estimators": [50], "contamination": [0.01]},
              grade_ae={"hidden_cap": [8], "dropout": [0.0]}, sparsity_lambda=0.01, epocas=50, paciencia=5)


@pytest.fixture(scope="module")
def breastw():
    return load_adbench(os.path.join(FIXTURES, "4_breastw.npz"))


@pytest.fixture(scope="module")
def det(breastw):
    return FakeNumDetect(**CONFIG).fit(breastw.X_train)


@pytest.fixture(scope="module")
def res(det, breastw):
    return det.detect(breastw.X_test)


def test_detect_reproduz_o_pipeline_da_validacao_cruzada(det, breastw, res):
    # mesmo caminho de experiments/run_kfold_comparacao.py, chamado modulo a modulo
    X = breastw.X_train
    tr, va = split_train_for_pseudo_validation(len(X), val_fraction=0.2, random_state=42)
    X_tr, X_va, X_te = X[tr], X[va], breastw.X_test
    m_if = calibrate_isolation_forest(X_tr, X_va, param_grid=CONFIG["parametros_if"])["model"]
    sc = StandardScaler().fit(X_tr)
    m_ae = calibrate_autoencoder(sc.transform(X_tr), sc.transform(X_va), param_grid=CONFIG["grade_ae"],
                                 epochs=50, patience=5, sparsity_lambda=0.01)["model"]
    ae_ref = float(reconstruction_error(m_ae, sc.transform(X_tr)).mean())
    k_ae = calibrar_k_sigmoide(reconstruction_error(m_ae, sc.transform(X_va)), score_ref=ae_ref)
    b_ref = float(benford_record_suspicion_score(X_tr).mean())
    k_b = calibrar_k_sigmoide(benford_record_suspicion_score(X_va), score_ref=b_ref)

    def norm(Z):
        return [normalize_isolation_forest(raw_suspicion_score(m_if, Z)),
                normalize_score_sigmoide(reconstruction_error(m_ae, sc.transform(Z)), ae_ref, k_ae),
                normalize_score_sigmoide(benford_record_suspicion_score(Z), b_ref, k_b)]

    esperado = norm(X_te)
    for coluna, valores in zip(("score_isolation_forest", "score_autoencoder", "score_benford"), esperado):
        np.testing.assert_allclose(res.registros[coluna].to_numpy(), valores)
    np.testing.assert_allclose(res.registros["score_unificado"].to_numpy(), unified_score_average(esperado))
    assert res.limiar == pytest.approx(float(np.percentile(unified_score_average(norm(X_va)), 95)))


def test_estrutura_do_resultado(res, breastw):
    assert isinstance(res, ResultadoDeteccao)
    r = res.registros
    assert len(r) == len(breastw.X_test)
    assert list(r.columns) == ["score_isolation_forest", "score_autoencoder", "score_benford",
                               "score_unificado", "sinalizado"]
    scores = r.drop(columns="sinalizado").to_numpy()
    assert scores.min() >= 0 and scores.max() <= 100
    np.testing.assert_array_equal(r["sinalizado"], r["score_unificado"] >= res.limiar)
    assert res.arredondamento is None and res.pesos == {}
    assert [c["nome"] for c in res.colunas["colunas"]] == [f"col{j}" for j in range(breastw.X.shape[1])]


def test_detecta_anomalias_reais_breastw(res, breastw):
    m = evaluate(breastw.y_test, res.registros["score_unificado"].to_numpy(), threshold=res.limiar)
    assert m["pr_auc"] > 0.90
    assert m["f1"] > 0.80


def test_dataframe_preserva_indice_e_nomes(det, breastw):
    nomes = [f"v{j}" for j in range(breastw.X.shape[1])]
    df_ref = pd.DataFrame(breastw.X_train, columns=nomes)
    df_novo = pd.DataFrame(breastw.X_test[:30], columns=nomes, index=[f"id{i}" for i in range(30)])
    d = FakeNumDetect(**CONFIG).fit(df_ref)
    r = d.detect(df_novo)
    assert list(r.registros.index) == list(df_novo.index)
    np.testing.assert_allclose(r.registros["score_unificado"],
                               det.detect(breastw.X_test[:30]).registros["score_unificado"])
    assert r.colunas == analisar_colunas(df_novo.to_numpy(), nomes)
    with pytest.raises(ValueError, match="mesmas do fit"):
        d.detect(df_novo[nomes[::-1]])


def test_pesos_calibrados_com_dados_rotulados(breastw):
    X_cal, y_cal = breastw.X_test[::2], breastw.y_test[::2]
    d = FakeNumDetect(**CONFIG).fit(breastw.X_train, X_cal=X_cal, y_cal=y_cal)
    assert set(d.pesos_) == {"isolation_forest", "autoencoder", "benford"}
    assert all(p >= 0 for p in d.pesos_.values()) and sum(d.pesos_.values()) == pytest.approx(1.0)
    r = d.detect(breastw.X_test[1::2])
    esperado = sum(d.pesos_[m] * r.registros[f"score_{m}"] for m in d.pesos_)
    np.testing.assert_allclose(r.registros["score_unificado"], esperado)
    assert r.pesos == d.pesos_


def test_lambda_escolhido_pela_regra_quando_nao_informado(breastw):
    cfg = {**CONFIG, "sparsity_lambda": None, "epocas": 20}
    d = FakeNumDetect(**cfg).fit(breastw.X_train)
    tr, va = split_train_for_pseudo_validation(len(breastw.X_train), val_fraction=0.2, random_state=42)
    sc = StandardScaler().fit(breastw.X_train[tr])
    esperado = choose_sparsity_lambda(sc.transform(breastw.X_train[tr]), sc.transform(breastw.X_train[va]),
                                      {"hidden_cap": 8, "dropout": 0.0}, epochs=20, patience=5)["sparsity_lambda"]
    assert d.sparsity_lambda_ == esperado
    assert d.parametros_ae_["sparsity_lambda"] == esperado


def test_consistencia_do_arredondamento_dados_reais_seguro():
    b = load_shu2012(os.path.join(FIXTURES, "shu2012_amostra.xlsx"), colunas=("baseline_car1", "update_car1"))
    df = pd.DataFrame(b.X, columns=b.feature_names)
    d = FakeNumDetect(**CONFIG).fit(df[b.y == 0])
    r = d.detect(df, colunas_comparaveis=[["baseline_car1", "update_car1"]])
    direto = comparar_arredondamento({c: df[c].to_numpy() for c in ("baseline_car1", "update_car1")})
    assert len(r.arredondamento) == 1
    assert r.arredondamento[0]["pares"] == direto["pares"]
    with pytest.raises(ValueError, match="inexistentes"):
        d.detect(df, colunas_comparaveis=[["baseline_car1", "nao_existe"]])


def test_report_gera_html(det, res, tmp_path):
    caminho = det.report(res, str(tmp_path / "rel.html"), titulo="Teste API")
    html = open(caminho, encoding="utf-8").read()
    assert "Teste API" in html and "<img" in html


def test_erros_de_uso(breastw):
    d = FakeNumDetect(**CONFIG)
    with pytest.raises(RuntimeError, match="fit antes"):
        d.detect(breastw.X_test)
    with pytest.raises(ValueError, match="juntos"):
        d.fit(breastw.X_train, X_cal=breastw.X_test)
    with pytest.raises(ValueError, match="pelo menos"):
        d.fit(breastw.X_train[:10])
    X = breastw.X_train.astype(float)  # breastw e inteiro; NaN exige float
    X[0, 0] = np.nan
    with pytest.raises(ValueError, match="ausentes"):
        d.fit(X)
    d.fit(breastw.X_train)
    with pytest.raises(ValueError, match="colunas"):
        d.detect(breastw.X_test[:, :3])


def test_mensagem_clara_para_colunas_de_texto(breastw):
    df = pd.DataFrame(breastw.X_train, columns=[f"v{j}" for j in range(breastw.X.shape[1])])
    df.insert(0, "id", [f"registro_{i}" for i in range(len(df))])
    with pytest.raises(ValueError, match=r"Colunas nao numericas: \['id'\]"):
        FakeNumDetect(**CONFIG).fit(df)
    with pytest.raises(ValueError, match="nao numericos"):
        FakeNumDetect(**CONFIG).fit(df.to_numpy())
    # o caminho sugerido na mensagem funciona
    FakeNumDetect(**CONFIG).fit(df.set_index("id"))
