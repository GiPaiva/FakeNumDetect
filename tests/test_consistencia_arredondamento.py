import os

import numpy as np
import pytest
from scipy.stats import chi2_contingency

from fakenumdetect.estatisticas.ModuleConsistenciaArredondamento import comparar_arredondamento
from fakenumdetect.estatisticas.ModuleTerminacaoDigitos import extract_last_digit
from fakenumdetect.preprocessamento.ModuleLoaderShu2012 import colunas_com_verdade, load_shu2012

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


@pytest.fixture(scope="module")
def seguro():
    # 400 linhas reais do Data Colada #98 (200 Calibri + 200 Cambria)
    cols = colunas_com_verdade(load_shu2012(os.path.join(FIXTURES, "shu2012_amostra.xlsx")))
    return {c["nome"]: c["valores"] for c in cols}


@pytest.fixture(scope="module")
def jarfraud():
    d = np.load(os.path.join(FIXTURES, "jarfraud_colunas_amostra.npz"))
    return {n: d["X"][:, j] for j, n in enumerate(d["feature_names"])}


def _par(r, a, b):
    return next(p for p in r["pares"] if {p["a"], p["b"]} == {a, b})


def test_genuina_contra_copia_fabricada_e_sinalizada(seguro):
    # caso que motivou o teste: arredondamento humano x finais uniformes
    r = comparar_arredondamento({"inicial_calibri": seguro["baseline_car1 (Calibri)"],
                                 "inicial_cambria": seguro["baseline_car1 (Cambria)"]})
    par = r["pares"][0]
    assert par["sinalizado"]
    # o teste nao diz qual e a fabricada: a mais redonda aqui e a GENUINA
    assert par["mais_redonda"] == "inicial_calibri"


def test_duas_colunas_fabricadas_do_mesmo_jeito_nao_sao_sinalizadas(seguro):
    # limitacao declarada: fabricacao uniforme nas duas colunas passa
    r = comparar_arredondamento({"inicial_cambria": seguro["baseline_car1 (Cambria)"],
                                 "final": seguro["update_car1"]})
    assert not r["pares"][0]["sinalizado"]


def test_metades_aleatorias_de_coluna_genuina_nao_sao_sinalizadas(jarfraud):
    # mesmo processo dos dois lados; a taxa de alarme falso e medida no
    # experimento, aqui so um caso real com semente fixa
    col = jarfraud["sale"]
    idx = np.random.default_rng(42).permutation(len(col))
    r = comparar_arredondamento({"metade_1": col[idx[: len(col) // 2]], "metade_2": col[idx[len(col) // 2:]]})
    assert all(c["aplicavel"] for c in r["colunas"])
    assert not r["pares"][0]["sinalizado"]


def test_p_valor_e_mad_batem_com_calculo_direto(seguro):
    a, b = seguro["baseline_car1 (Calibri)"], seguro["update_car1"]
    r = comparar_arredondamento({"a": a, "b": b}, correcao="nenhuma")
    da, db = extract_last_digit(a[np.abs(a) >= 1000]), extract_last_digit(b[np.abs(b) >= 1000])
    tabela = np.array([[np.sum(da == d) for d in range(10)], [np.sum(db == d) for d in range(10)]])
    assert r["pares"][0]["p_valor"] == pytest.approx(chi2_contingency(tabela)[1])
    pa, pb = tabela[0] / tabela[0].sum(), tabela[1] / tabela[1].sum()
    assert r["pares"][0]["mad"] == pytest.approx(np.mean(np.abs(pa - pb)))
    assert r["colunas"][0]["proporcao_redondos"] == pytest.approx(pa[0] + pa[5])


def test_coluna_nao_aplicavel_fica_fora_dos_pares(seguro):
    pequena = np.arange(1, 50, dtype=float)  # menos de 100 valores e todos < 1000
    r = comparar_arredondamento({"x": seguro["baseline_car1 (Calibri)"], "y": seguro["update_car1"], "z": pequena})
    z = next(c for c in r["colunas"] if c["nome"] == "z")
    assert not z["aplicavel"] and "100" in z["motivo"]
    assert len(r["pares"]) == 1 and r["n_testes"] == 1


def test_tres_colunas_geram_tres_pares_corrigidos(seguro):
    r = comparar_arredondamento({k: seguro[k] for k in ("baseline_car1 (Calibri)", "baseline_car1 (Cambria)",
                                                        "update_car1")})
    assert len(r["pares"]) == 3 and r["n_testes"] == 3 and r["correcao"] == "bh"
    for p in r["pares"]:
        assert p["p_ajustado"] >= p["p_valor"]
    assert set(r["pares_sinalizados"]) == {(p["a"], p["b"]) for p in r["pares"] if p["sinalizado"]}


def test_criterio_p_ignora_o_mad(seguro):
    cols = {"a": seguro["baseline_car1 (Calibri)"], "b": seguro["baseline_car1 (Cambria)"]}
    r = comparar_arredondamento(cols, criterio="p")
    assert r["pares"][0]["sinalizado"] == r["pares"][0]["rejeitado"]


@pytest.mark.parametrize("kw", [{"criterio": "mad"}])
def test_criterio_invalido(seguro, kw):
    with pytest.raises(ValueError):
        comparar_arredondamento({"a": seguro["update_car1"], "b": seguro["update_car1"]}, **kw)


def test_menos_de_duas_colunas(seguro):
    with pytest.raises(ValueError):
        comparar_arredondamento({"a": seguro["update_car1"]})
