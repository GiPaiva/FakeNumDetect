import os

import numpy as np
import pytest

from fakenumdetect.estatisticas.ModuleBenford import (
    benford_first_digit_probs,
    benford_second_digit_probs,
    extract_first_digit,
    extract_second_digit,
    analyze_first_digit,
    analyze_second_digit,
    benford_record_suspicion_score,
    estatistica_z,
)


# ---------------------------------------------------------------------------
# Distribuicoes esperadas
# ---------------------------------------------------------------------------

def test_first_digit_probs_sum_to_one_and_decrease():
    probs = benford_first_digit_probs()
    assert len(probs) == 9
    assert np.isclose(probs.sum(), 1.0, atol=1e-9)
    assert probs[0] > probs[-1]  # digito 1 mais provavel que digito 9
    assert np.isclose(probs[0], 0.30103, atol=1e-5)  # P(1) ~ 30.1%


def test_second_digit_probs_sum_to_one():
    probs = benford_second_digit_probs()
    assert len(probs) == 10
    assert np.isclose(probs.sum(), 1.0, atol=1e-9)


# ---------------------------------------------------------------------------
# Extracao de digitos
# ---------------------------------------------------------------------------

def test_extract_first_digit_basic():
    data = [123, 45.6, 0.0078, 900, -55]
    digits = extract_first_digit(data)
    assert list(digits) == [1, 4, 7, 9, 5]


def test_extract_first_digit_ignores_zero():
    digits = extract_first_digit([0, 0.0, 10])
    assert list(digits) == [1]


def test_extract_second_digit_basic():
    data = [123, 45.6, 900]
    digits = extract_second_digit(data)
    assert list(digits) == [2, 5, 0]


def test_extract_second_digit_descarta_menores_que_10():
    # 5 nao tem 2o digito; antes era contado como 0 (mantissa "5000...")
    digits = extract_second_digit([5, 9.99, 0.45, 0, None, 10, -57, 500])
    assert list(digits) == [0, 7, 0]


def test_analyze_second_digit_dados_reais_jarfraud():
    dados = np.load("tests/fixtures/jarfraud_colunas_amostra.npz")
    vendas = dados["X"][:, list(dados["feature_names"]).index("sale")]
    r = analyze_second_digit(vendas)
    assert r["n"] == int(np.sum(np.abs(vendas) >= 10))
    assert r["n"] > 0


# ---------------------------------------------------------------------------
# Analise (dados conformes: distribuicao log-uniforme, gera Benford)
# ---------------------------------------------------------------------------

@pytest.fixture
def benford_conforming_data():
    rng = np.random.default_rng(42)
    exponents = rng.uniform(0, 5, size=20000)
    return 10 ** exponents


@pytest.fixture
def non_conforming_data():
    rng = np.random.default_rng(42)
    # numeros uniformemente distribuidos entre 100 e 999: nao segue Benford
    return rng.uniform(100, 999, size=20000)


def test_analyze_first_digit_conforming_data(benford_conforming_data):
    result = analyze_first_digit(benford_conforming_data)
    assert result["n"] == len(benford_conforming_data)
    assert result["mad"] < 0.012
    assert result["conformity"] in ("close conformity", "acceptable conformity")


def test_analyze_second_digit_conforming_data(benford_conforming_data):
    result = analyze_second_digit(benford_conforming_data)
    assert result["mad"] < 0.010
    assert result["conformity"] in ("close conformity", "acceptable conformity")


def test_analyze_first_digit_non_conforming_data(non_conforming_data):
    result = analyze_first_digit(non_conforming_data)
    assert result["conformity"] == "nonconformity"
    assert result["p_value"] < 0.05


def test_analyze_first_digit_empty_raises():
    with pytest.raises(ValueError):
        analyze_first_digit([])


# ---------------------------------------------------------------------------
# Score de suspeicao por registro
# ---------------------------------------------------------------------------

def test_benford_record_suspicion_score_rare_digit_scores_higher():
    scores = benford_record_suspicion_score(np.array([100, 900]))
    assert scores[1] > scores[0]  # digito 9 (raro) mais suspeito que digito 1 (comum)


def test_benford_record_suspicion_score_2d_input():
    X = np.array([[100, 200], [900, 800]])
    scores = benford_record_suspicion_score(X)
    assert scores.shape == (2,)
    assert scores[1] > scores[0]


def test_benford_record_suspicion_score_ignores_zero():
    scores = benford_record_suspicion_score(np.array([0, 100]))
    assert scores[0] == 0.0  # linha so com zero -> sem digito valido -> 0
    assert scores[1] > 0


def test_benford_record_suspicion_score_no_warnings_on_all_invalid_row():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        X = np.array([[0, 0], [100, 200]])
        scores = benford_record_suspicion_score(X)
    assert scores[0] == 0.0


# ---------------------------------------------------------------------------
# Faixas de conformidade do MAD (Nigrini, 2012). As do 2o digito tambem sao
# a base do limite de MAD da Terminacao em ModuleAnaliseColunas.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mad, esperado", [
    (0.0059, "close conformity"), (0.006, "acceptable conformity"),
    (0.0119, "acceptable conformity"), (0.012, "marginally acceptable conformity"),
    (0.0149, "marginally acceptable conformity"), (0.015, "nonconformity"),
])
def test_faixas_mad_primeiro_digito(mad, esperado):
    from fakenumdetect.estatisticas.ModuleBenford import classify_mad_first_digit
    assert classify_mad_first_digit(mad) == esperado


@pytest.mark.parametrize("mad, esperado", [
    (0.0079, "close conformity"), (0.008, "acceptable conformity"),
    (0.0099, "acceptable conformity"), (0.010, "marginally acceptable conformity"),
    (0.0119, "marginally acceptable conformity"), (0.012, "nonconformity"),
])
def test_faixas_mad_segundo_digito(mad, esperado):
    from fakenumdetect.estatisticas.ModuleBenford import classify_mad_second_digit
    assert classify_mad_second_digit(mad) == esperado


def test_limiares_de_mad_da_analise_por_coluna_batem_com_nigrini():
    # os limites usados na decisao por coluna sao o inicio de "nonconformity"
    from fakenumdetect.estatisticas.ModuleBenford import classify_mad_first_digit, classify_mad_second_digit
    from fakenumdetect.estatisticas.ModuleAnaliseColunas import LIMIAR_MAD
    assert classify_mad_first_digit(LIMIAR_MAD["benford"]) == "nonconformity"
    assert classify_mad_first_digit(LIMIAR_MAD["benford"] - 1e-9) != "nonconformity"
    assert classify_mad_second_digit(LIMIAR_MAD["terminacao"]) == "nonconformity"
    assert classify_mad_second_digit(LIMIAR_MAD["terminacao"] - 1e-9) != "nonconformity"


def test_extract_primeiro_digito_ignora_none_e_zero():
    assert extract_first_digit([None, 0, 123, -0.045]).tolist() == [1, 4]


# ---------------------------------------------------------------------------
# Estatistica Z por digito (Nigrini, 2012)
# ---------------------------------------------------------------------------

def test_z_formula_de_nigrini_conta_a_mao():
    # n=1000, 250 numeros comecando com 1 (esperado 30,103%):
    # z = (|0,25 - 0,30103| - 1/2000) / sqrt(0,30103 * 0,69897 / 1000) = 3,4831
    pe = benford_first_digit_probs()
    counts = np.round(pe * 1000).astype(int)
    counts[0], counts[1] = 250, counts[1] + (counts[0] - 250)
    z = estatistica_z(counts, pe, range(1, 10))
    assert z[0]["z"] == pytest.approx(3.4831, abs=1e-3)
    assert z[0]["direcao"] == "falta" and z[1]["direcao"] == "excesso"


def test_z_sem_correcao_de_continuidade_quando_ela_supera_a_diferenca():
    # contagens iguais as esperadas: |p_o - p_e| = 0 < 1/(2n), z = 0 (e nao negativo)
    pe = np.array([0.5, 0.5])
    z = estatistica_z([50, 50], pe, range(2))
    assert [d["z"] for d in z] == [0.0, 0.0]
    assert not any(d["desviante"] for d in z)


def test_z_bate_com_binomial_exato_dado_real_jarfraud():
    # conferencia independente: o p-valor da Z (aproximacao normal) deve
    # ficar perto do teste binomial exato do scipy, com n de ~5 mil valores
    from scipy.stats import binomtest
    dados = np.load("tests/fixtures/jarfraud_colunas_amostra.npz")
    nomes = list(dados["feature_names"])
    pe = benford_first_digit_probs()
    for coluna in ("at", "sale"):
        r = analyze_first_digit(dados["X"][:, nomes.index(coluna)])
        for d, c, p in zip(r["z_por_digito"], r["observed_counts"], pe):
            assert d["p_valor"] == pytest.approx(binomtest(int(c), r["n"], p).pvalue, abs=0.05)


def test_z_dados_conformes_sem_digito_desviante(benford_conforming_data):
    r = analyze_first_digit(benford_conforming_data)
    assert len(r["z_por_digito"]) == 9
    assert r["digitos_desviantes"] == []


def test_z_aponta_os_digitos_de_dados_uniformes(non_conforming_data):
    # uniforme entre 100 e 999: cada primeiro digito ~11%; falta 1 (Benford 30%)
    # e sobra 9 (Benford 4,6%)
    r = analyze_first_digit(non_conforming_data)
    direcao = {d["digito"]: d["direcao"] for d in r["digitos_desviantes"]}
    assert direcao[1] == "falta" and direcao[9] == "excesso"


def test_z_segundo_digito_tem_dez_digitos(benford_conforming_data):
    r = analyze_second_digit(benford_conforming_data)
    assert [d["digito"] for d in r["z_por_digito"]] == list(range(10))


@pytest.mark.parametrize("analisar", [analyze_first_digit, analyze_second_digit])
def test_z_alarme_falso_controlado_pelo_bh(analisar):
    # em dados que seguem Benford, uma coluna so tem digito "desviante" por
    # acaso; com BH entre os digitos, isso acontece em ate ~alpha (5%) das
    # colunas (medido: 5% no 1o digito e 2,5% no 2o, em 200 amostras).
    # Com a semente 42 e 20 mil valores, o 2o digito 3 sai desviante por
    # acaso (p ajustado 0,001), por isso o teste olha a taxa, e nao um caso
    taxa = np.mean([bool(analisar(10 ** np.random.default_rng(s).uniform(0, 5, 5000))["digitos_desviantes"])
                    for s in range(100)])
    assert taxa <= 0.08


def test_z_sem_digitos_levanta_erro():
    with pytest.raises(ValueError):
        estatistica_z([0] * 9, benford_first_digit_probs(), range(1, 10))


JARFRAUD_AMOSTRA = os.path.join(os.path.dirname(__file__), "fixtures", "jarfraud_colunas_amostra.npz")


def _coluna_jarfraud(nome):
    d = np.load(JARFRAUD_AMOSTRA, allow_pickle=True)
    return d["X"][:, list(d["feature_names"]).index(nome)].astype(float)


def test_benford_ignora_nan_e_inf_com_dado_real():
    sale = _coluna_jarfraud("sale")
    com_lixo = np.concatenate([sale, [np.nan, np.inf, -np.inf]])
    assert analyze_first_digit(com_lixo)["p_value"] == pytest.approx(analyze_first_digit(sale)["p_value"])
    assert analyze_second_digit(com_lixo)["n"] == analyze_second_digit(sale)["n"]


def test_saida_traz_z_por_digito_e_aplicabilidade():
    r = analyze_first_digit(_coluna_jarfraud("sale"))
    assert len(r["z_por_digito"]) == 9
    assert r["aplicabilidade"]["aplicavel"] is True
    assert r["aplicabilidade"]["ordens_grandeza"] >= 2
    pequeno = analyze_first_digit([1, 2, 3, 30, 400])
    assert pequeno["aplicabilidade"]["aplicavel"] is False
    assert "menos de 100" in pequeno["aplicabilidade"]["motivo"]
