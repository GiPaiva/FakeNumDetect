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
