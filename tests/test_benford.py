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
