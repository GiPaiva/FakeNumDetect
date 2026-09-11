import numpy as np
import pytest

from fakenumdetect.estatisticas.ModuleTerminacaoDigitos import (
    extract_last_digit,
    uniform_digit_probs,
    analyze_terminal_digits,
)


def test_extract_last_digit_basic():
    digits = extract_last_digit([123, 45.6, 900, -37])
    # round(45.6)=46 -> 6; round(37)=37 -> 7
    assert list(digits) == [3, 6, 0, 7]


def test_extract_last_digit_ignores_none():
    digits = extract_last_digit([10, None, 25])
    assert list(digits) == [0, 5]


def test_uniform_digit_probs_sum_to_one():
    probs = uniform_digit_probs()
    assert len(probs) == 10
    assert np.allclose(probs, 0.1)
    assert np.isclose(probs.sum(), 1.0)


def test_analyze_terminal_digits_empty_raises():
    with pytest.raises(ValueError):
        analyze_terminal_digits([])


def test_analyze_terminal_digits_uniform_data():
    rng = np.random.default_rng(0)
    data = rng.uniform(0, 10000, size=5000)
    result = analyze_terminal_digits(data)
    assert result["mad"] < 0.01  # deve ficar proximo do uniforme esperado
    assert abs(result["round_number_excess"]) < 0.02


def test_analyze_terminal_digits_rounded_data_shows_bias():
    rng = np.random.default_rng(0)
    # numeros multiplos de 5, classico vies de "numero redondo"
    data = rng.integers(1, 2000, size=2000) * 5
    result = analyze_terminal_digits(data)
    assert result["round_number_excess"] > 0.5  # excesso bem acima do esperado (20%)
    assert result["p_value"] < 0.05


def test_analyze_terminal_digits_all_same_last_digit():
    data = [10, 20, 30, 40, 50]  # todos terminam em 0
    result = analyze_terminal_digits(data)
    assert result["observed_probs"][0] == 1.0
    assert result["mad"] > 0.15


def test_analyze_terminal_digits_output_keys():
    result = analyze_terminal_digits([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    expected_keys = {
        "n", "observed_counts", "observed_probs", "expected_probs",
        "chi2_stat", "p_value", "mad", "round_number_ratio",
        "expected_round_ratio", "round_number_excess",
    }
    assert expected_keys.issubset(result.keys())