import numpy as np
import pytest

from fakenumdetect.estatisticas.ModuleShannon import (
    extract_digits,
    digit_frequencies,
    shannon_entropy,
    analyze_shannon,
)


def test_extract_digits_last():
    digits = extract_digits([123, 45.6, 900], position="last")
    assert list(digits) == [3, 6, 0]  # round(45.6) = 46 -> ultimo digito 6


def test_extract_digits_first():
    digits = extract_digits([123, 45.6, 900], position="first")
    assert list(digits) == [1, 4, 9]


def test_extract_digits_all():
    digits = extract_digits([12], position="all")
    assert list(digits) == [1, 2]


def test_digit_frequencies_sum_to_one():
    digits = np.array([1, 1, 2, 3, 3, 3])
    probs = digit_frequencies(digits)
    assert len(probs) == 10
    assert np.isclose(probs.sum(), 1.0)


def test_digit_frequencies_empty_raises():
    with pytest.raises(ValueError):
        digit_frequencies(np.array([]))


def test_shannon_entropy_uniform_is_maximal():
    probs = np.array([0.1] * 10)
    entropy = shannon_entropy(probs)
    assert np.isclose(entropy, np.log2(10))


def test_shannon_entropy_constant_is_zero():
    probs = np.zeros(10)
    probs[5] = 1.0
    entropy = shannon_entropy(probs)
    assert entropy == 0.0


def test_analyze_shannon_uniform_data():
    rng = np.random.default_rng(0)
    data = rng.integers(0, 10, size=5000).tolist()
    result = analyze_shannon(data, position="last")
    assert result["normalized_entropy"] > 0.95  # proximo do maximo teorico


def test_analyze_shannon_low_entropy_data():
    # todos os numeros terminam em 0 ou 5: apenas 2 categorias possiveis
    data = [10, 20, 30, 45, 55, 65, 100, 105, 205, 300]
    result = analyze_shannon(data, position="last")
    expected = np.log2(2) / np.log2(10)
    assert np.isclose(result["normalized_entropy"], expected, atol=1e-6)


def test_analyze_shannon_constant_data():
    data = [42] * 50
    result = analyze_shannon(data, position="last")
    assert result["entropy"] == 0.0
    assert result["normalized_entropy"] == 0.0
    assert result["redundancy"] == 1.0