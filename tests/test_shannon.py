import math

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


from fakenumdetect.estatisticas.ModuleShannon import _natural_digits
from fakenumdetect.estatisticas.ModuleTerminacaoDigitos import extract_last_digit


@pytest.mark.parametrize("x, esperado", [
    (0.05, [5]),            # zeros a esquerda nao sao significativos
    (0.1 + 0.2, [3]),       # sem o ruido 0.30000000000000004
    (900, [9, 0, 0]),       # zeros finais de inteiro contam
    (45.6, [4, 5, 6]),
    (1e20, [1]),            # notacao cientifica: so a mantissa
    (0, []),
])
def test_modo_all_usa_so_digitos_significativos(x, esperado):
    assert _natural_digits(x) == esperado


@pytest.mark.parametrize("position", ["first", "last", "all"])
def test_nan_e_inf_nao_derrubam_e_sao_contados(position):
    r = analyze_shannon([12.5, math.nan, math.inf, None, 37, "x"], position=position)
    assert r["n_descartados"] == 4


def test_modo_last_usa_a_mesma_regra_da_terminacao():
    valores = [3.47, 3.5, 1234, 0.35]
    assert list(extract_digits(valores, position="last")) == list(extract_last_digit(valores))
    assert list(extract_digits(valores, position="last", casas_decimais=2)) == \
        list(extract_last_digit(valores, casas_decimais=2))
