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



# ---------------------------------------------------------------------------
# Score por registro
# ---------------------------------------------------------------------------

from fakenumdetect.estatisticas.ModuleTerminacaoDigitos import terminacao_record_suspicion_score
from fakenumdetect.ModuleExcecoes import InsufficientDataError, InvalidDataTypeError


def test_score_registro_sobe_para_final_raro_na_referencia():
    # referencia com muitos finais 0 (arredondamento humano): um registro
    # terminado em 7 e mais raro que um terminado em 0
    rng = np.random.default_rng(0)
    ref = np.concatenate([rng.integers(100, 999, 500) * 10, rng.integers(1000, 9999, 500)]).astype(float)
    s = terminacao_record_suspicion_score(np.array([12340.0, 12347.0]), ref)
    assert s[1] > s[0]


def test_score_registro_ignora_valores_pequenos_e_nan():
    ref = np.column_stack([np.arange(1000, 1200, dtype=float), np.arange(200, dtype=float)])
    X = np.array([[1003.0, 5.0], [7.0, 5.0], [np.nan, 5.0]])
    s = terminacao_record_suspicion_score(X, ref)
    # coluna 2 nunca chega a 1000: so a coluna 1 conta; sem valor elegivel, score 0
    assert s[0] > 0 and s[1] == 0 and s[2] == 0


def test_score_registro_media_das_colunas_e_suavizacao():
    # referencia uniforme: com Laplace, (20+1)/(200+10) = 0,1 -> surpresa log2(10)
    ref = np.tile(np.arange(1000, 1200, dtype=float)[:, None], (1, 2))
    s = terminacao_record_suspicion_score(np.array([[1001.0, 1002.0]]), ref)
    assert s[0] == pytest.approx(np.log2(10))


def test_score_registro_sem_coluna_aplicavel_levanta_erro():
    with pytest.raises(InsufficientDataError):
        terminacao_record_suspicion_score(np.ones((3, 2)), np.ones((500, 2)))


def test_score_registro_colunas_diferentes_levanta_erro():
    with pytest.raises(InvalidDataTypeError):
        terminacao_record_suspicion_score(np.ones((3, 2)), np.full((500, 3), 1000.0))


def test_score_registro_jarfraud_real_genuino_igual_a_referencia():
    # dado real: duas fatias genuinas do JarFraud, fora da referencia, tem o
    # mesmo score medio (a funcao nao cria diferenca onde nao ha)
    import os
    import tempfile
    from fakenumdetect.preprocessamento.ModuleLoaderJarFraud import load_jarfraud
    caminho = os.path.join(tempfile.gettempdir(), "jarfraud_full_experiment_clean.csv")
    if not os.path.exists(caminho):
        pytest.skip("CSV do JarFraud nao disponivel")
    b = load_jarfraud(caminho)
    gen = b.X[b.y == 0]
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(gen))
    ref, a, c = gen[idx[:20000]], gen[idx[20000:25000]], gen[idx[25000:30000]]
    sa = terminacao_record_suspicion_score(a, ref)
    sc = terminacao_record_suspicion_score(c, ref)
    # diferenca das medias dentro de 4 erros-padrao (so acaso de amostragem)
    erro_padrao = np.sqrt(sa.var() / len(sa) + sc.var() / len(sc))
    assert abs(sa.mean() - sc.mean()) < 4 * erro_padrao
