import pytest

from fakenumdetect.estatisticas.ModuleSprite import sprite_test


def test_sprite_feasible_known_sample():
    # [1, 2, 3, 4, 5] -> mean=3.00, sd=1.5811... -> "1.58"
    result = sprite_test("3.00", "1.58", 5, 1, 5)
    assert result["feasible"] is True
    sample = result["sample"]
    assert len(sample) == 5
    assert all(1 <= v <= 5 for v in sample)
    assert sum(sample) == 15


def test_sprite_infeasible_sd_too_high_for_scale():
    # escala 1-5, n=5, mean=3.00: sd maximo possivel e 2.0 -> 2.50 e inviavel
    result = sprite_test("3.00", "2.50", 5, 1, 5, max_iterations=1000, n_restarts=20)
    assert result["feasible"] is False
    assert result["reason"] == "no_solution_found"


def test_sprite_infeasible_due_to_mean_inconsistency():
    # media ja e inconsistente pelo GRIM (ver test_grim.py) -> sprite falha antes de buscar
    result = sprite_test("3.75", "1.00", 10, 0, 10)
    assert result["feasible"] is False
    assert result["reason"] == "mean_inconsistent_with_grim"
    assert result["grim_result"]["consistent"] is False


def test_sprite_feasible_at_theoretical_sd_boundary():
    # [1,1,3,5,5] -> mean=3.00, sd=2.00 (maximo teorico para essa escala/n)
    result = sprite_test("3.00", "2.00", 5, 1, 5, max_iterations=1000, n_restarts=20)
    assert result["feasible"] is True
    assert sum(result["sample"]) == 15


def test_sprite_invalid_n_raises():
    with pytest.raises(ValueError):
        sprite_test("3.00", "1.00", 1, 1, 5)


def test_sprite_invalid_scale_raises():
    with pytest.raises(ValueError):
        sprite_test("3.00", "1.00", 5, 5, 1)  # min_val >= max_val


def test_sprite_mean_outside_scale_bounds():
    # media 9.00 impossivel numa escala 1-5
    result = sprite_test("9.00", "1.00", 5, 1, 5)
    assert result["feasible"] is False
    assert result["reason"] == "mean_outside_scale_bounds"


def _pizza():
    import csv
    import os
    caminho = os.path.join(os.path.dirname(__file__), "fixtures", "grim_pizza_wansink.csv")
    with open(caminho, encoding="utf-8") as f:
        return [l for l in csv.DictReader(f) if l["escala_likert"] == "1"]


def _media_ok(l):
    from fakenumdetect.estatisticas.ModuleGrim import grim_test
    return grim_test(l["media"], int(l["n"]))["consistent"]


def test_sprite_dp_publicados_possiveis_artigos_pizza():
    # desvios-padrao NAO acusados por van der Zee, Anaya e Brown (2017), com
    # media consistente, escala suposta de 1 a 9: uma verificacao exata (todas
    # as somas e somas de quadrados atingiveis) confirma que os 34 sao
    # possiveis, e o SPRITE encontra amostra para todos. Antes da correcao do
    # sorteio em _step, 1,85 e 1,75 com N=60 ficava sem amostra
    casos = [l for l in _pizza() if l["dp_acusado"] == "0" and _media_ok(l)]
    assert len(casos) == 34
    nao_achou = [(l["media"], l["dp"], l["n"]) for l in casos
                 if not sprite_test(l["media"], l["dp"], int(l["n"]), 1, 9)["feasible"]]
    assert nao_achou == []


def test_sprite_dp_acusados_artigos_pizza():
    # os 12 desvios-padrao acusados pelo gabarito cuja media e consistente (o
    # 13o ja cai pela media). Um caso impossivel nunca tem amostra, qualquer
    # que seja o orcamento; a verificacao exata do experimento confirma que os
    # 13 sao impossiveis com respostas inteiras de 1 a 9. Orcamento reduzido so
    # para o teste ser rapido
    casos = [l for l in _pizza() if l["dp_acusado"] == "1" and _media_ok(l)]
    assert len(casos) == 12
    assert not any(sprite_test(l["media"], l["dp"], int(l["n"]), 1, 9, max_iterations=300, n_restarts=3)["feasible"]
                   for l in casos)


def test_step_nao_desiste_quando_ha_movimento():
    # turma com quase todas as notas iguais (o caso 1,85 e 1,75 com N=60):
    # quem desce e quem sobe saem do mesmo grupo. Antes, sortear o mesmo
    # elemento para os dois papeis devolvia False e encerrava a tentativa
    import numpy as np
    from fakenumdetect.estatisticas.ModuleSprite import _step
    rng = np.random.default_rng(0)
    for _ in range(2000):
        amostra = np.array([1] * 9 + [2] * 51)
        assert _step(amostra, True, 1, 9, 1.85, rng) is True
        assert amostra.sum() == 111  # a soma (e a media) nao muda
    # dois elementos iguais: antes, metade das vezes o mesmo era sorteado duas vezes
    assert all(_step(np.array([5, 5]), True, 1, 9, 5.0, rng) for _ in range(200))
    assert _step(np.array([1, 1]), True, 1, 9, 1.0, rng) is False  # ninguem pode descer: sem movimento
