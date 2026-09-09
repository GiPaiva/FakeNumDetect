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