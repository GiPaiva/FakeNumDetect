import pytest

from fakenumdetect.estatisticas.ModuleGrim import (
    parse_decimal_places,
    grim_test,
    grim_test_batch,
    grim_summary,
)


def test_parse_decimal_places():
    assert parse_decimal_places("3.86") == 2
    assert parse_decimal_places("3.8") == 1
    assert parse_decimal_places("4") == 0


def test_grim_consistent_exact_division():
    # 37 / 10 = 3.7 exatamente -> media possivel
    result = grim_test("3.7", 10)
    assert result["consistent"] is True
    assert result["predicted_sum"] == 37


def test_grim_inconsistent_case():
    # 3.75 * 10 = 37.5 -> soma mais provavel = 38 -> media reconstruida = 3.8 != 3.75
    result = grim_test("3.75", 10)
    assert result["consistent"] is False
    assert result["predicted_mean"] == 3.8


def test_grim_consistent_repeating_decimal():
    # 7 / 3 = 2.3333... -> arredondado para 2.33
    result = grim_test("2.33", 3)
    assert result["consistent"] is True
    assert result["predicted_sum"] == 7


def test_grim_dual_rounding_half_up():
    # 9 / 8 = 1.125 -> half-up arredonda para 1.13
    result = grim_test("1.13", 8)
    assert result["consistent"] is True
    assert result["rounded_half_up"] == 1.13


def test_grim_dual_rounding_half_even():
    # 9 / 8 = 1.125 -> half-even (banker's rounding) arredonda para 1.12
    result = grim_test("1.12", 8)
    assert result["consistent"] is True
    assert result["rounded_half_even"] == 1.12


def test_grim_invalid_n_raises():
    with pytest.raises(ValueError):
        grim_test("3.5", 0)
    with pytest.raises(ValueError):
        grim_test("3.5", -5)


def test_grim_batch_and_summary():
    reports = [("3.7", 10), ("3.75", 10), ("2.33", 3)]
    results = grim_test_batch(reports)
    summary = grim_summary(results)

    assert summary["total"] == 3
    assert summary["consistent"] == 2
    assert summary["inconsistent"] == 1
    assert summary["inconsistent_ratio"] == pytest.approx(1 / 3)