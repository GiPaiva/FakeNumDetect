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


def test_grim_concorda_com_especialistas_artigos_pizza():
    # 97 medias publicadas em tres artigos de pizza do laboratorio de Wansink;
    # gabarito: apendice de van der Zee, Anaya e Brown (2017), que acusa 44
    # (42 medias e 2 porcentagens). A unica divergencia e um empate exato:
    # 107/40 = 2,675, que a biblioteca arredonda para 2,68 (metade para cima
    # e metade para par) e o gabarito aceitou como 2,67 (arredondamento
    # "conservador", em qualquer direcao)
    import csv
    import os
    caminho = os.path.join(os.path.dirname(__file__), "fixtures", "grim_pizza_wansink.csv")
    with open(caminho, encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    acusa = [not grim_test(l["media"], int(l["n"]))["consistent"] for l in linhas]
    gabarito = [l["media_acusada"] == "1" for l in linhas]
    assert len(linhas) == 97 and sum(gabarito) == 44
    assert all(a for a, g in zip(acusa, gabarito) if g)  # todas as acusadas pelo gabarito
    divergentes = [l for l, a, g in zip(linhas, acusa, gabarito) if a != g]
    assert [(l["media"], l["n"]) for l in divergentes] == [("2.67", "40")]
    assert grim_test("2.67", 40)["predicted_mean"] == 2.675