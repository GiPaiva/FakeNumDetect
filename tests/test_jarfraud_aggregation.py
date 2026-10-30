import os

import pytest

from fakenumdetect.preprocessamento.ModuleLoaderJarFraud import aggregate_by_company
from fakenumdetect.estatisticas.ModuleGrim import grim_test

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "jarfraud_multiyear_sample.csv")


def test_aggregate_by_company_shapes():
    records = aggregate_by_company(FIXTURE_PATH, variable="at", min_years=2)
    # valores confirmados contra a amostra real (13 empresas, todas com >=2 anos)
    assert len(records) == 13


def test_aggregate_by_company_label_is_one_if_any_year_fraud():
    records = aggregate_by_company(FIXTURE_PATH, variable="at", min_years=2)
    fraud_companies = [r for r in records if r["label"] == 1]
    assert len(fraud_companies) == 3


def test_aggregate_by_company_respects_min_years():
    # com min_years muito alto, nenhuma empresa (das que tem no maximo 25 anos) deveria sobrar
    records = aggregate_by_company(FIXTURE_PATH, variable="at", min_years=100)
    assert len(records) == 0


def test_aggregate_by_company_mean_sd_are_valid_strings():
    records = aggregate_by_company(FIXTURE_PATH, variable="at", min_years=2)
    for r in records:
        assert isinstance(r["mean_str"], str)
        assert isinstance(r["sd_str"], str)
        assert float(r["mean_str"]) >= 0  # 'at' (ativos totais) nao e negativo
        assert float(r["sd_str"]) >= 0


def test_aggregate_by_company_invalid_variable_raises():
    with pytest.raises(ValueError):
        aggregate_by_company(FIXTURE_PATH, variable="coluna_que_nao_existe")


def test_aggregate_by_company_feeds_grim_directly():
    """Teste de integracao: confirma que a saida da agregacao alimenta o
    GRIM sem adaptacao extra, e documenta o achado metodologico real:
    GRIM classifica quase tudo como inconsistente para dado financeiro
    continuo (nao inteiro), o que e esperado e nao um bug."""
    records = aggregate_by_company(FIXTURE_PATH, variable="at", min_years=2)
    results = [grim_test(r["mean_str"], r["n"]) for r in records]
    assert len(results) == len(records)
    # confirma o achado documentado: quase todas inconsistentes p/ dado continuo
    inconsistent_ratio = sum(not r["consistent"] for r in results) / len(results)
    assert inconsistent_ratio > 0.8