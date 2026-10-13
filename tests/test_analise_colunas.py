"""Testes da analise por coluna com dado real.

Fixture `jarfraud_colunas_amostra.npz`: 5000 linhas sorteadas (seed 42)
do CSV oficial do JarFraud (Bao et al., 2020; jarfraud_full_experiment_clean),
colunas contabeis at, ceq, cogs, lt, ppegt, sale (as 6 com mais valores
|x| >= 1000 na amostra). Dados contabeis reais seguem Benford.
"""
import os

import numpy as np
import pytest

from fakenumdetect.estatisticas.ModuleAnaliseColunas import (
    analisar_colunas,
    benford_aplicavel,
    terminacao_aplicavel,
)
from fakenumdetect.preprocessamento.ModuleLoaderADBench import load_adbench

FIX = os.path.join(os.path.dirname(__file__), "fixtures")


@pytest.fixture(scope="module")
def jarfraud():
    d = np.load(os.path.join(FIX, "jarfraud_colunas_amostra.npz"))
    return d["X"], list(d["feature_names"])


def test_breastw_nenhum_teste_aplicavel():
    # escala 1-10: Benford e Terminacao nao fazem sentido (sem a regra,
    # todas as colunas seriam rejeitadas com p ~ 0, alarme falso em massa)
    X = load_adbench(os.path.join(FIX, "4_breastw.npz")).X
    r = analisar_colunas(X)
    assert r["n_testes"] == 0
    assert r["colunas_suspeitas"] == []
    assert all(not c["benford"]["aplicavel"] and not c["terminacao"]["aplicavel"] for c in r["colunas"])


def test_jarfraud_genuino_aplicavel_e_conforme(jarfraud):
    X, nomes = jarfraud
    r = analisar_colunas(X, nomes, correcao="bh")
    assert r["n_testes"] == 12  # 6 colunas x 2 testes
    for c in r["colunas"]:
        assert c["benford"]["aplicavel"] and c["terminacao"]["aplicavel"]
        assert c["benford"]["conformidade"] == "close conformity"
    assert r["colunas_suspeitas"] == []


def test_correcao_evita_falso_positivo_dado_real(jarfraud):
    # na amostra real, 'at' tem p=0.044 no Benford: sem correcao vira
    # alarme falso; com BH, nao
    X, nomes = jarfraud
    sem = analisar_colunas(X, nomes, correcao="nenhuma", criterio="p")
    com = analisar_colunas(X, nomes, correcao="bh", criterio="p")
    assert "at" in sem["colunas_suspeitas"]
    assert "at" not in com["colunas_suspeitas"]


def test_excesso_de_poder_barrado_pelo_mad_dado_real(jarfraud):
    # repetir a amostra genuina 20x mantem a distribuicao (e o MAD) mas
    # multiplica n: o qui-quadrado passa a rejeitar desvios minusculos.
    # So pelo p-valor, colunas genuinas viram suspeitas mesmo com BH;
    # com o criterio combinado, nao.
    X, nomes = jarfraud
    X_grande = np.tile(X, (20, 1))
    so_p = analisar_colunas(X_grande, nomes, correcao="bh", criterio="p")
    combinado = analisar_colunas(X_grande, nomes, correcao="bh", criterio="p_e_mad")
    assert "at" in so_p["colunas_suspeitas"]
    assert combinado["colunas_suspeitas"] == []
    c = combinado["colunas"][nomes.index("at")]["benford"]
    assert c["rejeitado"] and not c["mad_relevante"] and not c["sinalizado"]


def test_criterio_invalido(jarfraud):
    X, nomes = jarfraud
    with pytest.raises(ValueError):
        analisar_colunas(X, nomes, criterio="mad")


def test_fabricacao_inventada_quebra_benford(jarfraud):
    X, nomes = jarfraud
    X = X.copy()
    rng = np.random.default_rng(0)
    j = nomes.index("sale")
    col = X[:, j]
    lo, hi = np.percentile(col[col > 0], [1, 99])
    # 50%: com o criterio combinado (p E MAD), 25% de valores inventados
    # fica perto do limite de MAD (0.009 a 0.017 nas 6 colunas da
    # fixture) e so metade das colunas e sinalizada; 50% e sinalizado em
    # todas. Esse custo de sensibilidade e medido no experimento.
    idx = rng.choice(len(col), size=len(col) // 2, replace=False)
    col[idx] = rng.uniform(lo, hi, size=len(idx))  # "inventado": uniforme na faixa da coluna
    r = analisar_colunas(X, nomes, correcao="bh")
    c = r["colunas"][j]
    assert c["benford"]["rejeitado"] and c["benford"]["mad_relevante"]
    assert "sale" in r["colunas_suspeitas"]
    # a Z aponta onde esta o desvio: uniforme entre ~0 e ~42,8 mil quase
    # so gera valores de 10 mil a 39 mil, comecando com 1, 2 ou 3 em partes
    # iguais; sobram 2 e 3 (Benford: 17,6% e 12,5%) e falta 1 (30,1%)
    direcao = {d["digito"]: d["direcao"] for d in c["benford"]["digitos_desviantes"]}
    assert direcao[2] == direcao[3] == "excesso" and direcao[1] == "falta"


def test_z_e_informativa_nao_muda_a_suspeita(jarfraud):
    # na fixture genuina, 'at' e 'sale' tem um digito desviante cada (n ~5 mil),
    # mas o desvio e pequeno (MAD) e nenhuma coluna e suspeita
    X, nomes = jarfraud
    r = analisar_colunas(X, nomes, correcao="bh")
    com_desvio = {c["nome"] for c in r["colunas"] if c["benford"]["digitos_desviantes"]}
    assert com_desvio == {"at", "sale"}
    assert r["colunas_suspeitas"] == []
    d = r["colunas"][nomes.index("sale")]["benford"]["digitos_desviantes"][0]
    assert set(d) == {"digito", "z", "p_ajustado", "direcao"}


def test_ponto_cego_coluna_totalmente_inventada(jarfraud):
    # LIMITACAO documentada: se a coluna INTEIRA e inventada (uniforme),
    # ela deixa de cobrir 2 ordens de grandeza e a regra de
    # aplicabilidade declara Benford nao aplicavel; a regra nao distingue
    # "naturalmente estreita" de "fabricada estreita".
    X, nomes = jarfraud
    X = X.copy()
    rng = np.random.default_rng(0)
    j = nomes.index("sale")
    lo, hi = np.percentile(X[:, j][X[:, j] > 0], [1, 99])
    X[:, j] = rng.uniform(lo, hi, size=len(X))
    c = analisar_colunas(X, nomes)["colunas"][j]
    assert not c["benford"]["aplicavel"]
    assert not c["suspeita"]


def test_fabricacao_arredondada_quebra_terminacao(jarfraud):
    X, nomes = jarfraud
    X = X.copy()
    rng = np.random.default_rng(0)
    j = nomes.index("cogs")
    col = X[:, j]
    idx = rng.choice(len(col), size=len(col) // 4, replace=False)
    col[idx] = np.round(col[idx], -2)  # "arredondado": para a centena
    r = analisar_colunas(X, nomes, correcao="bh")
    c = r["colunas"][j]
    assert c["terminacao"]["rejeitado"]
    assert c["terminacao"]["excesso_redondos"] > 0


def test_regras_de_aplicabilidade():
    rng = np.random.default_rng(0)
    assert not benford_aplicavel(rng.uniform(260, 266, 500))["aplicavel"]  # faixa estreita
    assert not benford_aplicavel(rng.lognormal(0, 3, 50))["aplicavel"]  # poucos valores
    assert benford_aplicavel(rng.lognormal(0, 3, 500))["aplicavel"]
    assert not terminacao_aplicavel(rng.uniform(0, 10, 500))["aplicavel"]  # numeros pequenos
    ap = terminacao_aplicavel(np.concatenate([rng.uniform(0, 10, 500), rng.uniform(1000, 9999, 200)]))
    assert ap["aplicavel"] and len(ap["valores"]) == 200  # so os |x| >= 1000 entram


def test_ignora_nan_e_valida_entrada(jarfraud):
    X, nomes = jarfraud
    X = X.copy()
    X[:10, 0] = np.nan
    r = analisar_colunas(X, nomes)
    assert r["colunas"][0]["benford"]["n"] <= len(X) - 10
    with pytest.raises(ValueError):
        analisar_colunas(X, nomes[:2])
    with pytest.raises(ValueError):
        analisar_colunas(X[:, 0])
