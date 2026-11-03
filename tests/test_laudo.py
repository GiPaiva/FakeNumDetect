"""Testes do laudo do lote (ModuleLaudo) com dados reais.

JarFraud: amostra real de 5000 linhas, colunas contabeis at, ceq, cogs,
lt, ppegt, sale (seguem Benford). A referencia e uma parte das linhas e
os lotes sao outras linhas, sem sobreposicao. Pizza: estatisticas
publicadas e gabarito de van der Zee, Anaya e Brown (2017).
"""
import os

import numpy as np
import pandas as pd
import pytest

from fakenumdetect.estatisticas.ModuleBenford import analyze_first_digit
from fakenumdetect.estatisticas.ModuleShannon import analyze_shannon
from fakenumdetect.estatisticas.ModuleTerminacaoDigitos import analyze_terminal_digits
from fakenumdetect.pontuacao.ModuleLaudo import (
    ALPHA_POR_RIGOR,
    _motivo_digitos,
    conferir_publicadas,
    contagens_digitos,
    estatistica_digitos,
    gerar_laudo,
    p_digitos_coluna,
    p_registros,
    preparar_referencia,
    simes,
)

FIX = os.path.join(os.path.dirname(__file__), "fixtures")


@pytest.fixture(scope="module")
def jarfraud():
    d = np.load(os.path.join(FIX, "jarfraud_colunas_amostra.npz"))
    X, nomes = d["X"], list(d["feature_names"])
    perm = np.random.default_rng(42).permutation(len(X))
    return X[perm[:3000]], X[perm[3000:]], nomes


@pytest.fixture(scope="module")
def referencia(jarfraud):
    return preparar_referencia(jarfraud[0])


def _fabricar(lote, nomes, coluna, tipo, fracao, seed=0):
    rng = np.random.default_rng(seed)
    lote = lote.copy()
    j = nomes.index(coluna)
    col = lote[:, j]
    idx = rng.choice(len(col), size=int(fracao * len(col)), replace=False)
    if tipo == "inventado":
        lo, hi = np.percentile(col[col > 0], [1, 99])
        col[idx] = rng.uniform(lo, hi, size=len(idx))
    else:
        col[idx] = np.round(col[idx], -2)
    return lote


def test_estatisticas_iguais_as_dos_modulos(jarfraud):
    # as contas do laudo usam as mesmas regras de extracao da biblioteca
    X, _, nomes = jarfraud
    sale = X[:, nomes.index("sale")]
    mad_b = estatistica_digitos(contagens_digitos(sale, "benford").sum(0), "benford")
    assert mad_b == pytest.approx(analyze_first_digit(sale)["mad"])
    grandes = sale[np.abs(sale) >= 1000]
    mad_t = estatistica_digitos(contagens_digitos(sale, "terminacao").sum(0), "terminacao")
    assert mad_t == pytest.approx(analyze_terminal_digits(grandes)["mad"])
    h = estatistica_digitos(contagens_digitos(sale, "shannon").sum(0), "shannon")
    assert h == pytest.approx(analyze_shannon(sale[sale != 0])["normalized_entropy"])


def test_simes_e_binomial():
    assert simes([0.01, 0.04, 0.5]) == pytest.approx(0.03)
    assert simes([None, None]) is None
    r = p_registros(np.r_[np.ones(30), np.zeros(170)], 0.5)  # 30 de 200 acima; esperado 10
    assert "30 de 200" in r["achado"] and r["p"] < 0.001


def test_lotes_honestos_raramente_acusados(jarfraud, referencia):
    # 10 lotes honestos de 200 linhas, fora da referencia, regua da referencia
    _, resto, nomes = jarfraud
    acusados = [gerar_laudo(resto[i * 200:(i + 1) * 200], nomes, referencia, {}, n_sorteios=500)["p_juntas"] <= 0.05
                for i in range(10)]
    assert sum(acusados) <= 1


def test_cada_tecnica_ve_a_sua_fabricacao_e_juntas_ve_as_duas(jarfraud, referencia):
    _, resto, nomes = jarfraud
    lote = resto[:1000]
    inventado = gerar_laudo(_fabricar(lote, nomes, "sale", "inventado", 0.5), nomes, referencia, {})
    arredondado = gerar_laudo(_fabricar(lote, nomes, "at", "arredondado", 0.5), nomes, referencia, {})
    p_inv, p_arr = inventado["p_por_tecnica"], arredondado["p_por_tecnica"]
    assert p_inv["benford"] <= 0.05          # valores inventados quebram o 1o digito
    assert p_arr["terminacao"] <= 0.05       # arredondamento quebra o ultimo digito
    assert p_arr["benford"] > 0.05           # arredondar para a centena nao muda o 1o digito
    # juntas acusa os dois tipos de fabricacao (a ideia de uma tecnica cobrir a outra)
    assert inventado["p_juntas"] <= 0.05 and arredondado["p_juntas"] <= 0.05


def test_regua_teorica_e_mistura(jarfraud, referencia):
    _, resto, nomes = jarfraud
    lote = resto[:500]
    teorica = gerar_laudo(lote, nomes, referencia, {}, confianca_referencia=0)
    mistura = gerar_laudo(lote, nomes, referencia, {}, confianca_referencia=3)
    for laudo in (teorica, mistura):
        shannon = laudo["tabela"].set_index("tecnica").loc["Entropia de Shannon"]
        assert not shannon["aplicou"] and "confiança na referência 5" in shannon["achado"]
        assert laudo["p_por_tecnica"]["benford"] is not None
    # dados contabeis reais seguem Benford: a regua teorica nao acusa o lote honesto
    assert teorica["p_por_tecnica"]["benford"] > 0.05
    assert teorica["confianca_referencia"] == 0 and mistura["confianca_referencia"] == 3


def test_coluna_nao_aplicavel_diz_o_motivo(referencia, jarfraud):
    _, resto, _ = jarfraud
    r = p_digitos_coluna(referencia[0]["benford"], resto[:50, 0], "benford")
    assert r["p"] is None and "no lote" in r["motivo"]


def test_rigor_muda_so_a_decisao(jarfraud, referencia):
    _, resto, nomes = jarfraud
    lote = _fabricar(resto[:1000], nomes, "at", "arredondado", 0.1)
    a5 = gerar_laudo(lote, nomes, referencia, {}, rigor=5)
    a0 = gerar_laudo(lote, nomes, referencia, {}, rigor=0)
    assert a5["p_juntas"] == a0["p_juntas"]               # mesma suspeicao
    assert (a5["alpha"], a0["alpha"]) == (ALPHA_POR_RIGOR[5], ALPHA_POR_RIGOR[0])
    for laudo in (a5, a0):
        t = laudo["tabela"]
        aplicou = t[t["aplicou"]]
        assert all(aplicou["acusa"] == (aplicou["suspeicao"] >= 100 * (1 - laudo["alpha"]) - 0.05))
    with pytest.raises(ValueError):
        gerar_laudo(lote, nomes, referencia, {}, rigor=6)
    with pytest.raises(ValueError):
        gerar_laudo(lote, nomes, referencia, {}, confianca_referencia=2.5)


def test_grim_e_sprite_com_estatisticas_publicadas_pizza():
    pizza = pd.read_csv(os.path.join(FIX, "grim_pizza_wansink.csv"), dtype=str)
    # artigo 4, tabela 3, $8 e 3 pedacos (N = 12): o gabarito acusa 3 das 5 medias e 1 desvio-padrao
    artigo4 = pizza[(pizza["artigo"] == "4") & (pizza["tabela"] == "3") & (pizza["grupo"] == "$8, 3 pedacos")]
    artigo4 = artigo4.assign(minimo="1", maximo="9")
    r = conferir_publicadas(artigo4.assign(n=artigo4["n"].astype(int)))
    assert r["grim"]["p"] == 0.0 and r["grim"]["achado"].startswith("3 de 5")
    assert r["sprite"]["p"] == 0.0 and r["sprite"]["achado"].startswith("1 de 2")
    sem_escala = conferir_publicadas(artigo4[["media", "n"]].assign(n=artigo4["n"].astype(int)))
    assert sem_escala["sprite"]["p"] is None
    with pytest.raises(ValueError, match="texto"):
        conferir_publicadas(pd.DataFrame({"media": [3.5], "n": [10]}))


def test_laudo_pela_api_e_no_relatorio(tmp_path):
    from fakenumdetect import FakeNumDetect
    from fakenumdetect.preprocessamento.ModuleLoaderADBench import load_adbench
    b = load_adbench(os.path.join(FIX, "4_breastw.npz"))
    det = FakeNumDetect(parametros_if={"n_estimators": [50]},
                        grade_ae={"hidden_cap": [8], "dropout": [0.0]}, sparsity_lambda=0.01, epocas=20,
                        n_sorteios=200).fit(b.X_train)
    res = det.detect(b.X_test)
    t = res.laudo["tabela"].set_index("tecnica")
    assert list(t.index) == ["Isolation Forest", "Autoencoder", "Benford", "Terminação de dígitos",
                             "Entropia de Shannon", "GRIM", "SPRITE", "Juntas"]
    # notas de 1 a 10: Benford e terminacao nao se aplicam, e o laudo diz por que
    assert not t.loc["Benford", "aplicou"] and "ordens de grandeza" in t.loc["Benford", "achado"]
    # o lote de teste tem muitos tumores malignos: as tecnicas por registro acusam
    assert t.loc["Isolation Forest", "acusa"] and t.loc["Juntas", "acusa"]
    html = open(det.report(res, str(tmp_path / "r.html")), encoding="utf-8").read()
    assert "Laudo do lote: as sete técnicas" in html and "confiança na referência 5 de 5" in html
    with pytest.raises(ValueError):
        FakeNumDetect(confianca_referencia=7)


def test_motivo_de_digitos_diz_a_coluna():
    # cancer de mama de Wisconsin (scikit-learn): poucos valores >= 1000, e a
    # quantidade muda de coluna para coluna; o motivo precisa dizer qual e qual
    from sklearn.datasets import load_breast_cancer
    base = load_breast_cancer(as_frame=True)
    dados = base.data
    benignos = dados[base.target == 1].to_numpy()
    ref = preparar_referencia(benignos)
    rng = np.random.default_rng(0)
    por_coluna = {nome: p_digitos_coluna(ref[j]["terminacao"], dados.to_numpy()[:, j], "terminacao", 5, 50, rng)
                  for j, nome in enumerate(dados.columns)}
    motivo = _motivo_digitos(por_coluna)
    assert motivo.startswith("mean radius: ") and motivo.endswith("; e mais 27 colunas")
    # o mesmo motivo em todas as colunas aparece uma vez so, sem nome
    iguais = {nome: {"p": None, "motivo": "no lote: m"} for nome in dados.columns[:5]}
    assert _motivo_digitos(iguais) == "no lote: m"
