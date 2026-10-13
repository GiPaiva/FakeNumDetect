import os
import re

import numpy as np
import pytest

from fakenumdetect.relatorio.ModuleRelatorio import gerar_relatorio_html
from fakenumdetect.estatisticas.ModuleAnaliseColunas import analisar_colunas
from fakenumdetect.preprocessamento.ModuleLoaderADBench import load_adbench
from fakenumdetect.ml.ModuleIsolationForest import calibrate_isolation_forest, raw_suspicion_score
from fakenumdetect.pontuacao.ModuleScoreUnificado import normalize_isolation_forest

FIX = os.path.join(os.path.dirname(__file__), "fixtures")


def _imagens(html):
    return len(re.findall(r"data:image/png;base64,", html))


@pytest.fixture(scope="module")
def analise_jarfraud_fabricada():
    # fixture real do JarFraud com metade da coluna 'sale' inventada
    d = np.load(os.path.join(FIX, "jarfraud_colunas_amostra.npz"))
    X, nomes = d["X"].copy(), list(d["feature_names"])
    rng = np.random.default_rng(0)
    j = nomes.index("sale")
    lo, hi = np.percentile(X[:, j][X[:, j] > 0], [1, 99])
    idx = rng.choice(len(X), size=len(X) // 2, replace=False)
    X[idx, j] = rng.uniform(lo, hi, size=len(idx))
    return analisar_colunas(X, nomes, correcao="bh")


@pytest.fixture(scope="module")
def scores_breastw():
    b = load_adbench(os.path.join(FIX, "4_breastw.npz"))
    modelo = calibrate_isolation_forest(b.X_train, b.X_val, param_grid={"n_estimators": [50], "contamination": [0.01]})["model"]
    val = normalize_isolation_forest(raw_suspicion_score(modelo, b.X_val))
    teste = normalize_isolation_forest(raw_suspicion_score(modelo, b.X_test))
    return teste, float(np.percentile(val, 95))


def test_relatorio_por_coluna_dado_real(tmp_path, analise_jarfraud_fabricada):
    caminho = gerar_relatorio_html(str(tmp_path / "r.html"), analise_colunas=analise_jarfraud_fabricada)
    html = open(caminho, encoding="utf-8").read()
    assert "Análise por coluna" in html and "Análise por registro" not in html
    assert analise_jarfraud_fabricada["colunas_suspeitas"] == ["sale"]
    assert '<tr class="suspeita">\n    <td>sale</td>' in html
    assert _imagens(html) == 1  # so o grafico de Benford da coluna suspeita
    # legenda da estatistica Z embaixo do grafico
    assert "Dígitos fora do esperado: 1 (falta), 2 (excesso), 3 (excesso)" in html
    assert "não é prova" in html


def test_relatorio_por_registro_dado_real(tmp_path, scores_breastw):
    scores, limiar = scores_breastw
    html = open(gerar_relatorio_html(str(tmp_path / "r.html"), scores_registros=scores,
                                     limiar_registros=limiar, top_n=10), encoding="utf-8").read()
    n_susp = int((scores >= limiar).sum())
    assert re.search(r"Registros suspeitos</div><div class=\"valor\">%d<" % n_susp, html)
    assert html.count("<td>sim</td>") + html.count("<td>não</td>") == 10  # top_n linhas
    assert _imagens(html) == 1  # histograma
    assert "Análise por coluna" not in html


def test_relatorio_completo_tem_os_dois_niveis(tmp_path, scores_breastw, analise_jarfraud_fabricada):
    scores, limiar = scores_breastw
    html = open(gerar_relatorio_html(str(tmp_path / "r.html"), scores_registros=scores, limiar_registros=limiar,
                                     analise_colunas=analise_jarfraud_fabricada), encoding="utf-8").read()
    assert "1. Análise por registro" in html and "2. Análise por coluna" in html
    assert _imagens(html) == 2


def test_colunas_nao_testadas_viram_resumo_dado_real(tmp_path):
    # breastw: nenhuma coluna testavel (escala 1-10); o relatorio deve
    # resumir, e nao listar uma linha de tabela por coluna
    X = load_adbench(os.path.join(FIX, "4_breastw.npz")).X
    analise = analisar_colunas(X)
    html = open(gerar_relatorio_html(str(tmp_path / "r.html"), analise_colunas=analise), encoding="utf-8").read()
    assert "Colunas não testadas (9)" in html
    assert "Nenhuma coluna pôde ser testada" in html
    assert "<th>Coluna</th>" not in html
    assert "cobre poucas ordens de grandeza" in html  # motivo agrupado, sem os numeros de cada coluna


def test_nomes_sao_escapados(tmp_path):
    X = np.random.default_rng(0).lognormal(0, 3, size=(500, 1))
    analise = analisar_colunas(X, ["<script>alert(1)</script>"])
    html = open(gerar_relatorio_html(str(tmp_path / "r.html"), analise_colunas=analise), encoding="utf-8").read()
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


def test_validacao_de_entrada(tmp_path):
    c = str(tmp_path / "r.html")
    with pytest.raises(ValueError):
        gerar_relatorio_html(c)
    with pytest.raises(ValueError):
        gerar_relatorio_html(c, scores_registros=[10, 120], limiar_registros=50)
    with pytest.raises(ValueError):
        gerar_relatorio_html(c, scores_registros=[10, 20])
    with pytest.raises(ValueError):
        gerar_relatorio_html(c, scores_registros=[10, 20], limiar_registros=15, ids_registros=["a"])


def test_nao_troca_o_backend_do_matplotlib(tmp_path, scores_breastw):
    # num notebook, trocar o backend global faria os graficos da usuaria
    # pararem de aparecer; o modulo nao pode fazer isso nem ao ser importado
    import importlib

    import matplotlib

    import fakenumdetect.relatorio.ModuleRelatorio as modulo

    anterior = matplotlib.get_backend()
    matplotlib.use("svg")
    try:
        importlib.reload(modulo)
        scores, limiar = scores_breastw
        modulo.gerar_relatorio_html(str(tmp_path / "r.html"), scores_registros=scores, limiar_registros=limiar)
        assert matplotlib.get_backend() == "svg"
    finally:
        matplotlib.use(anterior)
