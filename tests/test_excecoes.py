"""Testes dos erros com nome proprio (ModuleExcecoes), previstos no TCC1.

Cada erro e disparado com dado real: o 4_breastw (notas de 1 a 10, onde a
Lei de Benford nao se aplica) e a amostra do JarFraud (colunas contabeis,
onde ela se aplica).
"""
import os

import numpy as np
import pandas as pd
import pytest

import fakenumdetect
from fakenumdetect import (
    BenfordInapplicableError,
    EmptyDataError,
    FakeNumDetectError,
    InsufficientDataError,
    InvalidDataTypeError,
    NoApplicableTechniqueError,
)
from fakenumdetect.estatisticas.ModuleBenford import analyze_first_digit
from fakenumdetect.estatisticas.ModuleConsistenciaArredondamento import comparar_arredondamento
from fakenumdetect.estatisticas.ModuleGrim import grim_test
from fakenumdetect.estatisticas.ModuleShannon import analyze_shannon
from fakenumdetect.estatisticas.ModuleSprite import sprite_test
from fakenumdetect.estatisticas.ModuleTerminacaoDigitos import analyze_terminal_digits
from fakenumdetect.pontuacao.ModuleScoreUnificado import (
    calibrate_weights,
    unified_score_average,
    unified_score_weighted,
)
from fakenumdetect.preprocessamento.ModuleLoaderADBench import load_adbench

FIX = os.path.join(os.path.dirname(__file__), "fixtures")
ERROS = [EmptyDataError, InsufficientDataError, InvalidDataTypeError,
         BenfordInapplicableError, NoApplicableTechniqueError]


@pytest.fixture(scope="module")
def breastw():
    b = load_adbench(os.path.join(FIX, "4_breastw.npz"))
    return pd.DataFrame(b.X_train, columns=[f"atributo_{j}" for j in range(b.X_train.shape[1])])


@pytest.fixture(scope="module")
def jarfraud():
    d = np.load(os.path.join(FIX, "jarfraud_colunas_amostra.npz"))
    return d["X"], list(d["feature_names"])


@pytest.mark.parametrize("erro", ERROS)
def test_todos_continuam_sendo_valueerror(erro):
    # quem ja tratava ValueError continua funcionando
    assert issubclass(erro, FakeNumDetectError) and issubclass(erro, ValueError)
    assert erro.__name__ in fakenumdetect.__all__


def test_dados_vazios():
    with pytest.raises(EmptyDataError):
        analyze_first_digit([])
    with pytest.raises(EmptyDataError):
        analyze_terminal_digits([])
    with pytest.raises(EmptyDataError):
        analyze_shannon([])
    with pytest.raises(EmptyDataError, match="vazio"):
        fakenumdetect.FakeNumDetect().fit(pd.DataFrame({"a": [], "b": []}, dtype=float))


def test_dados_insuficientes(breastw, jarfraud):
    with pytest.raises(InsufficientDataError, match="pelo menos 20 registros"):
        fakenumdetect.FakeNumDetect().fit(breastw.head(10))
    with pytest.raises(InsufficientDataError):
        sprite_test("3.00", "0.00", 1, 1, 9)
    X, nomes = jarfraud
    with pytest.raises(InsufficientDataError):
        comparar_arredondamento({nomes[0]: X[:, 0]})
    # calibracao de pesos com uma classe so (so registros genuinos)
    scores = {"isolation_forest": np.linspace(0, 100, 50), "autoencoder": np.linspace(100, 0, 50)}
    with pytest.raises(InsufficientDataError, match="DUAS classes"):
        calibrate_weights(scores, np.zeros(50))


def test_tipo_de_dado_invalido(breastw):
    texto = breastw.assign(paciente=[f"p{i}" for i in range(len(breastw))])
    with pytest.raises(InvalidDataTypeError, match="Colunas nao numericas"):
        fakenumdetect.FakeNumDetect().fit(texto)
    vazio = breastw.astype(float)
    vazio.iloc[0, 0] = np.nan
    with pytest.raises(InvalidDataTypeError, match="ausentes"):
        fakenumdetect.FakeNumDetect().fit(vazio)
    with pytest.raises(InvalidDataTypeError):
        grim_test("3.50", 0)


def test_benford_inaplicavel_so_quando_exigido(breastw, jarfraud):
    # notas de 1 a 10 nao cobrem 2 ordens de grandeza
    with pytest.raises(BenfordInapplicableError, match="ordens de grandeza"):
        analyze_first_digit(breastw.iloc[:, 0], exigir_aplicavel=True)
    # sem exigir, o comportamento e o de antes: o teste roda
    assert analyze_first_digit(breastw.iloc[:, 0])["n"] > 0
    # numa coluna contabil real a regra passa, e o resultado e o mesmo
    X, nomes = jarfraud
    vendas = X[:, nomes.index("sale")]
    assert analyze_first_digit(vendas, exigir_aplicavel=True)["p_value"] == analyze_first_digit(vendas)["p_value"]


def test_nenhuma_tecnica_aplicavel():
    with pytest.raises(NoApplicableTechniqueError):
        unified_score_average([])
    with pytest.raises(NoApplicableTechniqueError):
        unified_score_weighted([], [])
    with pytest.raises(NoApplicableTechniqueError):
        calibrate_weights({}, np.array([0, 1]))


def test_um_except_pega_todos_os_erros_de_dado(breastw):
    # um programa pode tratar todos os problemas de dado num lugar so
    pegos = []
    for chamada in (lambda: analyze_first_digit([]), lambda: grim_test("3.5", 0),
                    lambda: fakenumdetect.FakeNumDetect().fit(breastw.head(5))):
        try:
            chamada()
        except FakeNumDetectError as erro:
            pegos.append(type(erro).__name__)
    assert pegos == ["EmptyDataError", "InvalidDataTypeError", "InsufficientDataError"]
