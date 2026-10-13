"""
ModuleShannon.py

Entropia de Shannon aplicada a distribuicao de digitos de um conjunto de
dados numericos. E uma medida generica de "quao aleatoria/imprevisivel"
e a distribuicao de digitos observada.

Motivacao: numeros fabricados por seres humanos tendem a apresentar
entropia mais baixa que numeros genuinos, devido a vieses cognitivos
(evitar repeticao, preferir certos digitos, criar padroes "bonitos
demais"). Entropia mais baixa = distribuicao mais concentrada/previsivel.

IMPORTANTE - escopo desta implementacao:
Nao existe, na literatura, um limiar universal de "conformidade" para
entropia de Shannon como existe para o MAD de Benford (Nigrini, 2012).
Por isso este modulo reporta as metricas (entropia, entropia maxima
teorica, entropia normalizada) sem classificar automaticamente o
resultado como "suspeito" ou "normal" — essa interpretacao fica para uma
etapa posterior (comparacao entre datasets, score unificado).

Este modulo e independente do teste de Terminacao de Digitos: aqui a
posicao do digito analisada e configuravel (primeiro, ultimo, ou todos
os digitos significativos), e o foco e a entropia como medida geral de
aleatoriedade, nao a conformidade com uma distribuicao uniforme especifica.

Referencia:
    SHANNON, C. E. A Mathematical Theory of Communication. Bell System
    Technical Journal, v. 27, n. 3, p. 379-423, 1948.
"""

import math
from typing import Iterable, Literal

import numpy as np

from fakenumdetect.ModuleExcecoes import EmptyDataError

DigitPosition = Literal["first", "last", "all"]


def _significant_digit_string(x: float) -> str:
    """Mesma logica usada no ModuleBenford: digitos significativos via
    notacao cientifica (usada apenas para o modo 'first')."""
    x = abs(x)
    s = f"{x:.10e}"
    return s.split("e")[0].replace(".", "")


def _natural_digits(x: float) -> list:
    """Digitos reais do numero, sem completar com zeros artificiais.

    Diferente de `_significant_digit_string`, aqui usamos a representacao
    natural do numero (ex.: 45.6 -> [4, 5, 6], 900 -> [9, 0, 0]) — util
    para o modo "all", onde queremos os digitos que realmente aparecem no
    numero, nao uma mantissa preenchida artificialmente.

    Limitacao conhecida: para numeros muito grandes ou muito pequenos,
    `repr()` pode retornar notacao cientifica; esses casos extremos nao
    sao tratados nesta primeira versao.
    """
    x = abs(x)
    s = str(int(x)) if x == int(x) else repr(x)
    return [int(ch) for ch in s if ch.isdigit()]


def extract_digits(data: Iterable[float], position: DigitPosition = "all") -> np.ndarray:
    """Extrai digitos de um conjunto de numeros.

    position:
        "first" - apenas o primeiro digito significativo de cada numero.
        "last"  - apenas o ultimo digito (unidade) de cada numero inteiro
                  (numeros sao arredondados para o inteiro mais proximo).
        "all"   - todos os digitos significativos de cada numero.
    """
    digits = []
    for x in data:
        if x is None:
            continue
        x = abs(float(x))
        if position == "last":
            digits.append(int(round(x)) % 10)
            continue
        if x == 0:
            continue
        if position == "first":
            mantissa = _significant_digit_string(x)
            digits.append(int(mantissa[0]))
        else:  # "all"
            digits.extend(_natural_digits(x))
    return np.array(digits)


def digit_frequencies(digits: np.ndarray, n_categories: int = 10) -> np.ndarray:
    """Retorna as probabilidades observadas de cada digito (0 a n_categories-1)."""
    n = len(digits)
    if n == 0:
        raise EmptyDataError("Nenhum digito valido encontrado para analise.")
    counts = np.array([np.sum(digits == d) for d in range(n_categories)])
    return counts / n


def shannon_entropy(probs: np.ndarray) -> float:
    """Entropia de Shannon (em bits) de uma distribuicao de probabilidades.

    Categorias com probabilidade zero sao ignoradas (0 * log2(0) := 0).
    """
    probs = probs[probs > 0]
    entropy = float(-np.sum(probs * np.log2(probs)))
    return entropy + 0.0  # normaliza eventual -0.0 para 0.0


def analyze_shannon(data: Iterable[float], position: DigitPosition = "all") -> dict:
    """Executa a analise de entropia de Shannon sobre um conjunto de dados.

    Retorna a entropia observada, a entropia maxima teorica (distribuicao
    uniforme sobre 10 digitos), a entropia normalizada (0 a 1, onde 1 =
    maximamente aleatoria/uniforme) e a redundancia (1 - normalizada).
    """
    digits = extract_digits(data, position=position)
    probs = digit_frequencies(digits, n_categories=10)

    entropy = shannon_entropy(probs)
    max_entropy = math.log2(10)
    normalized = entropy / max_entropy if max_entropy > 0 else 0.0

    return {
        "n": len(digits),
        "position": position,
        "digit_probs": probs,
        "entropy": entropy,
        "max_entropy": max_entropy,
        "normalized_entropy": normalized,
        "redundancy": 1 - normalized,
    }