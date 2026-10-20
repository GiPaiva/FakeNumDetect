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
from typing import Iterable, Literal, Optional

import numpy as np

from fakenumdetect.ModuleExcecoes import EmptyDataError
from fakenumdetect.estatisticas.ModuleTerminacaoDigitos import extract_last_digit

DigitPosition = Literal["first", "last", "all"]


def _significant_digit_string(x: float) -> str:
    """Mesma logica usada no ModuleBenford: digitos significativos via
    notacao cientifica (usada apenas para o modo 'first')."""
    x = abs(x)
    s = f"{x:.10e}"
    return s.split("e")[0].replace(".", "")


def _natural_digits(x: float) -> list:
    """Digitos significativos do numero, sem completar com zeros
    artificiais (modo "all").

    Ex.: 45.6 -> [4, 5, 6]; 900 -> [9, 0, 0]; 0.05 -> [5] (zeros a
    esquerda nao sao significativos); 0.1 + 0.2 -> [3] (o numero e escrito
    com no maximo 15 algarismos significativos, o que descarta o ruido do
    ponto flutuante, 0.30000000000000004); 0 -> [] (sem algarismo
    significativo). Notacao cientifica (1e20) usa so a mantissa.
    """
    s = f"{abs(x):.15g}".split("e")[0].replace(".", "").lstrip("0")
    return [int(ch) for ch in s]


def _finitos(data: Iterable[float]) -> list:
    """Valores numericos finitos (descarta None, nao numericos, NaN e inf)."""
    validos = []
    for x in data:
        if x is None:
            continue
        try:
            x = float(x)
        except (TypeError, ValueError):
            continue
        if math.isfinite(x):
            validos.append(x)
    return validos


def extract_digits(data: Iterable[float], position: DigitPosition = "all",
                   casas_decimais: Optional[int] = None) -> np.ndarray:
    """Extrai digitos de um conjunto de numeros.

    position:
        "first" - apenas o primeiro digito significativo de cada numero.
        "last"  - o ultimo digito, com a mesma regra do teste de
                  terminacao (extract_last_digit): o digito das unidades
                  ou, com `casas_decimais`, o da casa decimal declarada.
        "all"   - todos os digitos significativos de cada numero.
    None, valores nao numericos, NaN e infinitos sao descartados.
    """
    if position == "last":
        return extract_last_digit(data, casas_decimais=casas_decimais)
    digits = []
    for x in _finitos(data):
        x = abs(x)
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


def analyze_shannon(data: Iterable[float], position: DigitPosition = "all",
                    casas_decimais: Optional[int] = None) -> dict:
    """Executa a analise de entropia de Shannon sobre um conjunto de dados.

    `casas_decimais` so vale para position="last" (ver extract_digits).

    Retorna a entropia observada, a entropia maxima teorica (distribuicao
    uniforme sobre 10 digitos), a entropia normalizada (0 a 1, onde 1 =
    maximamente aleatoria/uniforme), a redundancia (1 - normalizada) e
    quantos valores foram descartados (None, nao numericos, NaN ou inf).
    """
    dados = list(data)
    digits = extract_digits(dados, position=position, casas_decimais=casas_decimais)
    probs = digit_frequencies(digits, n_categories=10)

    entropy = shannon_entropy(probs)
    max_entropy = math.log2(10)
    normalized = entropy / max_entropy if max_entropy > 0 else 0.0

    return {
        "n": len(digits),
        "n_descartados": len(dados) - len(_finitos(dados)),
        "position": position,
        "digit_probs": probs,
        "entropy": entropy,
        "max_entropy": max_entropy,
        "normalized_entropy": normalized,
        "redundancy": 1 - normalized,
    }