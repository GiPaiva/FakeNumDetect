"""
ModuleTerminacaoDigitos.py

Teste de Terminacao de Digitos (last-digit / terminal-digit test):
verifica se o ULTIMO digito de um conjunto de numeros segue a
distribuicao uniforme esperada (cada digito 0-9 com probabilidade 10%).

Fundamentacao: para distribuicoes continuas "bem comportadas" (funcao de
distribuicao absolutamente continua), o ultimo digito de medicoes tende
a ser aproximadamente uniforme (resultado formal, nao so heuristico -- ver
referencia). Desvios sistematicos da uniformidade (ex.: excesso de
digitos 0 e 5) sao um indicio classico de arredondamento, estimativa ou
fabricacao de dados -- o chamado "round number bias" ou "preferencia por
numeros redondos", bem documentado na literatura de psychological pricing
e auditoria contabil.

IMPORTANTE - escopo desta implementacao:
Assim como no ModuleShannon, nao existe um limiar de MAD universalmente
estabelecido para este teste especifico (o Nigrini, 2012, Table 7.1,
cobre 1o digito, 2o digito e primeiros-dois-digitos de Benford, nao o
ultimo digito uniforme). Por isso este modulo reporta as metricas (MAD,
qui-quadrado, p-valor, excesso de numeros redondos) sem classificar
automaticamente como "suspeito"/"normal" -- essa interpretacao fica para
uma etapa posterior (comparacao entre datasets, ou o score unificado).

Referencia:
    JUDGE, G.; SCHECHTER, L. Detecting problems in survey data using
    Benford's Law. Journal of Human Resources, v. 44, n. 1, 2009.
    (discussao do last-digit test como complemento ao Benford)
"""

from typing import Iterable

import numpy as np
from scipy.stats import chisquare

from fakenumdetect.ModuleExcecoes import EmptyDataError

ROUND_DIGITS = {0, 5}
EXPECTED_ROUND_RATIO = len(ROUND_DIGITS) / 10  # 0.2, sob uniformidade


def extract_last_digit(data: Iterable[float]) -> np.ndarray:
    """Extrai o ultimo digito (unidade) de cada numero, apos arredondar
    para o inteiro mais proximo. Valores None/invalidos sao descartados.
    """
    digits = []
    for x in data:
        if x is None:
            continue
        try:
            x = float(x)
        except (TypeError, ValueError):
            continue
        digits.append(int(round(abs(x))) % 10)
    return np.array(digits)


def uniform_digit_probs() -> np.ndarray:
    """Distribuicao esperada sob uniformidade: 10% para cada digito 0-9."""
    return np.full(10, 0.1)


def analyze_terminal_digits(data: Iterable[float]) -> dict:
    """Executa o teste de Terminacao de Digitos sobre um conjunto de dados.

    Retorna contagens observadas, probabilidades observadas e esperadas
    (uniforme), estatistica qui-quadrado, p-valor, MAD, e a proporcao de
    "numeros redondos" (terminados em 0 ou 5) comparada ao esperado sob
    uniformidade (20%).
    """
    digits = extract_last_digit(data)
    n = len(digits)
    if n == 0:
        raise EmptyDataError("Nenhum digito valido encontrado para analise.")

    counts = np.array([np.sum(digits == d) for d in range(10)])
    observed_probs = counts / n
    expected_probs = uniform_digit_probs()
    expected_counts = expected_probs * n

    chi2_stat, p_value = chisquare(f_obs=counts, f_exp=expected_counts)
    mad = float(np.mean(np.abs(observed_probs - expected_probs)))

    round_number_count = int(sum(counts[d] for d in ROUND_DIGITS))
    round_number_ratio = round_number_count / n

    return {
        "n": n,
        "observed_counts": counts,
        "observed_probs": observed_probs,
        "expected_probs": expected_probs,
        "chi2_stat": float(chi2_stat),
        "p_value": float(p_value),
        "mad": mad,
        "round_number_ratio": round_number_ratio,
        "expected_round_ratio": EXPECTED_ROUND_RATIO,
        "round_number_excess": round_number_ratio - EXPECTED_ROUND_RATIO,
    }