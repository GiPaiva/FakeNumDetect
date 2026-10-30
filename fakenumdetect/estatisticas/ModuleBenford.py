"""
ModuleBenford.py

Lei de Benford - testes de conformidade para o 1º e 2º dígito significativo.

Referencias:
    NIGRINI, M. J. Benford's Law: Applications for Forensic Accounting, Auditing,
    and Fraud Detection. Hoboken: John Wiley & Sons, 2012.
    HILL, T. P. A statistical derivation of the significant-digit law.
    Statistical Science, v. 10, n. 4, p. 354-363, 1995.
"""

import math
import warnings
from typing import Iterable

import numpy as np
from scipy.stats import chisquare, norm

from fakenumdetect.avaliacao.ModuleCorrecaoMultipla import corrigir_pvalores
from fakenumdetect.ModuleExcecoes import BenfordInapplicableError, EmptyDataError

# ---------------------------------------------------------------------------
# Distribuicoes esperadas pela Lei de Benford
# ---------------------------------------------------------------------------

def benford_first_digit_probs() -> np.ndarray:
    """Probabilidade esperada de cada primeiro digito (1 a 9)."""
    return np.array([math.log10(1 + 1 / d) for d in range(1, 10)])


def benford_second_digit_probs() -> np.ndarray:
    """Probabilidade esperada de cada segundo digito (0 a 9)."""
    probs = []
    for d in range(0, 10):
        p = sum(math.log10(1 + 1 / (10 * k + d)) for k in range(1, 10))
        probs.append(p)
    return np.array(probs)


# ---------------------------------------------------------------------------
# Extracao de digitos
# ---------------------------------------------------------------------------

def _significant_digit_string(x: float) -> str:
    """Retorna os digitos significativos de um numero, em notacao cientifica.

    Limitacao conhecida: numeros com poucas casas decimais reais sao
    completados com zeros na mantissa (ex.: 5.0 -> "5000...").
    Isso pode influenciar levemente o teste do 2o digito em datasets com
    baixa precisao decimal. Sera revisitado se necessario.
    """
    x = abs(x)
    s = f"{x:.10e}"  # ex.: "1.2345678900e+03"
    mantissa = s.split("e")[0].replace(".", "")
    return mantissa


def extract_first_digit(data: Iterable[float]) -> np.ndarray:
    """Extrai o primeiro digito significativo (1-9) de cada numero.

    Zeros, None, NaN e infinitos sao descartados.
    """
    digits = []
    for x in data:
        if x is None:
            continue
        x = abs(float(x))
        if x == 0 or not math.isfinite(x):
            continue
        digits.append(int(_significant_digit_string(x)[0]))
    return np.array(digits)


def extract_second_digit(data: Iterable[float]) -> np.ndarray:
    """Extrai o segundo digito significativo (0-9) de cada numero.

    Somente valores com |x| >= 10 sao considerados, como em Nigrini (2012).
    Abaixo disso a mantissa em notacao cientifica e completada com zeros
    (ex.: 5 -> "5000..."), e o numero 5 seria contado como 2o digito 0.
    Zeros, None, NaN, infinitos e valores com |x| < 10 sao descartados.
    """
    digits = []
    for x in data:
        if x is None:
            continue
        x = abs(float(x))
        if x < 10 or not math.isfinite(x):
            continue
        digits.append(int(_significant_digit_string(x)[1]))
    return np.array(digits)


# ---------------------------------------------------------------------------
# Metricas de conformidade
# ---------------------------------------------------------------------------

def mean_absolute_deviation(observed_probs: np.ndarray, expected_probs: np.ndarray) -> float:
    """MAD = media das diferencas absolutas entre proporcoes observadas e esperadas."""
    return float(np.mean(np.abs(observed_probs - expected_probs)))


def classify_mad_first_digit(mad: float) -> str:
    """Classificacao de conformidade do MAD para o 1o digito (Nigrini, 2012)."""
    if mad < 0.006:
        return "close conformity"
    if mad < 0.012:
        return "acceptable conformity"
    if mad < 0.015:
        return "marginally acceptable conformity"
    return "nonconformity"


def classify_mad_second_digit(mad: float) -> str:
    """Classificacao de conformidade do MAD para o 2o digito (Nigrini, 2012)."""
    if mad < 0.008:
        return "close conformity"
    if mad < 0.010:
        return "acceptable conformity"
    if mad < 0.012:
        return "marginally acceptable conformity"
    return "nonconformity"


def estatistica_z(counts, expected_probs, digit_range, alpha: float = 0.05) -> list:
    """Estatistica Z de cada digito (Nigrini, 2012, cap. 5):

        z = (|p_o - p_e| - 1/(2n)) / sqrt(p_e (1 - p_e) / n)

    O termo 1/(2n) e a correcao de continuidade, usada so quando e menor
    que |p_o - p_e| (como em Nigrini). O p-valor e bilateral pela normal
    padrao, e os p-valores dos digitos sao corrigidos por
    Benjamini-Hochberg, porque sao varios testes sobre a mesma coluna.

    A Z aponta QUAIS digitos se afastam do esperado; ela nao decide se a
    coluna e suspeita. Com n grande, ela acusa diferencas minusculas
    (mesma razao de o MAD entrar no criterio da analise por coluna).

    Retorna uma lista, um item por digito, com 'digito', 'z', 'p_valor',
    'p_ajustado', 'desviante' (p_ajustado <= alpha) e 'direcao'
    ('excesso' se p_o > p_e, 'falta' caso contrario).
    """
    counts = np.asarray(counts, dtype=float)
    n = counts.sum()
    if n == 0:
        raise EmptyDataError("Nenhum digito valido encontrado para analise.")
    p_o = counts / n
    p_e = np.asarray(expected_probs, dtype=float)
    dif = np.abs(p_o - p_e)
    correcao = 1 / (2 * n)
    z = np.where(correcao < dif, dif - correcao, dif) / np.sqrt(p_e * (1 - p_e) / n)
    p = 2 * norm.sf(z)
    bh = corrigir_pvalores(p, metodo="bh", alpha=alpha)
    return [{"digito": int(d), "z": float(zi), "p_valor": float(pi), "p_ajustado": float(pa),
             "desviante": bool(rej), "direcao": "excesso" if po > pe else "falta"}
            for d, zi, pi, pa, rej, po, pe in zip(digit_range, z, p, bh["p_ajustado"], bh["rejeitado"], p_o, p_e)]


# ---------------------------------------------------------------------------
# Analise principal
# ---------------------------------------------------------------------------

def _analyze(digits: np.ndarray, digit_range: range, expected_probs: np.ndarray,
             classify_fn) -> dict:
    n = len(digits)
    if n == 0:
        raise EmptyDataError("Nenhum digito valido encontrado para analise.")

    counts = np.array([np.sum(digits == d) for d in digit_range])
    observed_probs = counts / n
    expected_counts = expected_probs * n

    chi2_stat, p_value = chisquare(f_obs=counts, f_exp=expected_counts)
    mad = mean_absolute_deviation(observed_probs, expected_probs)
    z = estatistica_z(counts, expected_probs, digit_range)

    return {
        "n": n,
        "observed_counts": counts,
        "observed_probs": observed_probs,
        "expected_probs": expected_probs,
        "chi2_stat": float(chi2_stat),
        "p_value": float(p_value),
        "mad": mad,
        "conformity": classify_fn(mad),
        "z_por_digito": z,
        "digitos_desviantes": [d for d in z if d["desviante"]],
    }


def analyze_first_digit(data: Iterable[float], exigir_aplicavel: bool = False) -> dict:
    """Executa o teste de Benford para o 1o digito sobre um conjunto de dados.

    Com `exigir_aplicavel=True`, confere antes se a Lei de Benford se aplica
    aos dados (a mesma regra da analise por coluna: pelo menos 100 valores
    nao nulos cobrindo pelo menos 2 ordens de grandeza) e levanta
    BenfordInapplicableError se nao se aplicar. O padrao (False) mantem o
    comportamento anterior: o teste e feito em quaisquer dados.

    Retorna um dicionario com contagens observadas, probabilidades observadas
    e esperadas, estatistica qui-quadrado, p-valor, MAD, classificacao de
    conformidade e estatistica Z de cada digito, com os digitos que se
    afastam do esperado em 'digitos_desviantes' (Nigrini, 2012; ver
    estatistica_z), e a 'aplicabilidade' (benford_aplicavel: 'aplicavel',
    'motivo' e 'ordens_grandeza'), sempre informada, mesmo sem exigi-la.
    """
    # importado aqui: ModuleAnaliseColunas importa este modulo
    from fakenumdetect.estatisticas.ModuleAnaliseColunas import benford_aplicavel
    dados = np.array([np.nan if x is None else x for x in data], dtype=float)
    ap = benford_aplicavel(dados)
    if exigir_aplicavel and not ap["aplicavel"]:
        raise BenfordInapplicableError(
            f"A Lei de Benford nao se aplica a estes dados: {ap['motivo']}. Alternativas: "
            "terminacao de digitos (valores com |x| >= 1000) ou, por registro, Isolation Forest e autoencoder.")
    digits = extract_first_digit(dados)
    return {**_analyze(digits, range(1, 10), benford_first_digit_probs(), classify_mad_first_digit),
            "aplicabilidade": ap}


def analyze_second_digit(data: Iterable[float]) -> dict:
    """Executa o teste de Benford para o 2o digito sobre um conjunto de dados."""
    digits = extract_second_digit(data)
    return _analyze(digits, range(0, 10), benford_second_digit_probs(), classify_mad_second_digit)


# ---------------------------------------------------------------------------
# Score de suspeicao por registro (para o score de suspeicao unificado)
# ---------------------------------------------------------------------------

def benford_record_suspicion_score(X) -> np.ndarray:
    """Score de suspeicao POR REGISTRO, baseado na raridade do primeiro
    digito de cada valor segundo a Lei de Benford.

    Para cada linha de X (registro), calcula a media de
    -log2(prob_esperada(primeiro_digito)) entre todas as colunas validas
    daquela linha, primeiros digitos raros (ex.: 9, prob ~4.6%) pesam
    mais que digitos comuns (ex.: 1, prob ~30.1%). Colunas com valor zero
    ou invalido sao ignoradas na media daquela linha.

    IMPORTANTE - simplificacao deliberada: isto NAO e o uso classico do
    teste de Benford na literatura (que e ao nivel de tabela/coluna
    inteira, comparando a distribuicao agregada). E uma adaptacao para
    tornar o Benford comparavel, por registro, com os scores do
    Isolation Forest e do Autoencoder no score de suspeicao unificado
    (ver Fase 2 do projeto). Documentar essa simplificacao no TCC.

    Aceita X como vetor 1D (uma unica coluna) ou matriz 2D (varias
    colunas/features por registro).
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)

    probs = benford_first_digit_probs()  # indice 0 -> digito 1, ..., indice 8 -> digito 9
    abs_X = np.abs(X)
    valid_mask = abs_X > 0

    with np.errstate(divide="ignore", invalid="ignore"):
        exponent = np.floor(np.log10(np.where(valid_mask, abs_X, 1.0)))
        normalized = abs_X / (10.0 ** exponent)

    first_digit = np.clip(np.floor(normalized).astype(int), 1, 9)
    surprisal = -np.log2(probs[first_digit - 1])
    surprisal = np.where(valid_mask, surprisal, np.nan)

    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        row_scores = np.nanmean(surprisal, axis=1)
    return np.nan_to_num(row_scores, nan=0.0)
