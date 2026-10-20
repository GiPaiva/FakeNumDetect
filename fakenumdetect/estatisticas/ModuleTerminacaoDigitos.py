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

import math
from typing import Iterable, Optional

import numpy as np
from scipy.stats import chisquare

from fakenumdetect.ModuleExcecoes import EmptyDataError, InsufficientDataError, InvalidDataTypeError

ROUND_DIGITS = {0, 5}
EXPECTED_ROUND_RATIO = len(ROUND_DIGITS) / 10  # 0.2, sob uniformidade


def extract_last_digit(data: Iterable[float], casas_decimais: Optional[int] = None) -> np.ndarray:
    """Extrai o ultimo digito de cada numero.

    Padrao (`casas_decimais=None`): o digito das UNIDADES, apos arredondar
    para o inteiro mais proximo. Ele so e o ultimo digito significativo
    quando |x| >= 1 e os valores nao tem casas decimais relevantes; por
    isso a analise por coluna so aplica o teste a valores com |x| >= 1000
    (terminacao_aplicavel). Para valores menores, 3,7 e 4,2 viram 4.

    Com `casas_decimais=d`, usa o digito da d-esima casa decimal (a
    precisao declarada pelo usuario, a mesma para todos os valores): com
    d=2, 3,47 -> 7 e 3,5 -> 0. NAO infira d dos proprios dados quando a
    precisao varia entre registros: no JarFraud, a mesma coluna tem
    valores com 0 a 3 casas, e tomar a 3a casa de todos cria zeros finais
    que ninguem escreveu (cerca de 45% de finais 0 em colunas genuinas,
    contra 10% esperados).

    None, valores nao numericos, NaN e infinitos sao descartados.
    """
    if casas_decimais is not None and (not isinstance(casas_decimais, int) or casas_decimais < 0):
        raise ValueError("casas_decimais deve ser None ou um inteiro >= 0.")
    escala = 1 if casas_decimais is None else 10 ** casas_decimais
    digits = []
    for x in data:
        if x is None:
            continue
        try:
            x = float(x)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(x):
            continue
        digits.append(int(round(abs(x) * escala)) % 10)
    return np.array(digits, dtype=int)


def uniform_digit_probs() -> np.ndarray:
    """Distribuicao esperada sob uniformidade: 10% para cada digito 0-9."""
    return np.full(10, 0.1)


def analyze_terminal_digits(data: Iterable[float], casas_decimais: Optional[int] = None) -> dict:
    """Executa o teste de Terminacao de Digitos sobre um conjunto de dados.

    `casas_decimais`: qual digito e o ultimo (ver extract_last_digit).

    Retorna contagens observadas, probabilidades observadas e esperadas
    (uniforme), estatistica qui-quadrado, p-valor, MAD, a proporcao de
    "numeros redondos" (terminados em 0 ou 5) comparada ao esperado sob
    uniformidade (20%) e quantos valores foram descartados (None, nao
    numericos, NaN ou infinitos).
    """
    dados = list(data)
    digits = extract_last_digit(dados, casas_decimais=casas_decimais)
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
        "n_descartados": len(dados) - n,
        "casas_decimais": casas_decimais,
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


# ---------------------------------------------------------------------------
# Score de suspeicao por registro (avaliacao das tecnicas por registro)
# ---------------------------------------------------------------------------

def terminacao_record_suspicion_score(X, X_referencia, min_abs: float = 1000,
                                      min_valores: int = 100) -> np.ndarray:
    """Score de suspeicao POR REGISTRO, baseado na raridade do ultimo
    digito de cada valor em relacao a REFERENCIA (dados presumidamente
    genuinos), coluna por coluna.

    Para cada coluna em que a terminacao se aplica na referencia (pelo
    menos `min_valores` valores com |x| >= `min_abs`, a mesma regra da
    analise por coluna), estima a frequencia de cada ultimo digito na
    referencia, com suavizacao de Laplace (+1 em cada digito, para que um
    digito nunca visto nao tenha probabilidade zero). O score de cada
    registro e a media de -log2(frequencia(ultimo digito)) entre as suas
    colunas aplicaveis com |x| >= `min_abs`; registros sem nenhum valor
    elegivel recebem 0.

    A comparacao e com a referencia, e nao com a uniforme teorica: sob a
    uniforme, todo digito tem a mesma raridade e o score seria constante.
    Com a referencia, o score sobe tanto para o excesso de numeros
    redondos quanto para a FALTA deles, quando os dados genuinos os tem.

    IMPORTANTE - simplificacao deliberada, como no Benford por registro:
    o teste de terminacao classico e ao nivel de coluna; esta adaptacao
    existe para medir a tecnica no mesmo protocolo por registro do
    Isolation Forest e do autoencoder.
    """
    X = np.asarray(X, dtype=float)
    R = np.asarray(X_referencia, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if R.ndim == 1:
        R = R.reshape(-1, 1)
    if X.shape[1] != R.shape[1]:
        raise InvalidDataTypeError(
            f"X tem {X.shape[1]} colunas e a referencia tem {R.shape[1]}.")

    def _elegiveis(M):
        with np.errstate(invalid="ignore"):
            return np.isfinite(M) & (np.abs(M) >= min_abs)

    def _digitos(M, mask):
        return np.where(mask, np.round(np.abs(np.where(mask, M, 0.0))), 0).astype(np.int64) % 10

    mask_r = _elegiveis(R)
    colunas = np.flatnonzero(mask_r.sum(axis=0) >= min_valores)
    if len(colunas) == 0:
        raise InsufficientDataError(
            f"Nenhuma coluna da referencia tem {min_valores} valores com |x| >= {min_abs:g}; "
            "a terminacao nao se aplica.")

    dig_r = _digitos(R[:, colunas], mask_r[:, colunas])
    contagens = np.stack([np.bincount(dig_r[mask_r[:, c], i], minlength=10)
                          for i, c in enumerate(colunas)])  # (colunas, 10)
    surpresa = -np.log2((contagens + 1) / (contagens.sum(axis=1, keepdims=True) + 10))

    mask_x = _elegiveis(X[:, colunas])
    dig_x = _digitos(X[:, colunas], mask_x)
    s = surpresa[np.arange(len(colunas)), dig_x]  # (registros, colunas)
    n = mask_x.sum(axis=1)
    soma = np.where(mask_x, s, 0.0).sum(axis=1)
    return np.where(n > 0, soma / np.maximum(n, 1), 0.0)
