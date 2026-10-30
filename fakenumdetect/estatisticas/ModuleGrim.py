"""
ModuleGrim.py

GRIM (Granularity-Related Inconsistency of Means) - verifica se uma media
reportada e matematicamente possivel dado o tamanho da amostra (N) e o
numero de casas decimais informado.

Principio: se os dados subjacentes sao inteiros (ex.: respostas de escala
Likert), a media so pode assumir valores da forma soma_inteira / N. Se a
media reportada, ao ser reconstruida a partir do inteiro mais proximo, nao
bate com o valor informado, ha inconsistencia -> possivel erro de
digitacao, calculo ou fabricacao de dados.

Referencia:
    BROWN, N. J. L.; HEATHERS, J. A. J. The GRIM Test: A Simple Technique
    Detects Numerous Anomalies in the Reporting of Results in Psychology.
    Social Psychological and Personality Science, v. 8, n. 4, p. 363-369, 2017.

Escopo desta implementacao: GRIM basico (sem verificacao de limites de
escala, essa extensao — GRIMMER/bounds check — fica para uma etapa futura,
caso seja necessaria).
"""

from decimal import Decimal, ROUND_HALF_UP, ROUND_HALF_EVEN
from typing import Iterable, List, Tuple

from fakenumdetect.ModuleExcecoes import InvalidDataTypeError


def parse_decimal_places(mean_str: str) -> int:
    """Conta as casas decimais informadas na string da media reportada."""
    mean_str = mean_str.strip()
    if "." not in mean_str:
        return 0
    return len(mean_str.split(".")[1])


def _round(value: float, decimals: int, rounding_method: str) -> float:
    quant = Decimal("1") if decimals == 0 else Decimal("1." + "0" * decimals)
    return float(Decimal(str(value)).quantize(quant, rounding=rounding_method))


def round_half_up(value: float, decimals: int) -> float:
    return _round(value, decimals, ROUND_HALF_UP)


def round_half_even(value: float, decimals: int) -> float:
    return _round(value, decimals, ROUND_HALF_EVEN)


def grim_test(mean_str: str, n: int) -> dict:
    """Executa o teste GRIM para uma media reportada.

    Parametros:
        mean_str: media reportada, como STRING (ex.: "3.86"), para preservar
                   as casas decimais exatas informadas na publicacao original.
        n: tamanho da amostra (numero de observacoes).

    Retorna um dicionario com a media reportada, a soma inteira mais provavel,
    a media reconstruida, se o resultado e consistente ou nao e se o teste
    e informativo ('testavel'). Com n >= 10^casas_decimais, toda media com
    essas casas pode ser obtida de alguma soma inteira (os passos de 1/n sao
    menores que a ultima casa), e o GRIM sempre da consistente: o teste nao
    diz nada (Brown e Heathers, 2017).

    Dois metodos de arredondamento sao testados (metade-para-cima e
    metade-para-par), pois diferentes softwares/planilhas arredondam de
    formas diferentes; a media e considerada consistente se bater com
    qualquer um dos dois.
    """
    if n <= 0:
        raise InvalidDataTypeError("O tamanho da amostra (n) deve ser um inteiro positivo.")

    reported_mean = float(mean_str)
    decimals = parse_decimal_places(mean_str)

    predicted_sum = round(reported_mean * n)
    predicted_mean = predicted_sum / n

    rounded_up = round_half_up(predicted_mean, decimals)
    rounded_even = round_half_even(predicted_mean, decimals)

    consistent = reported_mean in (rounded_up, rounded_even)

    return {
        "reported_mean": reported_mean,
        "n": n,
        "decimals": decimals,
        "predicted_sum": predicted_sum,
        "predicted_mean": predicted_mean,
        "rounded_half_up": rounded_up,
        "rounded_half_even": rounded_even,
        "consistent": consistent,
        "testavel": n < 10 ** decimals,
    }


def grim_test_batch(reports: Iterable[Tuple[str, int]]) -> List[dict]:
    """Aplica o teste GRIM a uma lista de pares (media_reportada, n)."""
    return [grim_test(mean_str, n) for mean_str, n in reports]


def grim_summary(results: List[dict]) -> dict:
    """Resumo agregado de uma lista de resultados do GRIM."""
    total = len(results)
    inconsistent = sum(1 for r in results if not r["consistent"])
    return {
        "total": total,
        "nao_testaveis": sum(1 for r in results if not r.get("testavel", True)),
        "consistent": total - inconsistent,
        "inconsistent": inconsistent,
        "inconsistent_ratio": (inconsistent / total) if total else 0.0,
    }