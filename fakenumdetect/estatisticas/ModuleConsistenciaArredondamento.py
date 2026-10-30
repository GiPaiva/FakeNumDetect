"""
ModuleConsistenciaArredondamento.py

Consistencia do perfil de arredondamento entre colunas comparaveis.

Ideia: colunas produzidas pelo MESMO processo (por exemplo, a leitura
inicial e a final de um hodometro, declaradas pelas mesmas pessoas)
devem ter a mesma distribuicao do ultimo digito. Se uma coluna tem
excesso de finais 0 e 5 (arredondamento humano) e a outra tem finais
uniformes, pelo menos uma delas veio de outro processo. O teste compara
cada PAR de colunas com um qui-quadrado de homogeneidade sobre a
distribuicao do ultimo digito (0 a 9).

Precedente na literatura: Al-Marzouki et al. (2005) compararam a
distribuicao do ultimo digito entre os grupos de um ensaio clinico para
detectar fabricacao; Pogue e Sackett (2014) descrevem a comparacao entre
centros de um ensaio multicentrico. Que pessoas arredondam ao declarar
numeros (heaping) e documentado em pesquisas por questionario
(Holbrook et al., 2014).

LIMITACOES (declaradas, nao corrigiveis por parametro):
  - o teste indica que duas colunas NAO combinam, mas nao diz qual e a
    fabricada; a coluna com arredondamento humano pode ser a genuina;
  - quem chama informa quais colunas sao comparaveis; comparar variaveis
    de naturezas diferentes gera alarme falso, porque elas arredondam de
    formas diferentes por natureza;
  - se todas as colunas foram fabricadas do mesmo jeito, elas combinam
    entre si e o teste nao ve nada.

Parametros: os mesmos da analise por coluna (ModuleAnaliseColunas):
aplicabilidade da terminacao (>= 100 valores com |x| >= 1000), correcao
de Benjamini-Hochberg e criterio combinado p-valor e MAD, com o limite
de MAD da terminacao (0,012). Nenhum parametro novo.

Referencias:
    AL-MARZOUKI, S. et al. Are these data real? Statistical methods for
    the detection of data fabrication in clinical trials. BMJ, v. 331,
    n. 7511, p. 267-270, 2005.
    POGUE, J.; SACKETT, D. L. Faux pas or fraud? Identifying centers that
    have fabricated their data in your multi-center trial. Clinical
    Trials, v. 11, n. 1, p. 128-130, 2014.
    HOLBROOK, A. L. et al. Response heaping in interviewer-administered
    surveys: is it really a form of satisficing? Public Opinion
    Quarterly, v. 78, n. 3, p. 591-633, 2014.
"""

from itertools import combinations
from typing import Mapping

import numpy as np
from scipy.stats import chi2_contingency

from fakenumdetect.avaliacao.ModuleCorrecaoMultipla import corrigir_pvalores
from fakenumdetect.estatisticas.ModuleAnaliseColunas import CRITERIOS, LIMIAR_MAD, terminacao_aplicavel
from fakenumdetect.estatisticas.ModuleTerminacaoDigitos import ROUND_DIGITS, extract_last_digit
from fakenumdetect.ModuleExcecoes import InsufficientDataError


def _perfil(valores) -> dict:
    digitos = extract_last_digit(valores)
    contagens = np.array([np.sum(digitos == d) for d in range(10)])
    probs = contagens / len(digitos)
    return {"n": int(len(digitos)), "contagens": contagens, "probs": probs,
            "proporcao_redondos": float(sum(probs[d] for d in ROUND_DIGITS))}


def comparar_arredondamento(colunas: Mapping[str, np.ndarray], alpha: float = 0.05,
                            correcao: str = "bh", min_valores: int = 100,
                            min_abs: float = 1000, criterio: str = "p_e_mad") -> dict:
    """Compara o perfil de arredondamento (ultimo digito) entre cada par de
    colunas comparaveis.

    `colunas`: {nome: valores}, com pelo menos 2 colunas; podem ter
    tamanhos diferentes. So entram os valores com |x| >= `min_abs`, e so
    as colunas com pelo menos `min_valores` desses valores (mesma regra
    da terminacao em ModuleAnaliseColunas).

    Retorna dict com:
      - 'colunas': por coluna, 'nome', 'aplicavel', 'motivo', 'n',
        'probs' (ultimo digito 0 a 9) e 'proporcao_redondos' (finais 0/5);
      - 'pares': por par aplicavel, 'a', 'b', 'p_valor', 'p_ajustado',
        'mad' (media das diferencas absolutas entre as duas
        distribuicoes), 'rejeitado', 'mad_relevante', 'sinalizado' e
        'mais_redonda' (a coluna do par com mais finais 0/5);
      - 'pares_sinalizados', 'n_testes', 'correcao', 'alpha', 'criterio'.
    """
    if criterio not in CRITERIOS:
        raise ValueError(f"criterio deve ser um de {CRITERIOS}, recebido '{criterio}'.")
    if len(colunas) < 2:
        raise InsufficientDataError("Informe pelo menos 2 colunas comparaveis.")

    info, perfis = [], {}
    for nome, valores in colunas.items():
        ap = terminacao_aplicavel(valores, min_valores=min_valores, min_abs=min_abs)
        item = {"nome": nome, "aplicavel": ap["aplicavel"], "motivo": ap["motivo"]}
        if ap["aplicavel"]:
            perfis[nome] = _perfil(ap["valores"])
            item.update({"n": perfis[nome]["n"], "probs": [float(x) for x in perfis[nome]["probs"]],
                         "proporcao_redondos": perfis[nome]["proporcao_redondos"]})
        info.append(item)

    pares = []
    for a, b in combinations(perfis, 2):
        tabela = np.vstack([perfis[a]["contagens"], perfis[b]["contagens"]])
        tabela = tabela[:, tabela.sum(axis=0) > 0]  # digito ausente nas duas colunas nao entra
        p_valor = float(chi2_contingency(tabela)[1]) if tabela.shape[1] > 1 else 1.0
        mad = float(np.mean(np.abs(perfis[a]["probs"] - perfis[b]["probs"])))
        mais_redonda = a if perfis[a]["proporcao_redondos"] >= perfis[b]["proporcao_redondos"] else b
        pares.append({"a": a, "b": b, "p_valor": p_valor, "mad": mad, "mais_redonda": mais_redonda})

    corr = corrigir_pvalores([p["p_valor"] for p in pares], metodo=correcao, alpha=alpha)
    for par, p_aj, rej in zip(pares, corr["p_ajustado"], corr["rejeitado"]):
        relevante = par["mad"] >= LIMIAR_MAD["terminacao"]
        par.update({"p_ajustado": float(p_aj), "rejeitado": bool(rej), "mad_relevante": bool(relevante),
                    "sinalizado": bool(rej and (relevante or criterio == "p"))})

    return {"colunas": info, "pares": pares,
            "pares_sinalizados": [(p["a"], p["b"]) for p in pares if p["sinalizado"]],
            "n_testes": corr["n_testes"], "correcao": correcao, "alpha": alpha, "criterio": criterio}
