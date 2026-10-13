"""
ModuleAnaliseColunas.py

Analise por COLUNA (segundo nivel de analise da FakeNumDetect, opcao B
da decisao #13): enquanto o score unificado (pontuacao/) aponta QUAIS
REGISTROS sao suspeitos, esta analise aponta QUAIS COLUNAS parecem ter
valores fabricados, aplicando os testes classicos de forense numerica
que foram concebidos para conjuntos de numeros, e nao para registros
isolados:
  - Benford do 1o digito (p-valor do qui-quadrado, MAD, conformidade
    de Nigrini);
  - Terminacao de Digitos (p-valor do qui-quadrado, MAD, excesso de
    numeros redondos);
  - Shannon (entropia normalizada dos digitos, so DESCRITIVA, nao tem
    p-valor e nao entra na decisao).
Os p-valores de TODAS as colunas e testes sao corrigidos juntos para
multiplas comparacoes (ModuleCorrecaoMultipla), que e onde esse
problema aparece de verdade (muitas colunas x varios testes).

REGRAS DE APLICABILIDADE (achado com dado real, ver TCC2): aplicar os
testes as cegas rejeita praticamente todas as colunas de dados que nao
sao do tipo que os testes pressupoem (escala 1-10 do breastw, faixas
estreitas do AcademicAnomaly, valores < 1 do FakeData), o que seria
alarme falso em massa. Por isso cada teste so e aplicado se:
  - Benford: >= `min_valores` valores nao nulos, cobrindo pelo menos
    `min_ordens_benford` ordens de grandeza entre os percentis 1 e 99
    de |x| (percentis, e nao min/max, para nao depender de um unico
    valor extremo). A lei de Benford pressupoe dados que atravessam
    varias ordens de grandeza.
  - Terminacao: so entram valores com |x| >= `min_abs_terminacao`
    (padrao 1000), e precisa haver >= `min_valores` deles. Para numeros
    pequenos, o ultimo digito e determinado pela escala, e nao pelo
    processo que gerou o numero (no JarFraud, com todos os valores,
    colunas genuinas eram rejeitadas com p ~ 0).
Os limites sao decisoes de projeto declaradas, informadas pelo perfil
dos datasets reais do projeto, e ficam como parametros.

LIMITACAO CONHECIDA (excesso de poder com n grande): com dezenas de
milhares de valores, o qui-quadrado rejeita desvios minusculos, sem
relevancia pratica. Por isso a decisao padrao (criterio "p_e_mad")
exige p-valor corrigido significativo E MAD acima do limite de
"nonconformity" (ver LIMIAR_MAD); a correcao de multiplas comparacoes
controla o NUMERO de testes, mas nao o TAMANHO da amostra.

GRIM e SPRITE NAO entram aqui: exigem medias/desvios REPORTADOS por
alguem (ex.: tabela de um artigo), nao dados brutos, e nao produzem
p-valor. Continuam disponiveis em ModuleGrim/ModuleSprite.
"""

from typing import Optional, Sequence

import numpy as np

from fakenumdetect.estatisticas.ModuleBenford import analyze_first_digit
from fakenumdetect.estatisticas.ModuleTerminacaoDigitos import analyze_terminal_digits
from fakenumdetect.estatisticas.ModuleShannon import analyze_shannon
from fakenumdetect.avaliacao.ModuleCorrecaoMultipla import corrigir_pvalores
from fakenumdetect.ModuleExcecoes import InvalidDataTypeError

TESTES_COM_PVALOR = ("benford", "terminacao")

# Criterio de TAMANHO DE EFEITO (MAD) usado junto com o p-valor corrigido
# (criterio "p_e_mad"). Achado com dado real: no JarFraud completo (~126
# mil valores por coluna), 71% das colunas genuinas eram sinalizadas so
# pelo p-valor, mesmo com BH, por excesso de poder do qui-quadrado; a
# maioria tinha MAD de "close conformity". Limites (Nigrini, 2012):
#   - Benford 1o digito: MAD >= 0.015 e "nonconformity";
#   - Terminacao: nao ha faixas publicadas para o ultimo digito; adota-se
#     o limite de "nonconformity" do 2o digito de Benford (0.012), cuja
#     distribuicao esperada, sobre os mesmos 10 digitos 0-9, e quase
#     uniforme (12% a 8,5%), a escala publicada mais proxima. Decisao de
#     projeto declarada, tirada da literatura e nao ajustada aos dados.
LIMIAR_MAD = {"benford": 0.015, "terminacao": 0.012}
CRITERIOS = ("p_e_mad", "p")


def _valores_validos(coluna) -> np.ndarray:
    col = np.asarray(coluna, dtype=float)
    return col[np.isfinite(col)]


def benford_aplicavel(coluna, min_valores: int = 100, min_ordens: float = 2.0) -> dict:
    """Verifica se Benford faz sentido para a coluna. Retorna dict com
    'aplicavel' (bool), 'motivo' (str) e 'ordens_grandeza' (float)."""
    abs_nz = np.abs(_valores_validos(coluna))
    abs_nz = abs_nz[abs_nz > 0]
    if len(abs_nz) < min_valores:
        return {"aplicavel": False, "ordens_grandeza": None,
                "motivo": f"menos de {min_valores} valores não nulos ({len(abs_nz)})"}
    p1, p99 = np.percentile(abs_nz, [1, 99])
    ordens = float(np.log10(p99 / p1))
    if ordens < min_ordens:
        return {"aplicavel": False, "ordens_grandeza": ordens,
                "motivo": f"cobre só {ordens:.1f} ordens de grandeza (mínimo {min_ordens})"}
    return {"aplicavel": True, "ordens_grandeza": ordens, "motivo": ""}


def terminacao_aplicavel(coluna, min_valores: int = 100, min_abs: float = 1000) -> dict:
    """Verifica se a Terminacao faz sentido. Retorna dict com
    'aplicavel', 'motivo' e 'valores' (so os |x| >= min_abs, que sao os
    que entram no teste)."""
    col = _valores_validos(coluna)
    grandes = col[np.abs(col) >= min_abs]
    if len(grandes) < min_valores:
        return {"aplicavel": False, "valores": grandes,
                "motivo": f"menos de {min_valores} valores com |x| >= {min_abs:g} ({len(grandes)})"}
    return {"aplicavel": True, "valores": grandes, "motivo": ""}


def analisar_colunas(X, nomes: Optional[Sequence[str]] = None, alpha: float = 0.05,
                     correcao: str = "bh", min_valores: int = 100,
                     min_ordens_benford: float = 2.0, min_abs_terminacao: float = 1000,
                     criterio: str = "p_e_mad") -> dict:
    """Aplica Benford, Terminacao e Shannon a cada coluna de X e corrige
    os p-valores para multiplas comparacoes.

    `X`: matriz (registros x colunas). `nomes`: nomes das colunas
    (padrao: col0, col1, ...). `correcao`: "bh", "bonferroni" ou
    "nenhuma".
    `criterio`: "p_e_mad" (padrao) sinaliza um teste so se o p-valor
    corrigido for <= alpha E o MAD for >= LIMIAR_MAD do teste (desvio
    estatisticamente significativo E de tamanho relevante); "p" usa so
    o p-valor corrigido (criterio antigo, mantido para comparacao).

    Cada teste aplicavel ganha 'rejeitado' (p corrigido <= alpha),
    'mad_relevante' (MAD >= limiar) e 'sinalizado' (decisao pelo
    `criterio`).

    Retorna dict com:
      - 'colunas': lista, uma entrada por coluna, com 'nome', 'benford',
        'terminacao', 'shannon' e 'suspeita' (True se algum teste
        aplicavel foi sinalizado); quando o Benford se aplica, ele traz
        tambem 'digitos_desviantes' (estatistica Z por digito, informativa:
        nao entra na decisao de suspeita);
      - 'n_testes': quantos p-valores entraram na correcao;
      - 'correcao', 'alpha', 'criterio';
      - 'colunas_suspeitas': nomes das colunas suspeitas.
    """
    if criterio not in CRITERIOS:
        raise ValueError(f"criterio deve ser um de {CRITERIOS}, recebido '{criterio}'.")
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise InvalidDataTypeError("X deve ser uma matriz 2D (registros x colunas).")
    if nomes is None:
        nomes = [f"col{j}" for j in range(X.shape[1])]
    if len(nomes) != X.shape[1]:
        raise ValueError("nomes deve ter um nome por coluna de X.")

    colunas = []
    pvalores, destinos = [], []  # destinos[i] = (indice da coluna, teste)
    for j, nome in enumerate(nomes):
        col = X[:, j]
        res = {"nome": nome}

        ap_b = benford_aplicavel(col, min_valores=min_valores, min_ordens=min_ordens_benford)
        res["benford"] = {"aplicavel": ap_b["aplicavel"], "motivo": ap_b["motivo"],
                          "ordens_grandeza": ap_b["ordens_grandeza"]}
        if ap_b["aplicavel"]:
            b = analyze_first_digit(_valores_validos(col))
            res["benford"].update({"n": b["n"], "p_valor": b["p_value"], "mad": b["mad"],
                                   "conformidade": b["conformity"],
                                   "probs_observadas": [float(x) for x in b["observed_probs"]],
                                   "digitos_desviantes": [{k: d[k] for k in ("digito", "z", "p_ajustado", "direcao")}
                                                          for d in b["digitos_desviantes"]]})
            pvalores.append(b["p_value"]); destinos.append((j, "benford"))

        ap_t = terminacao_aplicavel(col, min_valores=min_valores, min_abs=min_abs_terminacao)
        res["terminacao"] = {"aplicavel": ap_t["aplicavel"], "motivo": ap_t["motivo"]}
        if ap_t["aplicavel"]:
            t = analyze_terminal_digits(ap_t["valores"])
            res["terminacao"].update({"n": t["n"], "p_valor": t["p_value"], "mad": t["mad"],
                                      "excesso_redondos": t["round_number_excess"]})
            pvalores.append(t["p_value"]); destinos.append((j, "terminacao"))

        validos = _valores_validos(col)
        res["shannon"] = ({"entropia_normalizada": analyze_shannon(validos)["normalized_entropy"]}
                          if len(validos) >= min_valores else {"entropia_normalizada": None})
        colunas.append(res)

    corr = corrigir_pvalores(pvalores, metodo=correcao, alpha=alpha)
    for (j, teste), p_aj, rej in zip(destinos, corr["p_ajustado"], corr["rejeitado"]):
        colunas[j][teste]["p_ajustado"] = float(p_aj)
        colunas[j][teste]["rejeitado"] = bool(rej)
        relevante = colunas[j][teste]["mad"] >= LIMIAR_MAD[teste]
        colunas[j][teste]["mad_relevante"] = bool(relevante)
        colunas[j][teste]["sinalizado"] = bool(rej and (relevante or criterio == "p"))

    for c in colunas:
        c["suspeita"] = any(c[t].get("sinalizado", False) for t in TESTES_COM_PVALOR)

    return {
        "colunas": colunas,
        "n_testes": corr["n_testes"],
        "correcao": correcao,
        "alpha": alpha,
        "criterio": criterio,
        "colunas_suspeitas": [c["nome"] for c in colunas if c["suspeita"]],
    }
