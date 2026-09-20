"""
ModuleScoreUnificado.py

Score de suspeicao unificado: combina as evidencias de multiplos
detectores (estatisticos e de ML) num unico score por registro.

DECISAO DE DESIGN (ver conversa/arquitetura da Fase 2): a proposta
original era ponderar a media pelo desempenho (F1/PR-AUC) de cada metodo
na VALIDACAO. Isso se mostrou inviavel na pratica: a validacao do
projeto, por desenho (ver split_normal_anomaly e
split_train_for_pseudo_validation), so contem inliers, nao ha como
calcular F1/PR-AUC sem nenhuma anomalia rotulada para comparar.

Por isso, a versao PADRAO aqui e a MEDIA SIMPLES dos scores normalizados
(zero risco de leakage, totalmente honesta). Uma versao PONDERADA
tambem esta disponivel, mas exige que os pesos venham de uma fonte que
NAO seja o proprio teste sendo avaliado (ex.: conhecimento previo,
literatura, ou seguran a de outro conjunto de dados), isso e
responsabilidade de quem chama, nao e resolvido automaticamente aqui.

Metodos nao aplicaveis a um dataset (ex.: GRIM/SPRITE fora do JarFraud)
devem ser OMITIDOS da lista de scores, nao passados como zero, caso
contrario, o dataset seria penalizado artificialmente por metodos que
simplesmente nao fazem sentido ali.
"""

from typing import List, Optional

import numpy as np


def normalize_score(score: np.ndarray) -> np.ndarray:
    """Normaliza um score para o intervalo [0, 1] via min-max.

    ATENCAO: normalizacao e feita sobre o proprio array passado, mesma
    ressalva ja documentada em ModuleIsolationForest/ModuleAutoencoder:
    nao usar o resultado desta funcao para calibrar threshold em cima de
    um conjunto e aplicar em outro. Aqui o uso e diferente (combinar
    scores DENTRO do mesmo conjunto de avaliacao), o que e seguro.
    """
    score = np.asarray(score, dtype=float)
    min_v, max_v = score.min(), score.max()
    if max_v - min_v == 0:
        return np.zeros_like(score)
    return (score - min_v) / (max_v - min_v)


def unified_score_average(scores: List[np.ndarray]) -> np.ndarray:
    """Score de suspeicao unificado por MEDIA SIMPLES dos scores
    normalizados (0 a 1) de cada metodo.

    `scores`: lista de arrays, um por metodo, todos do mesmo tamanho
    (um valor por registro). Metodos nao aplicaveis ao dataset NAO devem
    entrar nesta lista.
    """
    if not scores:
        raise ValueError("Nenhum score fornecido para combinar.")

    normalized = [normalize_score(s) for s in scores]
    stacked = np.stack(normalized, axis=0)
    return stacked.mean(axis=0)


def unified_score_weighted(scores: List[np.ndarray], weights: List[float]) -> np.ndarray:
    """Score de suspeicao unificado por MEDIA PONDERADA dos scores
    normalizados (0 a 1) de cada metodo.

    `weights` deve ter o mesmo tamanho de `scores` e vir de uma fonte que
    NAO usa as labels do conjunto sendo avaliado agora (ver aviso de
    leakage no topo do modulo), esta funcao nao valida isso, e
    responsabilidade de quem chama.
    """
    if not scores:
        raise ValueError("Nenhum score fornecido para combinar.")
    if len(scores) != len(weights):
        raise ValueError(
            f"scores e weights devem ter o mesmo tamanho ({len(scores)} vs {len(weights)})."
        )
    if sum(weights) == 0:
        raise ValueError("A soma dos pesos nao pode ser zero.")

    normalized = [normalize_score(s) for s in scores]
    stacked = np.stack(normalized, axis=0)
    weights_arr = np.asarray(weights, dtype=float).reshape(-1, 1)
    weights_arr = weights_arr / weights_arr.sum()  # normaliza pesos para somar 1
    return (stacked * weights_arr).sum(axis=0)
