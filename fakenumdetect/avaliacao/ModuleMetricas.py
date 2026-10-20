"""
ModuleMetricas.py

Modulo unico de avaliacao, usado tanto pelos metodos estatisticos
(via score-proxy por registro) quanto pelos modelos de ML. Mantem as
mesmas metricas em ambos os casos, para permitir comparacao direta,
conforme definido na arquitetura da Fase 2.

IMPORTANTE - risco de leakage:
Quando `threshold=None`, a funcao busca automaticamente o threshold que
maximiza o F1 nos dados fornecidos (`find_best_f1_threshold`). Isso e
apropriado APENAS para o conjunto de VALIDACAO (para escolher o
threshold do modelo). Rodar essa busca automatica sobre o conjunto de
TESTE seria data snooping (o resultado ficaria artificialmente bom,
pois o threshold teria sido escolhido "vendo" as labels de teste). Para
avaliar em teste, sempre passe explicitamente o threshold decidido na
validacao (`evaluate(y_test, score_test, threshold=threshold_da_validacao)`).
"""

import json
import os
from datetime import datetime, timezone
from typing import Optional

import numpy as np
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    matthews_corrcoef,
    precision_recall_curve,
)


def find_best_f1_threshold(y_true: np.ndarray, y_score: np.ndarray) -> tuple:
    """Busca o threshold que maximiza o F1 sobre os dados fornecidos.

    Uso apropriado: SOMENTE no conjunto de validacao. Ver aviso de
    leakage no docstring do modulo.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_score)
    f1s = 2 * precisions * recalls / (precisions + recalls + 1e-12)
    best_idx = int(np.argmax(f1s[:-1])) if len(thresholds) > 0 else 0
    if len(thresholds) == 0:
        return 0.5, 0.0
    return float(thresholds[best_idx]), float(f1s[best_idx])


def evaluate(y_true, y_score, threshold: Optional[float] = None) -> dict:
    """Calcula Precision, Recall, F1, PR-AUC, MCC, especificidade, FPR e a
    prevalencia (fracao de anomalias em y_true).

    A prevalencia e o PR-AUC esperado de um classificador aleatorio: so
    compare F1 e PR-AUC entre conjuntos com prevalencias diferentes
    olhando-a junto. FPR = 1 - especificidade (genuinos sinalizados).

    y_true: labels binarios (0=normal, 1=anomalia/fabricado).
    y_score: score de suspeicao continuo (quanto maior, mais suspeito).
    threshold: se None, busca o melhor threshold (F1) nos proprios dados
               — use apenas em validacao (ver aviso no topo do modulo).
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    if len(np.unique(y_true)) < 2:
        raise ValueError(
            "y_true precisa ter pelo menos uma amostra de cada classe (0 e 1) "
            "para calcular PR-AUC."
        )

    pr_auc = float(average_precision_score(y_true, y_score))

    threshold_source = "fornecido"
    threshold_used = threshold
    if threshold_used is None:
        threshold_used, _ = find_best_f1_threshold(y_true, y_score)
        threshold_source = "otimizado_para_f1 (uso restrito a validacao)"

    y_pred = (y_score >= threshold_used).astype(int)

    mcc = matthews_corrcoef(y_true, y_pred) if len(np.unique(y_pred)) > 1 else 0.0
    # especificidade: fracao dos genuinos (0) que nao foram sinalizados
    genuinos = y_true == 0
    specificity = float(np.mean(y_pred[genuinos] == 0))

    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": pr_auc,
        "mcc": float(mcc),
        "specificity": specificity,
        "fpr": 1.0 - specificity,
        "prevalence": float(np.mean(y_true == 1)),
        "threshold_used": float(threshold_used),
        "threshold_source": threshold_source,
        "n": len(y_true),
    }


def append_result_to_jsonl(filepath: str, record: dict) -> None:
    """Adiciona um registro de resultado como uma linha JSON a um arquivo
    .jsonl (cria o arquivo/pasta se nao existirem). Cada chamada ADICIONA
    uma linha nova, o arquivo funciona como um historico cumulativo de
    experimentos (uma linha por execucao), nao um resumo de "1 por
    dataset". Um timestamp UTC e adicionado automaticamente se ausente.
    """
    record = dict(record)
    record.setdefault("timestamp", datetime.now(timezone.utc).isoformat())

    directory = os.path.dirname(filepath)
    if directory:
        os.makedirs(directory, exist_ok=True)

    with open(filepath, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")