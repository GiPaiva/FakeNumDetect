"""
ModuleComparacaoEstatistica.py

Comparacao formal entre dois metodos de deteccao (ex.: Isolation Forest
vs Autoencoder), em duas camadas complementares, conforme decidido na
Fase 2 do TCC2:

1) BOOTSTRAP PAREADO POR REGISTRO (dentro de um unico dataset): estima
   a distribuicao da diferenca de uma metrica (PR-AUC ou F1) entre dois
   metodos, reamostrando os REGISTROS DE TESTE com reposicao (mesmos
   indices para os dois metodos e para y_true, o que preserva o
   pareamento). Produz media da diferenca, IC 95% (percentil) e um
   p-valor aproximado (proporcao de reamostragens em que o sinal da
   diferenca se inverte). n aqui e o numero de registros de teste do
   dataset, tipicamente grande, poder estatistico adequado.

2) WILCOXON PAREADO: compara os dois metodos usando UMA metrica-resumo
   por par (o par pode ser um dataset, um fold ou um fold de uma
   semente; ex.: PR-AUC de cada um nos 4 datasets do projeto). n aqui e
   o NUMERO DE PARES, nao o numero de registros, com poucos pares, o
   poder estatistico e muito baixo por desenho. Com n=4, o menor
   p-valor bicaudal exato possivel e 2^(1-4) = 0.125, ou seja, o teste
   NUNCA pode dar significativo a alfa=0.05, mesmo se um metodo vencer
   nos 4 pares. O bicaudal so pode chegar a 0.05 com n >= 6, e o
   unicaudal, com n >= 5. Isso e reportado explicitamente no
   resultado (campo `aviso_poder_estatistico`) para nao ser confundido
   com "nao ha diferenca entre os metodos", e apenas "nao ha dados
   suficientes para esse teste especifico detectar uma diferenca".

As duas camadas respondem perguntas diferentes: (1) e especifica de um
dataset e tem poder estatistico real; (2) e uma comparacao formal entre
metodos no espirito de Demsar (2006), mas com poucos datasets isso serve
mais para reportar tamanho de efeito e direcao do que significancia.
"""

from typing import Callable, List, Optional, Sequence

import numpy as np
from scipy.stats import rankdata, wilcoxon

from fakenumdetect.avaliacao.ModuleMetricas import evaluate


def _metric_value(y_true, score, metric: str, threshold: Optional[float]) -> float:
    """Calcula PR-AUC ou F1 usando o mesmo ModuleMetricas do resto do
    projeto (mesma logica, mesmo anti-leakage: threshold fixo para F1)."""
    if metric == "pr_auc":
        return evaluate(y_true, score, threshold=0)["pr_auc"]
    if metric == "f1":
        if threshold is None:
            raise ValueError(
                "metric='f1' exige threshold fixo (decidido na validacao) "
                "para cada metodo, ver aviso de leakage em ModuleMetricas."
            )
        return evaluate(y_true, score, threshold=threshold)["f1"]
    raise ValueError(f"metric deve ser 'pr_auc' ou 'f1', recebido: {metric!r}")


def bootstrap_paired_metric_diff(
    y_true: Sequence,
    score_a: Sequence,
    score_b: Sequence,
    metric: str = "pr_auc",
    threshold_a: Optional[float] = None,
    threshold_b: Optional[float] = None,
    n_bootstrap: int = 2000,
    ci: float = 0.95,
    random_state: Optional[int] = None,
) -> dict:
    """Bootstrap pareado por registro: estima a diferenca (metodo_b - metodo_a)
    de uma metrica dentro de UM dataset, reamostrando os registros de teste.

    y_true, score_a, score_b: mesmo tamanho, um valor por registro de teste.
    metric: 'pr_auc' (nao precisa de threshold) ou 'f1' (precisa de
            threshold_a/threshold_b, fixos, escolhidos na validacao).
    n_bootstrap: numero de reamostragens.
    ci: nivel do intervalo de confianca (ex.: 0.95 -> IC 95%).

    Reamostragens em que y_true reamostrado fica com uma unica classe sao
    descartadas (PR-AUC/F1 nao sao definidos nesse caso), isso e raro,
    mas pode acontecer em datasets com poucas anomalias (ex.: JarFraud).
    O numero de reamostragens validas usadas e reportado em
    `n_bootstrap_validos`.

    Retorna dict com: diff_medio, ci_low, ci_high, ci_nivel, p_valor,
    n_registros, n_bootstrap_validos, metric.
    """
    y_true = np.asarray(y_true)
    score_a = np.asarray(score_a)
    score_b = np.asarray(score_b)

    if not (len(y_true) == len(score_a) == len(score_b)):
        raise ValueError("y_true, score_a e score_b devem ter o mesmo tamanho.")

    n = len(y_true)
    rng = np.random.default_rng(random_state)

    diffs = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        y_resampled = y_true[idx]
        if len(np.unique(y_resampled)) < 2:
            continue  # reamostragem sem as duas classes, descartada
        try:
            val_a = _metric_value(y_resampled, score_a[idx], metric, threshold_a)
            val_b = _metric_value(y_resampled, score_b[idx], metric, threshold_b)
        except ValueError:
            continue
        diffs.append(val_b - val_a)

    n_validos = len(diffs)
    if n_validos == 0:
        raise ValueError(
            "Nenhuma reamostragem valida (todas ficaram com uma unica classe). "
            "Dataset provavelmente tem anomalias raras demais para bootstrap "
            "por registro -- considere reportar so o valor pontual."
        )

    diffs = np.array(diffs)
    alpha = 1 - ci
    ci_low, ci_high = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    # p-valor aproximado (bicaudal) via inversao de sinal: proporcao de
    # reamostragens no lado oposto ao da media, x2 (capado em 1.0)
    prop_oposto = float(np.mean(diffs <= 0)) if diffs.mean() > 0 else float(np.mean(diffs >= 0))
    p_valor = min(1.0, 2 * prop_oposto)

    return {
        "metric": metric,
        "diff_medio": float(diffs.mean()),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "ci_nivel": ci,
        "p_valor": p_valor,
        "n_registros": n,
        "n_bootstrap": n_bootstrap,
        "n_bootstrap_validos": n_validos,
    }


def bootstrap_paired_values(
    values_a: Sequence[float],
    values_b: Sequence[float],
    n_bootstrap: int = 10000,
    ci: float = 0.95,
    random_state: Optional[int] = None,
) -> dict:
    """Bootstrap pareado sobre uma lista PEQUENA de valores ja calculados
    (ex.: F1 de 10 folds de validacao cruzada, ou PR-AUC de N datasets) --
    reamostra os PARES (a[i], b[i]) com reposicao, nao registros
    individuais. Esta e a forma de bootstrap especificada no protocolo do
    TCC1 (reamostragem dos resultados de 10-fold CV), diferente de
    `bootstrap_paired_metric_diff`, que reamostra registros de teste
    dentro de UM dataset/fold.

    Retorna dict com: diff_medio (media de b - a), ci_low, ci_high,
    ci_nivel, p_valor (aproximado, por inversao de sinal), n_pares.
    """
    values_a = np.asarray(values_a, dtype=float)
    values_b = np.asarray(values_b, dtype=float)

    if len(values_a) != len(values_b):
        raise ValueError("values_a e values_b devem ter o mesmo tamanho.")
    n = len(values_a)
    if n < 2:
        raise ValueError("Sao necessarios pelo menos 2 pares para bootstrap.")

    rng = np.random.default_rng(random_state)
    diffs_originais = values_b - values_a

    diffs_bootstrap = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        diffs_bootstrap[i] = diffs_originais[idx].mean()

    alpha = 1 - ci
    ci_low, ci_high = np.percentile(diffs_bootstrap, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    media = float(diffs_bootstrap.mean())
    prop_oposto = float(np.mean(diffs_bootstrap <= 0)) if media > 0 else float(np.mean(diffs_bootstrap >= 0))
    p_valor = min(1.0, 2 * prop_oposto)

    return {
        "diff_medio": media,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "ci_nivel": ci,
        "p_valor": p_valor,
        "n_pares": n,
        "n_bootstrap": n_bootstrap,
    }


def _rank_biserial_effect_size(diffs: np.ndarray) -> float:
    """Correlacao bisserial por postos pareados (matched-pairs rank-biserial),
    o tamanho de efeito padrao para Wilcoxon signed-rank. Varia de -1 a 1;
    nao depende de aproximacao normal, entao e valida mesmo com n pequeno.
    """
    diffs = diffs[diffs != 0]  # mesma convencao 'wilcox' do scipy (descarta zeros)
    if len(diffs) == 0:
        return 0.0
    ranks = rankdata(np.abs(diffs))
    w_pos = ranks[diffs > 0].sum()
    w_neg = ranks[diffs < 0].sum()
    total = w_pos + w_neg
    if total == 0:
        return 0.0
    return float((w_pos - w_neg) / total)


def wilcoxon_paired_datasets(
    values_a: Sequence[float],
    values_b: Sequence[float],
    dataset_names: Optional[Sequence[str]] = None,
    alternative: str = "two-sided",
) -> dict:
    """Wilcoxon signed-rank pareado, comparando duas listas de valores de
    uma metrica-resumo, um valor por par, na mesma ordem (ex.: PR-AUC de
    metodo_a e metodo_b em cada um dos 4 datasets do projeto, ou em cada
    fold da validacao cruzada). O nome da funcao vem do primeiro uso, com
    um par por dataset; a chave "n_datasets" do resultado conta os pares.

    Inclui tamanho de efeito (rank-biserial pareado) e um aviso explicito
    sobre o poder estatistico dado o n (numero de pares), ja que com
    poucos pares o teste pode ser estruturalmente incapaz de detectar
    significancia (ver docstring do modulo). O piso do p-valor e o n
    minimo do aviso seguem `alternative` (bilateral ou unilateral).
    """
    values_a = np.asarray(values_a, dtype=float)
    values_b = np.asarray(values_b, dtype=float)

    if len(values_a) != len(values_b):
        raise ValueError("values_a e values_b devem ter o mesmo tamanho.")
    n = len(values_a)
    if n < 1:
        raise ValueError("E preciso pelo menos 1 par (dataset) para comparar.")
    if dataset_names is not None and len(dataset_names) != n:
        raise ValueError("dataset_names deve ter o mesmo tamanho de values_a/values_b.")

    diffs = values_b - values_a

    # menor p-valor exato POSSIVEL com n pares, sem empates/zeros (todas
    # as diferencas no mesmo sentido): 2 * (1/2)^n no bicaudal e (1/2)^n
    # no unicaudal; n_minimo e o menor n em que esse piso chega a 0.05
    bicaudal = alternative == "two-sided"
    fator = 2.0 if bicaudal else 1.0
    min_p_possivel = min(1.0, fator * (0.5 ** n))
    n_minimo = 1
    while fator * (0.5 ** n_minimo) > 0.05:
        n_minimo += 1
    tipo = "bicaudal" if bicaudal else "unicaudal"

    if np.all(diffs == 0):
        # scipy levanta erro se todas as diferencas forem zero
        statistic, p_valor = 0.0, 1.0
    else:
        statistic, p_valor = wilcoxon(values_b, values_a, alternative=alternative)
        statistic, p_valor = float(statistic), float(p_valor)

    effect_size = _rank_biserial_effect_size(diffs)

    aviso = (
        f"n={n} pares -- poder estatístico insuficiente por desenho. Menor "
        f"p-valor {tipo} exato possível com esse n é {min_p_possivel:.4f} "
        f"-- ou seja, mesmo que um método vença em TODOS os {n} pares, o "
        f"teste não pode atingir significância a alfa=0.05 (o {tipo} "
        f"precisaria de n >= {n_minimo}). Resultado deve ser lido como "
        "tamanho de efeito + direção, não como evidência de significância "
        "estatística."
    ) if min_p_possivel > 0.05 else (
        f"n={n} pares. Poder estatístico limitado, mas o teste {tipo} "
        f"pode atingir significância a alfa=0.05 (piso possível: {min_p_possivel:.4f})."
    )

    return {
        "n_datasets": n,
        "dataset_names": list(dataset_names) if dataset_names is not None else None,
        "diffs": diffs.tolist(),
        "statistic": statistic,
        "p_valor": p_valor,
        "alternative": alternative,
        "effect_size_rank_biserial": effect_size,
        "min_p_valor_possivel_com_este_n": min_p_possivel,
        "aviso_poder_estatistico": aviso,
    }
