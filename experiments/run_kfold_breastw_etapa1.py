"""
run_kfold_breastw_etapa1.py

ETAPA 1 (validacao de design): roda o protocolo estatistico do TCC1 --
10-fold CV semi-supervisionada, comparando Isolation Forest, Autoencoder
e o Score Unificado (IF + AE + Benford) -- SO no breastw, antes de rodar
nos outros 3 datasets. Objetivo: validar que o desenho do k-fold e da
comparacao funciona corretamente com dado real, antes de pagar o custo
computacional de rodar em datasets maiores (especialmente JarFraud).

DECISAO METODOLOGICA (confirmada com o autor do projeto): os hiperparametros de IF e AE NAO sao recalibrados a cada fold (isso seria CV
aninhada, o "correto" mais rigoroso, mas caro). Em vez disso, reusa-se o
MESMO hiperparametro ja calibrado no split original (documentado em
results/results_isolation_forest.jsonl e results_autoencoder.jsonl) em
todos os 10 folds. Isso e uma simplificacao que deve ser declarada
explicitamente como tal no TCC2 -- nao e CV aninhada de verdade.

Threshold por fold: SEMPRE derivado da pseudo-validacao daquele fold
(nunca do teste), seguindo a mesma regra anti-leakage ja usada no
projeto (ver ModuleMetricas):
  - IF: percentil 95 do raw_suspicion_score na validacao do fold.
  - AE: median + k=3*MAD do reconstruction_error na validacao do fold.
  - Unificado (IF+AE+Benford): cada score e normalizado com a escala
    (min/max) da VALIDACAO do fold (nunca do teste), depois combinado
    por media simples; threshold = percentil 95 do unificado na
    validacao do fold.

Ao final: Wilcoxon (reusando wilcoxon_paired_datasets, generico o
suficiente para pares == folds) + bootstrap pareado sobre os 10 folds
(bootstrap_paired_values), comparando Unificado vs IF e Unificado vs AE,
em F1.

Uso:
    python experiments/run_kfold_breastw_etapa1.py
"""

import os
import sys

import numpy as np
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fakenumdetect.preprocessamento.ModuleLoaderADBench import load_adbench
from fakenumdetect.preprocessamento.ModuleDatasetBundle import generate_kfold_semi_supervised
from fakenumdetect.ml.ModuleIsolationForest import calibrate_isolation_forest, raw_suspicion_score
from fakenumdetect.ml.ModuleAutoencoder import calibrate_autoencoder, reconstruction_error, determine_threshold_mad
from fakenumdetect.estatisticas.ModuleBenford import benford_record_suspicion_score
from fakenumdetect.avaliacao.ModuleMetricas import evaluate, append_result_to_jsonl
from fakenumdetect.avaliacao.ModuleComparacaoEstatistica import (
    bootstrap_paired_values,
    wilcoxon_paired_datasets,
)

HERE = os.path.dirname(__file__)
FIXTURE_PATH = os.path.join(HERE, "..", "tests", "fixtures", "4_breastw.npz")
RESULTS_PATH = os.path.join(HERE, "..", "results", "results_kfold_comparacao.jsonl")

# hiperparametros ja calibrados no split original (results_*.jsonl),
# REUSADOS em todos os folds -- ver aviso metodologico no docstring
IF_PARAMS = {"n_estimators": 50, "contamination": 0.01}
AE_PARAM_GRID = {"hidden_cap": [8], "dropout": [0.0]}
AE_EPOCHS, AE_PATIENCE = 100, 10

N_SPLITS = 10


def _normalize_com_referencia(score, ref_min, ref_max):
    """Normaliza `score` usando min/max de referencia (da validacao do
    fold, nunca do teste) -- evita reusar o proprio array para definir
    escala, o que vazaria informacao do conjunto avaliado."""
    if ref_max - ref_min == 0:
        return np.zeros_like(score, dtype=float)
    return (np.asarray(score, dtype=float) - ref_min) / (ref_max - ref_min)


def main():
    bundle = load_adbench(FIXTURE_PATH)
    y = bundle.y
    X = bundle.X

    print(f"Dataset: {bundle.name} | X shape: {X.shape} | "
          f"total anomalias: {(y == 1).sum()}/{len(y)}")

    folds = generate_kfold_semi_supervised(y, n_splits=N_SPLITS, random_state=42)
    print(f"{len(folds)} folds gerados.\n")

    f1_if, f1_ae, f1_unificado = [], [], []

    for f in folds:
        fold_num = f["fold"]
        train_idx, val_idx, test_idx = f["train_idx"], f["val_idx"], f["test_idx"]

        X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
        y_test = y[test_idx]

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)
        X_test_s = scaler.transform(X_test)

        # --- Isolation Forest (hiperparametros reusados, sem grid search) ---
        if_calib = calibrate_isolation_forest(X_train, X_val, param_grid={
            k: [v] for k, v in IF_PARAMS.items()
        })
        if_model = if_calib["model"]
        if_val_scores = raw_suspicion_score(if_model, X_val)
        if_threshold = float(np.percentile(if_val_scores, 95))
        if_test_scores = raw_suspicion_score(if_model, X_test)
        m_if = evaluate(y_test, if_test_scores, threshold=if_threshold)

        # --- Autoencoder (hiperparametros reusados) ---
        ae_calib = calibrate_autoencoder(
            X_train_s, X_val_s, param_grid=AE_PARAM_GRID,
            epochs=AE_EPOCHS, patience=AE_PATIENCE,
        )
        ae_model = ae_calib["model"]
        ae_threshold = determine_threshold_mad(ae_model, X_val_s, k=3.0)
        ae_test_errors = reconstruction_error(ae_model, X_test_s)
        m_ae = evaluate(y_test, ae_test_errors, threshold=ae_threshold)

        # --- Score Unificado (IF + AE + Benford), escala fixada na validacao ---
        ae_val_errors = reconstruction_error(ae_model, X_val_s)
        benford_val = benford_record_suspicion_score(X_val)
        benford_test = benford_record_suspicion_score(X_test)

        if_val_n = _normalize_com_referencia(if_val_scores, if_val_scores.min(), if_val_scores.max())
        ae_val_n = _normalize_com_referencia(ae_val_errors, ae_val_errors.min(), ae_val_errors.max())
        benford_val_n = _normalize_com_referencia(benford_val, benford_val.min(), benford_val.max())
        unificado_val = (if_val_n + ae_val_n + benford_val_n) / 3.0
        unificado_threshold = float(np.percentile(unificado_val, 95))

        if_test_n = _normalize_com_referencia(if_test_scores, if_val_scores.min(), if_val_scores.max())
        ae_test_n = _normalize_com_referencia(ae_test_errors, ae_val_errors.min(), ae_val_errors.max())
        benford_test_n = _normalize_com_referencia(benford_test, benford_val.min(), benford_val.max())
        unificado_test = (if_test_n + ae_test_n + benford_test_n) / 3.0
        m_uni = evaluate(y_test, unificado_test, threshold=unificado_threshold)

        f1_if.append(m_if["f1"])
        f1_ae.append(m_ae["f1"])
        f1_unificado.append(m_uni["f1"])

        print(f"Fold {fold_num}: n_test={f['n_test']} (anomalias={f['n_anomalias_test']}) | "
              f"F1 IF={m_if['f1']:.4f} | F1 AE={m_ae['f1']:.4f} | F1 Unificado={m_uni['f1']:.4f}")

        append_result_to_jsonl(RESULTS_PATH, {
            "tipo": "fold_individual",
            "dataset": bundle.name,
            "fold": fold_num,
            "n_test": f["n_test"],
            "n_anomalias_test": f["n_anomalias_test"],
            "f1_isolation_forest": m_if["f1"],
            "f1_autoencoder": m_ae["f1"],
            "f1_unificado": m_uni["f1"],
            "pr_auc_isolation_forest": m_if["pr_auc"],
            "pr_auc_autoencoder": m_ae["pr_auc"],
            "pr_auc_unificado": m_uni["pr_auc"],
        })

    print(f"\n{'=' * 70}\nResumo: F1 medio +/- desvio padrao entre os {N_SPLITS} folds\n{'=' * 70}")
    print(f"Isolation Forest: {np.mean(f1_if):.4f} +/- {np.std(f1_if):.4f}")
    print(f"Autoencoder:      {np.mean(f1_ae):.4f} +/- {np.std(f1_ae):.4f}")
    print(f"Unificado:        {np.mean(f1_unificado):.4f} +/- {np.std(f1_unificado):.4f}")

    for nome_a, valores_a in [("isolation_forest", f1_if), ("autoencoder", f1_ae)]:
        print(f"\n--- Unificado vs {nome_a} (F1, {N_SPLITS} folds) ---")
        wilc = wilcoxon_paired_datasets(valores_a, f1_unificado,
                                         dataset_names=[f"fold_{f['fold']}" for f in folds])
        boot = bootstrap_paired_values(valores_a, f1_unificado, n_bootstrap=10000, random_state=42)

        print(f"Wilcoxon: W={wilc['statistic']:.4f} | p={wilc['p_valor']:.4f} | "
              f"efeito(rank-biserial)={wilc['effect_size_rank_biserial']:+.4f}")
        print(f"AVISO: {wilc['aviso_poder_estatistico']}")
        print(f"Bootstrap sobre os folds: dif_media(Unificado-{nome_a})={boot['diff_medio']:+.4f} "
              f"[IC 95%: {boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}] | p={boot['p_valor']:.4f}")

        append_result_to_jsonl(RESULTS_PATH, {
            "tipo": "comparacao_cv",
            "dataset": bundle.name,
            "metodo_a": nome_a,
            "metodo_b": "unificado",
            "metrica": "f1",
            "n_folds": N_SPLITS,
            "wilcoxon": wilc,
            "bootstrap_sobre_folds": boot,
        })

    print(f"\nResultados salvos em {RESULTS_PATH}")


if __name__ == "__main__":
    main()
