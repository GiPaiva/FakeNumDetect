"""
run_isolation_forest_breastw.py

Script de experimento para o breastw (ADBench). Usa a fixture real ja
presente no repositorio (tests/fixtures/4_breastw.npz),nao baixa nada.

Uso:
    python experiments/run_isolation_forest_breastw.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fakenumdetect.preprocessamento.ModuleLoaderADBench import load_adbench
from fakenumdetect.ml.ModuleIsolationForest import calibrate_isolation_forest, raw_suspicion_score
from fakenumdetect.avaliacao.ModuleMetricas import evaluate, find_best_f1_threshold, append_result_to_jsonl

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "..", "tests", "fixtures", "4_breastw.npz")
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "results_isolation_forest.jsonl")


def main():
    bundle = load_adbench(FIXTURE_PATH)
    print(f"Dataset: {bundle.name} | X shape: {bundle.X.shape}")
    print(f"Treino: {len(bundle.train_idx)} | Val: {len(bundle.val_idx)} | "
          f"Teste: {len(bundle.test_idx)} ({(bundle.y_test == 1).sum()} anomalias)")

    calib = calibrate_isolation_forest(
        bundle.X_train, bundle.X_val,
        param_grid={"n_estimators": [50, 100, 200], "contamination": [0.01, 0.05, 0.1]},
    )
    print(f"Melhores hiperparametros: {calib['params']}")
    model = calib["model"]

    val_scores = raw_suspicion_score(model, bundle.X_val)
    threshold = float(np.percentile(val_scores, 95))
    test_scores = raw_suspicion_score(model, bundle.X_test)

    metrics = evaluate(bundle.y_test, test_scores, threshold=threshold)
    print("\n--- Resultado (threshold da validacao, sem leakage) ---")
    for k, v in metrics.items():
        print(f"{k}: {v}")

    _, best_f1 = find_best_f1_threshold(bundle.y_test, test_scores)
    print(f"\nMelhor F1 possivel (so diagnostico, usa label de teste): {best_f1:.4f}")

    append_result_to_jsonl(RESULTS_PATH, {
        "dataset": bundle.name,
        "source": "ADBench",
        "method": "isolation_forest",
        "split": "test",
        "n_test": len(bundle.test_idx),
        "n_anomalies_test": int((bundle.y_test == 1).sum()),
        "hyperparams": calib["params"],
        "threshold_strategy": "percentile_95_val",
        **{k: metrics[k] for k in ("precision", "recall", "f1", "pr_auc", "mcc")},
        "best_f1_diagnostic": best_f1,
    })
    print(f"\nResultado salvo em {RESULTS_PATH}")


if __name__ == "__main__":
    main()
