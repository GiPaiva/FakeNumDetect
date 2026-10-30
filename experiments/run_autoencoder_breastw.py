"""
run_autoencoder_breastw.py

Script de experimento para o breastw (ADBench). Usa a fixture real ja
presente no repositorio (tests/fixtures/4_breastw.npz),nao baixa nada.

Uso:
    python experiments/run_autoencoder_breastw.py
"""

import os
import sys

from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fakenumdetect.preprocessamento.ModuleLoaderADBench import load_adbench
from fakenumdetect.ml.ModuleAutoencoder import (
    calibrate_autoencoder,
    reconstruction_error,
    determine_threshold_mad,
)
from fakenumdetect.avaliacao.ModuleMetricas import evaluate, find_best_f1_threshold, append_result_to_jsonl

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "..", "tests", "fixtures", "4_breastw.npz")
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "results_autoencoder.jsonl")


def main():
    bundle = load_adbench(FIXTURE_PATH)
    print(f"Dataset: {bundle.name} | X shape: {bundle.X.shape}")
    print(f"Treino: {len(bundle.train_idx)} | Val: {len(bundle.val_idx)} | "
          f"Teste: {len(bundle.test_idx)} ({(bundle.y_test == 1).sum()} anomalias)")

    scaler = StandardScaler()
    X_train = scaler.fit_transform(bundle.X_train)
    X_val = scaler.transform(bundle.X_val)
    X_test = scaler.transform(bundle.X_test)

    calib = calibrate_autoencoder(
        X_train, X_val,
        param_grid={"hidden_cap": [8, 16, 32], "dropout": [0.0, 0.1]},
        epochs=100, patience=10,
        sparsity_lambda=0.01,  # Sparse AE, lambda de results_esparsidade_autoencoder.jsonl
    )
    print(f"Melhores hiperparametros: {calib['params']}")
    model = calib["model"]

    threshold = determine_threshold_mad(model, X_val, k=3.0)
    test_errors = reconstruction_error(model, X_test)
    metrics = evaluate(bundle.y_test, test_errors, threshold=threshold)

    print("\n--- Resultado (threshold da validacao, sem leakage) ---")
    for k, v in metrics.items():
        print(f"{k}: {v}")

    _, best_f1 = find_best_f1_threshold(bundle.y_test, test_errors)
    print(f"\nMelhor F1 possivel (so diagnostico, usa label de teste): {best_f1:.4f}")

    append_result_to_jsonl(RESULTS_PATH, {
        "dataset": bundle.name,
        "source": "ADBench",
        "method": "autoencoder",
        "split": "test",
        "n_test": len(bundle.test_idx),
        "n_anomalies_test": int((bundle.y_test == 1).sum()),
        "hyperparams": calib["params"],
        "threshold_strategy": "median_mad_k3_val",
        **{k: metrics[k] for k in ("precision", "recall", "f1", "pr_auc", "mcc")},
        "best_f1_diagnostic": best_f1,
    })
    print(f"\nResultado salvo em {RESULTS_PATH}")


if __name__ == "__main__":
    main()
