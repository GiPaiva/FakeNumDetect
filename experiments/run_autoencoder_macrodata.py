"""
run_autoencoder_macrodata.py

Script de experimento para o AcademicAnomaly (MacrOData). Usa a fixture
real ja presente no repositorio (tests/fixtures/AcademicAnomaly.npz) --
nao baixa nada. MacrOData nao tem split de validacao proprio, entao
usamos `split_train_for_pseudo_validation`.

Uso:
    python experiments/run_autoencoder_macrodata.py
"""

import os
import sys

from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fakenumdetect.preprocessamento.ModuleLoaderMacrOData import load_macrodata
from fakenumdetect.preprocessamento.ModuleDatasetBundle import split_train_for_pseudo_validation
from fakenumdetect.ml.ModuleAutoencoder import (
    calibrate_autoencoder,
    reconstruction_error,
    determine_threshold_mad,
)
from fakenumdetect.avaliacao.ModuleMetricas import evaluate, find_best_f1_threshold, append_result_to_jsonl

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "..", "tests", "fixtures", "AcademicAnomaly.npz")
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "results_autoencoder.jsonl")


def main():
    bundle = load_macrodata(FIXTURE_PATH)
    print(f"Dataset: {bundle.name} | X shape: {bundle.X.shape}")
    print(f"Treino: {len(bundle.train_idx)} | Teste: {len(bundle.test_idx)} "
          f"({(bundle.y_test == 1).sum()} anomalias)")

    train_sub_idx, pseudo_val_idx = split_train_for_pseudo_validation(
        len(bundle.train_idx), val_fraction=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_sub = scaler.fit_transform(bundle.X_train[train_sub_idx])
    X_pseudo_val = scaler.transform(bundle.X_train[pseudo_val_idx])
    X_test = scaler.transform(bundle.X_test)

    calib = calibrate_autoencoder(
        X_train_sub, X_pseudo_val,
        param_grid={"hidden_cap": [16, 32, 64], "dropout": [0.0, 0.1]},
        epochs=100, patience=10,
        sparsity_lambda=0.03,  # Sparse AE, lambda de results_esparsidade_autoencoder.jsonl
    )
    print(f"Melhores hiperparametros: {calib['params']}")
    model = calib["model"]

    threshold = determine_threshold_mad(model, X_pseudo_val, k=3.0)
    test_errors = reconstruction_error(model, X_test)
    metrics = evaluate(bundle.y_test, test_errors, threshold=threshold)

    print("\n--- Resultado (threshold da pseudo-validacao, sem leakage) ---")
    for k, v in metrics.items():
        print(f"{k}: {v}")

    _, best_f1 = find_best_f1_threshold(bundle.y_test, test_errors)
    print(f"\nMelhor F1 possivel (so diagnostico, usa label de teste): {best_f1:.4f}")

    append_result_to_jsonl(RESULTS_PATH, {
        "dataset": bundle.name,
        "source": "MacrOData",
        "method": "autoencoder",
        "split": "test",
        "n_test": len(bundle.test_idx),
        "n_anomalies_test": int((bundle.y_test == 1).sum()),
        "hyperparams": calib["params"],
        "threshold_strategy": "median_mad_k3_pseudo_val",
        **{k: metrics[k] for k in ("precision", "recall", "f1", "pr_auc", "mcc")},
        "best_f1_diagnostic": best_f1,
    })
    print(f"\nResultado salvo em {RESULTS_PATH}")


if __name__ == "__main__":
    main()
