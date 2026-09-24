"""
run_autoencoder_fakedata.py

Script de experimento (dados grandes demais para versionar, ~13MB).
Baixa o CSV real do FakeData, calibra o Autoencoder e avalia no teste.

Uso:
    python experiments/run_autoencoder_fakedata.py

AVISO: FakeData tem 17.156 features e so 75 amostras (p >> n, cenario
tipico de genomica). O Autoencoder pode ter dificuldade em generalizar
com tao poucas amostras de treino (~20-25 apos pseudo-validacao).
"""

import os
import sys
import urllib.request

import numpy as np
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fakenumdetect.preprocessamento.ModuleLoaderFakeData import load_fakedata
from fakenumdetect.preprocessamento.ModuleDatasetBundle import split_train_for_pseudo_validation
from fakenumdetect.ml.ModuleAutoencoder import (
    calibrate_autoencoder,
    reconstruction_error,
    determine_threshold_mad,
)
from fakenumdetect.avaliacao.ModuleMetricas import evaluate, find_best_f1_threshold, append_result_to_jsonl

DATA_URL = (
    "https://raw.githubusercontent.com/MSBradshaw/FakeData/master/"
    "Data/Random-Data-Set/CNA-100/test_cna_random1.csv"
)
import tempfile
LOCAL_PATH = os.path.join(tempfile.gettempdir(), "fakedata_real_experiment.csv")
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "results_autoencoder.jsonl")


def main():
    if not os.path.exists(LOCAL_PATH):
        print(f"Baixando {DATA_URL} ...")
        urllib.request.urlretrieve(DATA_URL, LOCAL_PATH)

    bundle = load_fakedata(LOCAL_PATH)
    print(f"Dataset: {bundle.name} | X shape: {bundle.X.shape}")
    print(f"Treino: {len(bundle.train_idx)} | Teste: {len(bundle.test_idx)} "
          f"({(bundle.y_test == 1).sum()} fabricados)")

    train_sub_idx, pseudo_val_idx = split_train_for_pseudo_validation(
        len(bundle.train_idx), val_fraction=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_sub = scaler.fit_transform(bundle.X_train[train_sub_idx])
    X_pseudo_val = scaler.transform(bundle.X_train[pseudo_val_idx])
    X_test = scaler.transform(bundle.X_test)

    calib = calibrate_autoencoder(
        X_train_sub, X_pseudo_val,
        param_grid={"hidden_cap": [64, 128, 256], "dropout": [0.1, 0.2]},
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
        "source": "FakeData (Bradshaw & Payne, 2021)",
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
