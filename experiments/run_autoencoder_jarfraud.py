"""
run_autoencoder_jarfraud.py

Script de experimento (dados grandes demais para versionar, ~47MB).
Baixa o CSV real do JarFraud, remove linhas com NaN nas features
(mesma limpeza usada no experimento do Isolation Forest, ver aviso em
run_isolation_forest_jarfraud.py), calibra o Autoencoder e avalia.

Uso:
    python experiments/run_autoencoder_jarfraud.py
"""

import os
import sys
import urllib.request

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fakenumdetect.preprocessamento.ModuleLoaderJarFraud import load_jarfraud
from fakenumdetect.ml.ModuleAutoencoder import (
    calibrate_autoencoder,
    reconstruction_error,
    determine_threshold_mad,
)
from fakenumdetect.avaliacao.ModuleMetricas import evaluate, find_best_f1_threshold, append_result_to_jsonl

DATA_URL = "https://raw.githubusercontent.com/JarFraud/FraudDetection/master/data_FraudDetection_JAR2020.csv"
import tempfile
LOCAL_RAW_PATH = os.path.join(tempfile.gettempdir(), "jarfraud_full_experiment.csv")
LOCAL_CLEAN_PATH = os.path.join(tempfile.gettempdir(), "jarfraud_full_experiment_clean.csv")
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "results_autoencoder.jsonl")


def main():
    if not os.path.exists(LOCAL_RAW_PATH):
        print(f"Baixando {DATA_URL} ...")
        urllib.request.urlretrieve(DATA_URL, LOCAL_RAW_PATH)

    if not os.path.exists(LOCAL_CLEAN_PATH):
        df = pd.read_csv(LOCAL_RAW_PATH)
        feature_cols = [c for c in df.columns if c not in ("fyear", "gvkey", "p_aaer", "misstate")]
        before = len(df)
        df = df.dropna(subset=feature_cols)
        print(f"Removidas {before - len(df)} linhas com NaN ({(before - len(df)) / before:.1%})")
        df.to_csv(LOCAL_CLEAN_PATH, index=False)

    bundle = load_jarfraud(LOCAL_CLEAN_PATH)
    print(f"Dataset: {bundle.name} | X shape: {bundle.X.shape}")
    print(f"Treino: {len(bundle.train_idx)} | Val: {len(bundle.val_idx)} | "
          f"Teste: {len(bundle.test_idx)} ({(bundle.y_test == 1).sum()} fraudes)")

    scaler = StandardScaler()
    X_train = scaler.fit_transform(bundle.X_train)
    X_val = scaler.transform(bundle.X_val)
    X_test = scaler.transform(bundle.X_test)

    calib = calibrate_autoencoder(
        X_train, X_val,
        param_grid={"hidden_cap": [32, 64], "dropout": [0.1], "batch_size": [512]},
        epochs=20, patience=5,  # dataset grande (~75k amostras),reduzido por restricao de tempo/CPU
        sparsity_lambda=0.03,  # Sparse AE, lambda de results_esparsidade_autoencoder.jsonl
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
        "source": "JarFraud (Bao et al., 2020)",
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
