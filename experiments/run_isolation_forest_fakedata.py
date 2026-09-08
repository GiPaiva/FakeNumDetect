"""
run_isolation_forest_fakedata.py

Script de experimento (nao e teste automatizado, os dados sao grandes
demais para versionar no repositorio, ~13MB). Baixa o CSV real do
FakeData (Bradshaw & Payne, 2021), calibra o Isolation Forest e avalia
no split de teste.

Uso:
    python experiments/run_isolation_forest_fakedata.py

Resultado documentado nesta execucao (referencia, para comparacao):
    F1 ~ 0.877, PR-AUC ~ 0.986, recall = 1.0 (pegou todos os 25
    fabricados no teste, com alguns falsos positivos).
"""

import os
import sys
import urllib.request

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fakenumdetect.preprocessamento.ModuleLoaderFakeData import load_fakedata
from fakenumdetect.preprocessamento.ModuleDatasetBundle import split_train_for_pseudo_validation
from fakenumdetect.ml.ModuleIsolationForest import calibrate_isolation_forest, raw_suspicion_score
from fakenumdetect.avaliacao.ModuleMetricas import evaluate, find_best_f1_threshold, append_result_to_jsonl

DATA_URL = (
    "https://raw.githubusercontent.com/MSBradshaw/FakeData/master/"
    "Data/Random-Data-Set/CNA-100/test_cna_random1.csv"
)
import tempfile
LOCAL_PATH = os.path.join(tempfile.gettempdir(), "fakedata_real_experiment.csv")
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "results_isolation_forest.jsonl")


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
    X_train_sub = bundle.X_train[train_sub_idx]
    X_pseudo_val = bundle.X_train[pseudo_val_idx]

    calib = calibrate_isolation_forest(
        X_train_sub, X_pseudo_val,
        param_grid={"n_estimators": [50, 100, 200], "contamination": [0.05, 0.1, 0.2]},
    )
    print(f"Melhores hiperparametros: {calib['params']}")
    model = calib["model"]

    pseudo_val_scores = raw_suspicion_score(model, X_pseudo_val)
    threshold = float(np.percentile(pseudo_val_scores, 95))
    test_scores = raw_suspicion_score(model, bundle.X_test)

    metrics = evaluate(bundle.y_test, test_scores, threshold=threshold)
    print("\n--- Resultado (threshold da pseudo-validacao, sem leakage) ---")
    for k, v in metrics.items():
        print(f"{k}: {v}")

    _, best_f1 = find_best_f1_threshold(bundle.y_test, test_scores)
    print(f"\nMelhor F1 possivel (so diagnostico, usa label de teste): {best_f1:.4f}")

    append_result_to_jsonl(RESULTS_PATH, {
        "dataset": bundle.name,
        "source": "FakeData (Bradshaw & Payne, 2021)",
        "method": "isolation_forest",
        "split": "test",
        "n_test": len(bundle.test_idx),
        "n_anomalies_test": int((bundle.y_test == 1).sum()),
        "hyperparams": calib["params"],
        "threshold_strategy": "percentile_95_pseudo_val",
        **{k: metrics[k] for k in ("precision", "recall", "f1", "pr_auc", "mcc")},
        "best_f1_diagnostic": best_f1,
    })
    print(f"\nResultado salvo em {RESULTS_PATH}")


if __name__ == "__main__":
    main()
