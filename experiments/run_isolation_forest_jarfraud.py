"""
run_isolation_forest_jarfraud.py

Script de experimento (nao e teste automatizado, os dados sao grandes
demais para versionar no repositorio, ~47MB). Baixa o CSV real do
JarFraud (Bao et al., 2020), remove linhas com valores ausentes nas
features (~13% do total, ver aviso abaixo), calibra o Isolation Forest e
avalia no split de teste.

Uso:
    python experiments/run_isolation_forest_jarfraud.py

AVISO - valores ausentes: ~13.4% das linhas tem pelo menos um NaN nas
features (colunas derivadas, ex.: ch_cm, dpi). Esta primeira versao
DESCARTA essas linhas (simplificacao deliberada, perde 55 das 964
fraudes conhecidas). Alternativa mais cuidadosa (imputacao ajustada so
no treino) fica para uma iteracao futura, se necessario.

Resultado documentado nesta execucao (referencia, para comparacao):
    F1 ~ 0.09, PR-AUC ~ 0.05, essencialmente no nivel do acaso. Testado
    com padronizacao e grade maior de hiperparametro (incl. max_samples):
    sem melhora. Achado real: fraude contabil sofisticada nao se comporta
    como "ponto isolado" no espaco de features brutas, a premissa do
    Isolation Forest nao se sustenta bem neste dataset.
"""

import os
import sys
import urllib.request

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fakenumdetect.preprocessamento.ModuleLoaderJarFraud import load_jarfraud
from fakenumdetect.ml.ModuleIsolationForest import calibrate_isolation_forest, raw_suspicion_score
from fakenumdetect.avaliacao.ModuleMetricas import evaluate, find_best_f1_threshold, append_result_to_jsonl

DATA_URL = "https://raw.githubusercontent.com/JarFraud/FraudDetection/master/data_FraudDetection_JAR2020.csv"
import tempfile
LOCAL_RAW_PATH = os.path.join(tempfile.gettempdir(), "jarfraud_full_experiment.csv")
LOCAL_CLEAN_PATH = os.path.join(tempfile.gettempdir(), "jarfraud_full_experiment_clean.csv")
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "results_isolation_forest.jsonl")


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

    calib = calibrate_isolation_forest(
        X_train, X_val,
        param_grid={"n_estimators": [100, 200, 500], "contamination": [0.005, 0.01, 0.035],
                    "max_samples": [256, 0.5, "auto"]},
    )
    print(f"Melhores hiperparametros: {calib['params']}")
    model = calib["model"]

    val_scores = raw_suspicion_score(model, X_val)
    threshold = float(np.percentile(val_scores, 95))
    test_scores = raw_suspicion_score(model, X_test)

    metrics = evaluate(bundle.y_test, test_scores, threshold=threshold)
    print("\n--- Resultado (threshold da validacao, sem leakage) ---")
    for k, v in metrics.items():
        print(f"{k}: {v}")

    _, best_f1 = find_best_f1_threshold(bundle.y_test, test_scores)
    print(f"\nMelhor F1 possivel (so diagnostico, usa label de teste): {best_f1:.4f}")

    append_result_to_jsonl(RESULTS_PATH, {
        "dataset": bundle.name,
        "source": "JarFraud (Bao et al., 2020)",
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
