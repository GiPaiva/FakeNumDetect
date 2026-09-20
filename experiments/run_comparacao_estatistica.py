"""
run_comparacao_estatistica.py

Roda a comparacao formal Isolation Forest vs Autoencoder nos 4 datasets
reais do projeto, em duas camadas (ver docstring de
ModuleComparacaoEstatistica.py):

1) Bootstrap pareado por registro, DENTRO de cada dataset (PR-AUC).
2) Wilcoxon pareado ENTRE os 4 datasets, usando o PR-AUC final de cada
   metodo em cada dataset.

Reusa exatamente os mesmos hiperparametros/estrategias de threshold ja
usados nos scripts individuais (run_isolation_forest_*.py e
run_autoencoder_*.py), para que os numeros sejam comparaveis com os ja
registrados em results/results_isolation_forest.jsonl e
results/results_autoencoder.jsonl.

Uso:
    python experiments/run_comparacao_estatistica.py
"""

import os
import sys
import tempfile
import urllib.request

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fakenumdetect.preprocessamento.ModuleLoaderADBench import load_adbench
from fakenumdetect.preprocessamento.ModuleLoaderMacrOData import load_macrodata
from fakenumdetect.preprocessamento.ModuleLoaderFakeData import load_fakedata
from fakenumdetect.preprocessamento.ModuleLoaderJarFraud import load_jarfraud
from fakenumdetect.preprocessamento.ModuleDatasetBundle import split_train_for_pseudo_validation
from fakenumdetect.ml.ModuleIsolationForest import calibrate_isolation_forest, raw_suspicion_score
from fakenumdetect.ml.ModuleAutoencoder import calibrate_autoencoder, reconstruction_error
from fakenumdetect.avaliacao.ModuleMetricas import evaluate, append_result_to_jsonl
from fakenumdetect.avaliacao.ModuleComparacaoEstatistica import (
    bootstrap_paired_metric_diff,
    wilcoxon_paired_datasets,
)

HERE = os.path.dirname(__file__)
RESULTS_PATH = os.path.join(HERE, "..", "results", "results_comparacao_estatistica.jsonl")
N_BOOTSTRAP = 2000


def _processar(nome_dataset, y_test, if_scores, ae_scores, if_pr_auc, ae_pr_auc):
    """Roda o bootstrap pareado por registro (PR-AUC) e salva/imprime."""
    print(f"\n--- Bootstrap pareado por registro: {nome_dataset} (PR-AUC) ---")
    resultado = bootstrap_paired_metric_diff(
        y_test, if_scores, ae_scores, metric="pr_auc",
        n_bootstrap=N_BOOTSTRAP, random_state=42,
    )
    print(f"PR-AUC IF (ponto): {if_pr_auc:.4f} | PR-AUC AE (ponto): {ae_pr_auc:.4f}")
    print(f"Diferenca media (AE - IF), bootstrap: {resultado['diff_medio']:+.4f} "
          f"[IC 95%: {resultado['ci_low']:+.4f}, {resultado['ci_high']:+.4f}]")
    print(f"p-valor (bootstrap, aproximado): {resultado['p_valor']:.4f} "
          f"({resultado['n_bootstrap_validos']}/{resultado['n_bootstrap']} reamostragens validas)")

    append_result_to_jsonl(RESULTS_PATH, {
        "tipo": "bootstrap_pareado_por_registro",
        "dataset": nome_dataset,
        "metodo_a": "isolation_forest",
        "metodo_b": "autoencoder",
        "pr_auc_a_ponto": if_pr_auc,
        "pr_auc_b_ponto": ae_pr_auc,
        **resultado,
    })
    return if_pr_auc, ae_pr_auc


def rodar_breastw():
    fixture = os.path.join(HERE, "..", "tests", "fixtures", "4_breastw.npz")
    bundle = load_adbench(fixture)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(bundle.X_train)
    X_val_s = scaler.transform(bundle.X_val)
    X_test_s = scaler.transform(bundle.X_test)

    if_calib = calibrate_isolation_forest(
        bundle.X_train, bundle.X_val,
        param_grid={"n_estimators": [50, 100, 200], "contamination": [0.01, 0.05, 0.1]},
    )
    ae_calib = calibrate_autoencoder(
        X_train_s, X_val_s,
        param_grid={"hidden_cap": [8, 16, 32], "dropout": [0.0, 0.1]},
        epochs=100, patience=10,
    )

    if_scores = raw_suspicion_score(if_calib["model"], bundle.X_test)
    ae_scores = reconstruction_error(ae_calib["model"], X_test_s)

    if_pr_auc = evaluate(bundle.y_test, if_scores, threshold=0)["pr_auc"]
    ae_pr_auc = evaluate(bundle.y_test, ae_scores, threshold=0)["pr_auc"]
    return _processar("4_breastw", bundle.y_test, if_scores, ae_scores, if_pr_auc, ae_pr_auc)


def rodar_macrodata():
    fixture = os.path.join(HERE, "..", "tests", "fixtures", "AcademicAnomaly.npz")
    bundle = load_macrodata(fixture)

    train_sub_idx, pseudo_val_idx = split_train_for_pseudo_validation(
        len(bundle.train_idx), val_fraction=0.2, random_state=42
    )
    X_train_sub = bundle.X_train[train_sub_idx]
    X_pseudo_val = bundle.X_train[pseudo_val_idx]

    scaler = StandardScaler()
    X_train_sub_s = scaler.fit_transform(X_train_sub)
    X_pseudo_val_s = scaler.transform(X_pseudo_val)
    X_test_s = scaler.transform(bundle.X_test)

    if_calib = calibrate_isolation_forest(
        X_train_sub, X_pseudo_val,
        param_grid={"n_estimators": [50, 100, 200], "contamination": [0.01, 0.05, 0.1]},
    )
    ae_calib = calibrate_autoencoder(
        X_train_sub_s, X_pseudo_val_s,
        param_grid={"hidden_cap": [16, 32, 64], "dropout": [0.0, 0.1]},
        epochs=100, patience=10,
    )

    if_scores = raw_suspicion_score(if_calib["model"], bundle.X_test)
    ae_scores = reconstruction_error(ae_calib["model"], X_test_s)

    if_pr_auc = evaluate(bundle.y_test, if_scores, threshold=0)["pr_auc"]
    ae_pr_auc = evaluate(bundle.y_test, ae_scores, threshold=0)["pr_auc"]
    return _processar("AcademicAnomaly", bundle.y_test, if_scores, ae_scores, if_pr_auc, ae_pr_auc)


def rodar_fakedata():
    data_url = (
        "https://raw.githubusercontent.com/MSBradshaw/FakeData/master/"
        "Data/Random-Data-Set/CNA-100/test_cna_random1.csv"
    )
    local_path = os.path.join(tempfile.gettempdir(), "fakedata_real_experiment.csv")
    if not os.path.exists(local_path):
        print(f"Baixando {data_url} ...")
        urllib.request.urlretrieve(data_url, local_path)

    bundle = load_fakedata(local_path)
    train_sub_idx, pseudo_val_idx = split_train_for_pseudo_validation(
        len(bundle.train_idx), val_fraction=0.2, random_state=42
    )
    X_train_sub = bundle.X_train[train_sub_idx]
    X_pseudo_val = bundle.X_train[pseudo_val_idx]

    scaler = StandardScaler()
    X_train_sub_s = scaler.fit_transform(X_train_sub)
    X_pseudo_val_s = scaler.transform(X_pseudo_val)
    X_test_s = scaler.transform(bundle.X_test)

    if_calib = calibrate_isolation_forest(
        X_train_sub, X_pseudo_val,
        param_grid={"n_estimators": [50, 100, 200], "contamination": [0.05, 0.1, 0.2]},
    )
    ae_calib = calibrate_autoencoder(
        X_train_sub_s, X_pseudo_val_s,
        param_grid={"hidden_cap": [64, 128, 256], "dropout": [0.1, 0.2]},
        epochs=100, patience=10,
    )

    if_scores = raw_suspicion_score(if_calib["model"], bundle.X_test)
    ae_scores = reconstruction_error(ae_calib["model"], X_test_s)

    if_pr_auc = evaluate(bundle.y_test, if_scores, threshold=0)["pr_auc"]
    ae_pr_auc = evaluate(bundle.y_test, ae_scores, threshold=0)["pr_auc"]
    return _processar("fakedata_real_experiment", bundle.y_test, if_scores, ae_scores, if_pr_auc, ae_pr_auc)


def rodar_jarfraud():
    data_url = "https://raw.githubusercontent.com/JarFraud/FraudDetection/master/data_FraudDetection_JAR2020.csv"
    local_raw = os.path.join(tempfile.gettempdir(), "jarfraud_full_experiment.csv")
    local_clean = os.path.join(tempfile.gettempdir(), "jarfraud_full_experiment_clean.csv")

    if not os.path.exists(local_raw):
        print(f"Baixando {data_url} ...")
        urllib.request.urlretrieve(data_url, local_raw)
    if not os.path.exists(local_clean):
        df = pd.read_csv(local_raw)
        feature_cols = [c for c in df.columns if c not in ("fyear", "gvkey", "p_aaer", "misstate")]
        df = df.dropna(subset=feature_cols)
        df.to_csv(local_clean, index=False)

    bundle = load_jarfraud(local_clean)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(bundle.X_train)
    X_val_s = scaler.transform(bundle.X_val)
    X_test_s = scaler.transform(bundle.X_test)

    if_calib = calibrate_isolation_forest(
        X_train_s, X_val_s,
        param_grid={"n_estimators": [100, 200, 500], "contamination": [0.005, 0.01, 0.035],
                    "max_samples": [256, 0.5, "auto"]},
    )
    ae_calib = calibrate_autoencoder(
        X_train_s, X_val_s,
        param_grid={"hidden_cap": [32, 64], "dropout": [0.1], "batch_size": [512]},
        epochs=20, patience=5,
    )

    if_scores = raw_suspicion_score(if_calib["model"], X_test_s)
    ae_scores = reconstruction_error(ae_calib["model"], X_test_s)

    if_pr_auc = evaluate(bundle.y_test, if_scores, threshold=0)["pr_auc"]
    ae_pr_auc = evaluate(bundle.y_test, ae_scores, threshold=0)["pr_auc"]
    return _processar("jarfraud_full_experiment_clean", bundle.y_test, if_scores, ae_scores, if_pr_auc, ae_pr_auc)


DATASETS = [
    ("4_breastw", rodar_breastw),
    ("AcademicAnomaly", rodar_macrodata),
    ("fakedata_real_experiment", rodar_fakedata),
    ("jarfraud_full_experiment_clean", rodar_jarfraud),
]

PONTOS_CACHE = os.path.join(tempfile.gettempdir(), "comparacao_pr_auc_pontos.csv")


def rodar_um(nome_alvo: str):
    """Roda so um dataset (permite quebrar a execucao total em chamadas
    menores) e guarda o ponto (PR-AUC IF/AE) num CSV de cache em tempfile
    para o resumo final poder ser montado depois, sem precisar re-treinar."""
    for nome, funcao in DATASETS:
        if nome == nome_alvo:
            print(f"\n{'=' * 70}\n{nome}\n{'=' * 70}")
            if_pr, ae_pr = funcao()
            linha = f"{nome},{if_pr},{ae_pr}\n"
            existentes = {}
            if os.path.exists(PONTOS_CACHE):
                with open(PONTOS_CACHE) as f:
                    for l in f:
                        n, a, b = l.strip().split(",")
                        existentes[n] = (a, b)
            existentes[nome] = (str(if_pr), str(ae_pr))
            with open(PONTOS_CACHE, "w") as f:
                for n, (a, b) in existentes.items():
                    f.write(f"{n},{a},{b}\n")
            return
    raise ValueError(f"Dataset desconhecido: {nome_alvo}")


def resumo_final():
    """Le o cache de pontos (todos os 4 datasets ja rodados) e faz o
    Wilcoxon pareado entre datasets."""
    pontos = {}
    with open(PONTOS_CACHE) as f:
        for l in f:
            n, a, b = l.strip().split(",")
            pontos[n] = (float(a), float(b))

    nomes = [n for n, _ in DATASETS if n in pontos]
    pr_auc_if = [pontos[n][0] for n in nomes]
    pr_auc_ae = [pontos[n][1] for n in nomes]

    print(f"\n{'=' * 70}\nWilcoxon pareado entre os {len(nomes)} datasets (PR-AUC)\n{'=' * 70}")
    resumo = wilcoxon_paired_datasets(pr_auc_if, pr_auc_ae, dataset_names=nomes)
    for nome, a, b in zip(nomes, pr_auc_if, pr_auc_ae):
        print(f"  {nome}: IF={a:.4f} | AE={b:.4f} | dif(AE-IF)={b - a:+.4f}")
    print(f"\nEstatistica W: {resumo['statistic']:.4f} | p-valor: {resumo['p_valor']:.4f}")
    print(f"Tamanho de efeito (rank-biserial pareado): {resumo['effect_size_rank_biserial']:+.4f}")
    print(f"\nAVISO: {resumo['aviso_poder_estatistico']}")

    append_result_to_jsonl(RESULTS_PATH, {
        "tipo": "wilcoxon_entre_datasets",
        "metodo_a": "isolation_forest",
        "metodo_b": "autoencoder",
        "metrica": "pr_auc",
        **resumo,
    })
    print(f"\nResultados salvos em {RESULTS_PATH}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "resumo":
        resumo_final()
    elif len(sys.argv) > 1:
        rodar_um(sys.argv[1])
    else:
        for nome, _ in DATASETS:
            rodar_um(nome)
        resumo_final()
