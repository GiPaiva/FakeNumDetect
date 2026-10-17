"""
run_sensibilidade_pesos.py

Analise de sensibilidade dos pesos do score unificado (TCC1, cap. 2,
secao 2.3.2.2): varia sistematicamente (w_if, w_ae, w_benford) num grid
no simplex (passo 0.1, 66 combinacoes por dataset) e mede o efeito em
precisao, recall e F1 no conjunto de teste.

Diferente do k-fold (run_kfold_comparacao.py), aqui usa-se o split
UNICO 60/20/20 de cada dataset (via `split_normal_anomaly`, ja aplicado
pelos loaders), e mais rapido (sem retreinar 10x) e adequado ao
objetivo: nao e uma comparacao estatistica entre metodos, e um mapa de
como o desempenho responde a mudancas nos pesos. Os rotulos de teste sao
usados so para MEDIR F1 em cada ponto do grid (nao para escolher pesos
"otimos" e usa-los como pesos finais do produto, isso seria leakage;
aqui o objetivo e caracterizar a superficie de resposta, nao otimizar).

Compara three referencias:
  - pesos iguais (1/3, 1/3, 1/3), baseline ingenuo
  - pesos calibrados por regressao logistica (media entre os folds do
    k-fold, ja calculada em run_kfold_comparacao.py)
  - o melhor ponto do grid (maximo F1 no teste), upper bound teorico,
    nao alcancavel na pratica sem ver o teste, mas serve pra saber o
    quanto a calibracao esta deixando na mesa.

Uso:
    python experiments/run_sensibilidade_pesos.py <nome_dataset>
"""

import os
import sys
import tempfile

import numpy as np
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fakenumdetect.preprocessamento.ModuleLoaderADBench import load_adbench
from fakenumdetect.preprocessamento.ModuleLoaderMacrOData import load_macrodata
from fakenumdetect.preprocessamento.ModuleLoaderFakeData import load_fakedata
from fakenumdetect.preprocessamento.ModuleLoaderJarFraud import load_jarfraud
from fakenumdetect.preprocessamento.ModuleDatasetBundle import split_train_for_pseudo_validation
from fakenumdetect.ml.ModuleIsolationForest import calibrate_isolation_forest, raw_suspicion_score
from fakenumdetect.ml.ModuleAutoencoder import calibrate_autoencoder, reconstruction_error
from fakenumdetect.estatisticas.ModuleBenford import benford_record_suspicion_score
from fakenumdetect.avaliacao.ModuleMetricas import evaluate, append_result_to_jsonl
from fakenumdetect.pontuacao.ModuleScoreUnificado import (
    normalize_isolation_forest,
    normalize_score_sigmoide,
    calibrar_k_sigmoide,
    unified_score_weighted,
)

HERE = os.path.dirname(__file__)
RESULTS_PATH = os.path.join(HERE, "..", "results", "results_sensibilidade_pesos.jsonl")

# mesmos hiperparametros reusados nos outros experimentos (IF: DEFAULT_IF_PARAMS;
# AE: results_autoencoder.jsonl)
CONFIGS = {
    "4_breastw": {
        "if_params": {"n_estimators": 100, "max_samples": "auto"},
        "ae_param_grid": {"hidden_cap": [8], "dropout": [0.0]},
        "ae_epochs": 100, "ae_patience": 10,
        "ae_sparsity_lambda": 0.01,  # Sparse AE, lambda de results_esparsidade_autoencoder.jsonl
    },
    "AcademicAnomaly": {
        "if_params": {"n_estimators": 100, "max_samples": "auto"},
        "ae_param_grid": {"hidden_cap": [16], "dropout": [0.0]},
        "ae_epochs": 100, "ae_patience": 10,
        "ae_sparsity_lambda": 0.03,  # Sparse AE, lambda de results_esparsidade_autoencoder.jsonl
    },
    "fakedata_real_experiment": {
        "if_params": {"n_estimators": 100, "max_samples": "auto"},
        "ae_param_grid": {"hidden_cap": [256], "dropout": [0.1]},
        "ae_epochs": 100, "ae_patience": 10,
        "ae_sparsity_lambda": 0.03,  # Sparse AE, lambda de results_esparsidade_autoencoder.jsonl
    },
    "jarfraud_full_experiment_clean": {
        "if_params": {"n_estimators": 100, "max_samples": "auto"},
        "ae_param_grid": {"hidden_cap": [32], "dropout": [0.1], "batch_size": [512]},
        "ae_epochs": 20, "ae_patience": 5,
        "ae_sparsity_lambda": 0.03,  # Sparse AE, lambda de results_esparsidade_autoencoder.jsonl
    },
}


KFOLD_RESULTS_PATH = os.path.join(HERE, "..", "results", "results_kfold_comparacao.jsonl")


def pesos_calibrados_medios(nome_dataset):
    """Media dos pesos calibrados entre os folds do k-fold, lida de
    results_kfold_comparacao.jsonl (antes eram numeros fixos copiados
    no codigo, o que ja tinha gerado divergencia com o k-fold). Exige
    que run_kfold_comparacao.py tenha sido rodado antes para o dataset."""
    import json
    pesos = []
    with open(KFOLD_RESULTS_PATH, encoding="utf-8") as f:
        for linha in f:
            d = json.loads(linha)
            if d.get("tipo") == "fold_individual" and d["dataset"] == nome_dataset:
                pesos.append(d["pesos_calibrados"])
    if not pesos:
        raise ValueError(f"Sem folds de {nome_dataset} em {KFOLD_RESULTS_PATH}; rode o k-fold antes.")
    return {m: float(np.mean([p[m] for p in pesos])) for m in pesos[0]}


# datasets sem validacao propria, usar pseudo-validacao fatiada do treino
DATASETS_SEM_VAL_PROPRIA = {"AcademicAnomaly", "fakedata_real_experiment"}


def _carregar_bundle(nome_dataset):
    if nome_dataset == "4_breastw":
        fixture = os.path.join(HERE, "..", "tests", "fixtures", "4_breastw.npz")
        return load_adbench(fixture)
    if nome_dataset == "AcademicAnomaly":
        fixture = os.path.join(HERE, "..", "tests", "fixtures", "AcademicAnomaly.npz")
        return load_macrodata(fixture)
    if nome_dataset == "fakedata_real_experiment":
        local_path = os.path.join(tempfile.gettempdir(), "fakedata_real_experiment.csv")
        return load_fakedata(local_path)
    if nome_dataset == "jarfraud_full_experiment_clean":
        local_path = os.path.join(tempfile.gettempdir(), "jarfraud_full_experiment_clean.csv")
        return load_jarfraud(local_path)
    raise ValueError(f"Dataset desconhecido: {nome_dataset}")


def _grid_simplex(passo=0.1):
    """Gera todas as combinacoes (w_if, w_ae, w_benford) >= 0 que somam 1,
    em multiplos de `passo`."""
    n = round(1.0 / passo)
    grid = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            k = n - i - j
            grid.append((i * passo, j * passo, k * passo))
    return grid


def rodar_dataset(nome_dataset, passo=0.1):
    config = CONFIGS[nome_dataset]
    bundle = _carregar_bundle(nome_dataset)

    if nome_dataset in DATASETS_SEM_VAL_PROPRIA:
        train_sub_idx, pseudo_val_idx = split_train_for_pseudo_validation(
            len(bundle.X_train), val_fraction=0.2, random_state=42
        )
        X_train_full = bundle.X_train[train_sub_idx]
        X_val_full = bundle.X_train[pseudo_val_idx]
    else:
        X_train_full, X_val_full = bundle.X_train, bundle.X_val

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train_full)
    X_val_s = scaler.transform(X_val_full)
    X_test_s = scaler.transform(bundle.X_test)

    print(f"Dataset: {nome_dataset} | n_test={len(bundle.y_test)} "
          f"(anomalias={(bundle.y_test == 1).sum()})")

    if_calib = calibrate_isolation_forest(X_train_full, X_val_full, param_grid={
        k: [v] for k, v in config["if_params"].items()
    })
    if_model = if_calib["model"]
    ae_calib = calibrate_autoencoder(
        X_train_s, X_val_s, param_grid=config["ae_param_grid"],
        epochs=config["ae_epochs"], patience=config["ae_patience"],
        sparsity_lambda=config["ae_sparsity_lambda"],
    )
    ae_model = ae_calib["model"]

    # --- normalizacao (mesma logica do k-fold, agora no split unico) ---
    if_val_scores = raw_suspicion_score(if_model, X_val_full)
    if_test_scores = raw_suspicion_score(if_model, bundle.X_test)
    if_val_n = normalize_isolation_forest(if_val_scores)
    if_test_n = normalize_isolation_forest(if_test_scores)

    ae_train_errors = reconstruction_error(ae_model, X_train_s)
    ae_val_errors = reconstruction_error(ae_model, X_val_s)
    ae_test_errors = reconstruction_error(ae_model, X_test_s)
    ae_ref = float(ae_train_errors.mean())
    k_ae = calibrar_k_sigmoide(ae_val_errors, score_ref=ae_ref)
    ae_val_n = normalize_score_sigmoide(ae_val_errors, ae_ref, k_ae)
    ae_test_n = normalize_score_sigmoide(ae_test_errors, ae_ref, k_ae)

    benford_train_scores = benford_record_suspicion_score(X_train_full)
    benford_val_scores = benford_record_suspicion_score(X_val_full)
    benford_test_scores = benford_record_suspicion_score(bundle.X_test)
    benford_ref = float(benford_train_scores.mean())
    k_benford = calibrar_k_sigmoide(benford_val_scores, score_ref=benford_ref)
    benford_val_n = normalize_score_sigmoide(benford_val_scores, benford_ref, k_benford)
    benford_test_n = normalize_score_sigmoide(benford_test_scores, benford_ref, k_benford)

    # --- grid de pesos ---
    grid = _grid_simplex(passo)
    print(f"Grid: {len(grid)} combinacoes de pesos (passo={passo})\n")

    resultados_grid = []
    for w_if, w_ae, w_benford in grid:
        pesos = [w_if, w_ae, w_benford]
        if sum(pesos) == 0:
            continue
        val_combined = unified_score_weighted([if_val_n, ae_val_n, benford_val_n], weights=pesos)
        threshold = float(np.percentile(val_combined, 95))
        test_combined = unified_score_weighted([if_test_n, ae_test_n, benford_test_n], weights=pesos)
        m = evaluate(bundle.y_test, test_combined, threshold=threshold)
        resultados_grid.append({
            "w_isolation_forest": w_if, "w_autoencoder": w_ae, "w_benford": w_benford,
            "precision": m["precision"], "recall": m["recall"], "f1": m["f1"], "pr_auc": m["pr_auc"],
        })

    melhor = max(resultados_grid, key=lambda r: r["f1"])
    pior = min(resultados_grid, key=lambda r: r["f1"])
    f1_valores = [r["f1"] for r in resultados_grid]

    # --- referencias: pesos iguais e pesos calibrados (media dos folds) ---
    pesos_iguais = [1 / 3, 1 / 3, 1 / 3]
    val_igual = unified_score_weighted([if_val_n, ae_val_n, benford_val_n], weights=pesos_iguais)
    thr_igual = float(np.percentile(val_igual, 95))
    test_igual = unified_score_weighted([if_test_n, ae_test_n, benford_test_n], weights=pesos_iguais)
    m_igual = evaluate(bundle.y_test, test_igual, threshold=thr_igual)

    pc = pesos_calibrados_medios(nome_dataset)
    pesos_calib = [pc["isolation_forest"], pc["autoencoder"], pc["benford"]]
    val_calib = unified_score_weighted([if_val_n, ae_val_n, benford_val_n], weights=pesos_calib)
    thr_calib = float(np.percentile(val_calib, 95))
    test_calib = unified_score_weighted([if_test_n, ae_test_n, benford_test_n], weights=pesos_calib)
    m_calib = evaluate(bundle.y_test, test_calib, threshold=thr_calib)

    print(f"F1 no grid: min={min(f1_valores):.4f} | max={max(f1_valores):.4f} | "
          f"media={np.mean(f1_valores):.4f} | desvio={np.std(f1_valores):.4f}")
    print(f"\nMelhor ponto do grid: pesos=(IF={melhor['w_isolation_forest']:.1f}, "
          f"AE={melhor['w_autoencoder']:.1f}, Benford={melhor['w_benford']:.1f}) -> "
          f"F1={melhor['f1']:.4f} (P={melhor['precision']:.4f}, R={melhor['recall']:.4f})")
    print(f"Pior ponto do grid:   pesos=(IF={pior['w_isolation_forest']:.1f}, "
          f"AE={pior['w_autoencoder']:.1f}, Benford={pior['w_benford']:.1f}) -> "
          f"F1={pior['f1']:.4f}")
    print(f"\nPesos IGUAIS (1/3,1/3,1/3):        F1={m_igual['f1']:.4f} "
          f"(P={m_igual['precision']:.4f}, R={m_igual['recall']:.4f})")
    print(f"Pesos CALIBRADOS (media k-fold):   F1={m_calib['f1']:.4f} "
          f"(P={m_calib['precision']:.4f}, R={m_calib['recall']:.4f})")
    print(f"Distancia do calibrado ao otimo do grid: {melhor['f1'] - m_calib['f1']:+.4f} F1")

    append_result_to_jsonl(RESULTS_PATH, {
        "tipo": "sensibilidade_pesos",
        "dataset": nome_dataset,
        "passo_grid": passo,
        "n_combinacoes": len(resultados_grid),
        "f1_grid_min": min(f1_valores),
        "f1_grid_max": max(f1_valores),
        "f1_grid_media": float(np.mean(f1_valores)),
        "f1_grid_desvio": float(np.std(f1_valores)),
        "melhor_ponto": melhor,
        "pior_ponto": pior,
        "pesos_iguais_f1": m_igual["f1"],
        "pesos_iguais_precision": m_igual["precision"],
        "pesos_iguais_recall": m_igual["recall"],
        "pesos_calibrados_f1": m_calib["f1"],
        "pesos_calibrados_precision": m_calib["precision"],
        "pesos_calibrados_recall": m_calib["recall"],
        "distancia_calibrado_ao_otimo_grid": melhor["f1"] - m_calib["f1"],
        "grid_completo": resultados_grid,
    })
    print(f"\nResultados salvos em {RESULTS_PATH}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    rodar_dataset(sys.argv[1])
