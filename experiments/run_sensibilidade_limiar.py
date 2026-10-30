"""
run_sensibilidade_limiar.py

Analise de sensibilidade do LIMIAR de classificacao do score unificado
(TCC1, secao 3.1.5): varia o corte de decisao sobre o score unificado
ponderado (0-100) e mede o efeito em precisao/recall/F1, comparando
explicitamente suspeita > 70 vs. > 80 (os dois pontos citados no TCC1),
alem de uma varredura mais fina (10 a 95, passo 5) para caracterizar a
curva completa, nao so os dois pontos.

Reusa a infraestrutura de `run_sensibilidade_pesos.py` (mesmo split
unico por dataset, mesmos hiperparametros reusados, mesma normalizacao)
para nao duplicar logica, so troca o que varia: aqui e o LIMIAR sobre
o score PONDERADO (pesos calibrados, media dos folds do k-fold), nao os
pesos.

Diferente do threshold usado no resto do projeto (percentil-95 da
validacao, que se adapta a cada dataset), aqui os limiares sao valores
ABSOLUTOS fixos na escala 0-100, e exatamente o que o TCC1 pede:
avaliar robustez a "definicoes operacionais" fixas de anomalia (ex.: um
analista que decide, por politica, marcar como suspeito tudo acima de
70 pontos, independente do dataset).

Uso:
    python experiments/run_sensibilidade_limiar.py <nome_dataset>
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sklearn.preprocessing import StandardScaler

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
from run_sensibilidade_pesos import (
    CONFIGS,
    DATASETS_SEM_VAL_PROPRIA,
    pesos_calibrados_medios,
    _carregar_bundle,
)
from fakenumdetect.preprocessamento.ModuleDatasetBundle import split_train_for_pseudo_validation

HERE = os.path.dirname(__file__)
RESULTS_PATH = os.path.join(HERE, "..", "results", "results_sensibilidade_limiar.jsonl")

LIMIARES_VARREDURA = list(range(10, 100, 5))  # 10, 15, ..., 95
LIMIARES_TCC1 = [70, 80]  # os dois pontos citados explicitamente no TCC1


def rodar_dataset(nome_dataset):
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

    if_test_n = normalize_isolation_forest(raw_suspicion_score(if_model, bundle.X_test))

    ae_train_errors = reconstruction_error(ae_model, X_train_s)
    ae_val_errors = reconstruction_error(ae_model, X_val_s)
    ae_test_errors = reconstruction_error(ae_model, X_test_s)
    ae_ref = float(ae_train_errors.mean())
    k_ae = calibrar_k_sigmoide(ae_val_errors, score_ref=ae_ref)
    ae_test_n = normalize_score_sigmoide(ae_test_errors, ae_ref, k_ae)

    benford_train_scores = benford_record_suspicion_score(X_train_full)
    benford_val_scores = benford_record_suspicion_score(X_val_full)
    benford_test_scores = benford_record_suspicion_score(bundle.X_test)
    benford_ref = float(benford_train_scores.mean())
    k_benford = calibrar_k_sigmoide(benford_val_scores, score_ref=benford_ref)
    benford_test_n = normalize_score_sigmoide(benford_test_scores, benford_ref, k_benford)

    pc = pesos_calibrados_medios(nome_dataset)
    pesos = [pc["isolation_forest"], pc["autoencoder"], pc["benford"]]
    score_ponderado_test = unified_score_weighted([if_test_n, ae_test_n, benford_test_n], weights=pesos)

    print(f"Score unificado ponderado no teste: min={score_ponderado_test.min():.1f} "
          f"max={score_ponderado_test.max():.1f} media={score_ponderado_test.mean():.1f}\n")

    varredura = []
    for limiar in LIMIARES_VARREDURA:
        m = evaluate(bundle.y_test, score_ponderado_test, threshold=float(limiar))
        varredura.append({"limiar": limiar, "precision": m["precision"], "recall": m["recall"], "f1": m["f1"]})
        marca = "  <-- TCC1" if limiar in LIMIARES_TCC1 else ""
        print(f"limiar>{limiar:>3}: P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f}{marca}")

    m70 = next(r for r in varredura if r["limiar"] == 70)
    m80 = next(r for r in varredura if r["limiar"] == 80)

    print(f"\n{'=' * 70}\nComparacao TCC1: suspeita > 70 vs. > 80\n{'=' * 70}")
    print(f">70: P={m70['precision']:.4f} R={m70['recall']:.4f} F1={m70['f1']:.4f}")
    print(f">80: P={m80['precision']:.4f} R={m80['recall']:.4f} F1={m80['f1']:.4f}")
    print(f"Efeito de subir o limiar (>70 -> >80): "
          f"dP={m80['precision'] - m70['precision']:+.4f}  "
          f"dR={m80['recall'] - m70['recall']:+.4f}  "
          f"dF1={m80['f1'] - m70['f1']:+.4f}")

    f1_varredura = [r["f1"] for r in varredura]
    melhor = max(varredura, key=lambda r: r["f1"])
    print(f"\nMelhor limiar da varredura: >{melhor['limiar']} -> F1={melhor['f1']:.4f}")
    print(f"F1 na varredura: min={min(f1_varredura):.4f} max={max(f1_varredura):.4f} "
          f"desvio={np.std(f1_varredura):.4f} (quanto maior o desvio, mais sensivel ao limiar)")

    append_result_to_jsonl(RESULTS_PATH, {
        "tipo": "sensibilidade_limiar",
        "dataset": nome_dataset,
        "varredura": varredura,
        "limiar_70": m70,
        "limiar_80": m80,
        "efeito_70_para_80": {
            "delta_precision": m80["precision"] - m70["precision"],
            "delta_recall": m80["recall"] - m70["recall"],
            "delta_f1": m80["f1"] - m70["f1"],
        },
        "melhor_limiar_varredura": melhor,
        "f1_varredura_desvio": float(np.std(f1_varredura)),
        "pesos_usados": pc,
    })
    print(f"\nResultados salvos em {RESULTS_PATH}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    rodar_dataset(sys.argv[1])
