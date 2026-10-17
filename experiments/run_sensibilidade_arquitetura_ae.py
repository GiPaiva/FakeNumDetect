"""
run_sensibilidade_arquitetura_ae.py

Diagnostico do criterio de escolha da arquitetura do autoencoder
(calibrate_autoencoder: menor perda de reconstrucao na validacao). Como o
treino e a validacao so tem registros normais, nenhum criterio sem rotulos
mede a deteccao, e a menor perda tende a premiar redes maiores, que tambem
reconstroem bem as anomalias. Este script NAO muda a escolha: mede quanto
ela custa.

Protocolo: os mesmos folds do estudo principal (run_kfold_comparacao.py,
semente 42), a grade de arquitetura original de cada base
(run_autoencoder_<base>.py) e o lambda de esparsidade, as epocas e a
paciencia do estudo principal. Em cada fold, cada arquitetura da grade e
treinada; grava-se a perda de validacao (o criterio) e o PR-AUC e o F1 de
teste (limiar MAD, k = 3, na validacao). Os rotulos do teste so entram na
avaliacao, nunca na escolha.

Resumo por base: arquitetura que o criterio escolheria em cada fold, o
PR-AUC dela, o maior PR-AUC da grade no mesmo fold (referencia
inalcancavel sem rotulos) e a diferenca entre os dois.

Expectativa registrada antes de rodar: a menor perda fica, na maioria dos
folds, nas redes maiores; a diferenca de PR-AUC para a melhor arquitetura
e pequena (< 0,02) no breastw e no AcademicAnomaly, e maior no FakeData,
onde a rede escolhida e grande para cerca de 40 registros de treino.

Uso:
    python experiments/run_sensibilidade_arquitetura_ae.py <base>
    bases: 4_breastw, AcademicAnomaly, fakedata_real_experiment,
           jarfraud_full_experiment_clean
    python experiments/run_sensibilidade_arquitetura_ae.py resumo
"""

import itertools
import json
import os
import sys

import numpy as np
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from fakenumdetect.preprocessamento.ModuleDatasetBundle import generate_kfold_semi_supervised
from fakenumdetect.ml.ModuleAutoencoder import calibrate_autoencoder, reconstruction_error, determine_threshold_mad
from fakenumdetect.avaliacao.ModuleMetricas import evaluate, append_result_to_jsonl
from run_kfold_comparacao import CONFIGS, _carregar_bundle

RESULTS_PATH = os.path.join(HERE, "..", "results", "results_sensibilidade_arquitetura_ae.jsonl")

# grades originais de arquitetura (run_autoencoder_<base>.py)
GRADES = {
    "4_breastw": {"hidden_cap": [8, 16, 32], "dropout": [0.0, 0.1]},
    "AcademicAnomaly": {"hidden_cap": [16, 32, 64], "dropout": [0.0, 0.1]},
    "fakedata_real_experiment": {"hidden_cap": [64, 128, 256], "dropout": [0.1, 0.2]},
    "jarfraud_full_experiment_clean": {"hidden_cap": [32, 64], "dropout": [0.1], "batch_size": [512]},
}


def _rotulo(params):
    return ",".join(f"{k}={v}" for k, v in params.items())


def rodar_base(nome):
    config, grade = CONFIGS[nome], GRADES[nome]
    bundle = _carregar_bundle(nome)
    X, y = bundle.X, bundle.y
    folds = generate_kfold_semi_supervised(y, n_splits=config["n_splits"], random_state=42,
                                           incluir_calibracao=True)
    combos = [dict(zip(grade, v)) for v in itertools.product(*grade.values())]
    print(f"{nome}: {len(folds)} folds x {len(combos)} arquiteturas")

    for f in folds:
        X_train, X_val, X_test = X[f["train_idx"]], X[f["val_idx"]], X[f["test_idx"]]
        y_test = y[f["test_idx"]]
        scaler = StandardScaler().fit(X_train)
        X_train_s, X_val_s, X_test_s = (scaler.transform(Z) for Z in (X_train, X_val, X_test))
        for params in combos:
            calib = calibrate_autoencoder(X_train_s, X_val_s, param_grid={k: [v] for k, v in params.items()},
                                          epochs=config["ae_epochs"], patience=config["ae_patience"],
                                          sparsity_lambda=config["ae_sparsity_lambda"], random_state=42)
            modelo = calib["model"]
            limiar = determine_threshold_mad(modelo, X_val_s, k=3.0)
            m = evaluate(y_test, reconstruction_error(modelo, X_test_s), threshold=limiar)
            print(f"  fold {f['fold']} {_rotulo(params):40s} perda_val {calib['val_loss']:.5f} "
                  f"PR-AUC {m['pr_auc']:.4f} F1 {m['f1']:.4f}")
            append_result_to_jsonl(RESULTS_PATH, {
                "tipo": "fold", "dataset": nome, "fold": f["fold"], "semente": 42,
                "arquitetura": params, "sparsity_lambda": config["ae_sparsity_lambda"],
                "perda_validacao": float(calib["val_loss"]),
                "pr_auc": m["pr_auc"], "f1": m["f1"],
            })


def _ultimas_execucoes(linhas):
    """Fica com a ultima linha de cada (base, fold, arquitetura)."""
    por = {}
    for d in linhas:
        por[(d["dataset"], d["fold"], _rotulo(d["arquitetura"]))] = d
    return list(por.values())


def resumo():
    with open(RESULTS_PATH, encoding="utf-8") as fh:
        linhas = _ultimas_execucoes([d for d in map(json.loads, fh) if d["tipo"] == "fold"])

    for nome in GRADES:
        da_base = [d for d in linhas if d["dataset"] == nome]
        if not da_base:
            continue
        arqs = sorted({_rotulo(d["arquitetura"]) for d in da_base})
        por_arq = {a: {"perda_validacao": float(np.mean([d["perda_validacao"] for d in da_base
                                                          if _rotulo(d["arquitetura"]) == a])),
                       "pr_auc": float(np.mean([d["pr_auc"] for d in da_base if _rotulo(d["arquitetura"]) == a])),
                       "f1": float(np.mean([d["f1"] for d in da_base if _rotulo(d["arquitetura"]) == a]))}
                   for a in arqs}

        escolhida, melhor, perda, escolhas = [], [], [], {}
        for fold in sorted({d["fold"] for d in da_base}):
            grupo = [d for d in da_base if d["fold"] == fold]
            criterio = min(grupo, key=lambda d: d["perda_validacao"])
            escolhas[_rotulo(criterio["arquitetura"])] = escolhas.get(_rotulo(criterio["arquitetura"]), 0) + 1
            escolhida.append(criterio["pr_auc"])
            melhor.append(max(d["pr_auc"] for d in grupo))
            perda.append(melhor[-1] - escolhida[-1])

        res = {"tipo": "resumo", "dataset": nome, "n_folds": len(escolhida), "por_arquitetura": por_arq,
               "escolhas_do_criterio": escolhas,
               "pr_auc_escolhida_media": float(np.mean(escolhida)),
               "pr_auc_melhor_da_grade_media": float(np.mean(melhor)),
               "diferenca_media": float(np.mean(perda)), "diferenca_maxima": float(np.max(perda)),
               "amplitude_pr_auc_entre_arquiteturas": float(max(v["pr_auc"] for v in por_arq.values())
                                                            - min(v["pr_auc"] for v in por_arq.values()))}
        print(f"\n{nome}: criterio escolheu {escolhas}")
        for a, v in por_arq.items():
            print(f"  {a:40s} perda_val {v['perda_validacao']:.5f} PR-AUC {v['pr_auc']:.4f} F1 {v['f1']:.4f}")
        print(f"  PR-AUC escolhida {res['pr_auc_escolhida_media']:.4f} | melhor da grade "
              f"{res['pr_auc_melhor_da_grade_media']:.4f} | diferenca media {res['diferenca_media']:.4f} "
              f"(maxima {res['diferenca_maxima']:.4f})")
        append_result_to_jsonl(RESULTS_PATH, res)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    resumo() if sys.argv[1] == "resumo" else rodar_base(sys.argv[1])
