"""
run_baselines.py

Referencias para ler os resultados do estudo principal
(run_kfold_comparacao.py), nos MESMOS folds (semente 42), com o limiar no
percentil 95 da validacao de cada fold, como nas tecnicas do estudo:

  - aleatorio: notas sorteadas, sem relacao com o registro; o PR-AUC
    esperado e a prevalencia do teste, e o F1 e o de sinalizar ~5% ao acaso;
  - z-score: a regra mais simples possivel, o maior |z| do registro entre
    as colunas, com media e desvio-padrao do treino;
  - PyOD (Zhao, Nasrullah e Li, 2019): IForest e AutoEncoder com os
    parametros padrao da biblioteca, como implementacao externa de
    referencia. O IForest do PyOD usa por dentro o Isolation Forest do
    scikit-learn, entao essa comparacao funciona mais como conferencia; a
    do autoencoder compara arquiteturas e treinos diferentes.

Divisao temporal no JarFraud (`temporal`): Bao et al. (2020) treinam com
anos anteriores e testam em anos posteriores, com intervalo de dois anos.
Aqui, uma janela so (simplificacao declarada; o artigo retreina ano a
ano): treino e validacao com os registros sem fraude de 1990 a 2001 (80/20),
teste com todos os registros de 2003 a 2008. Mesmas tecnicas e
hiperparametros do estudo principal, mais os baselines.

Expectativa registrada antes de rodar: o aleatorio fica no PR-AUC da
prevalencia; o z-score fica perto do Isolation Forest no 4_breastw (dados
com anomalias grosseiras) e abaixo dele nas demais bases; o IForest do PyOD
fica muito perto do nosso; na divisao temporal do JarFraud, PR-AUC proximo
da prevalencia, como na divisao aleatoria.

Uso:
    python experiments/run_baselines.py <base>          # aleatorio, z-score, IForest do PyOD
    python experiments/run_baselines.py pyod_ae <base>  # AutoEncoder do PyOD
    python experiments/run_baselines.py temporal        # JarFraud com divisao temporal
    python experiments/run_baselines.py resumo
    bases: 4_breastw, AcademicAnomaly, fakedata_real_experiment, jarfraud_full_experiment_clean
"""

import json
import os
import sys

import numpy as np
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from fakenumdetect.avaliacao.ModuleMetricas import evaluate, append_result_to_jsonl
from fakenumdetect.preprocessamento.ModuleDatasetBundle import (
    generate_kfold_semi_supervised,
    split_train_for_pseudo_validation,
)
from fakenumdetect.ml.ModuleIsolationForest import calibrate_isolation_forest, raw_suspicion_score
from fakenumdetect.ml.ModuleAutoencoder import calibrate_autoencoder, reconstruction_error, determine_threshold_mad
from fakenumdetect.estatisticas.ModuleBenford import benford_record_suspicion_score
from fakenumdetect.pontuacao.ModuleScoreUnificado import (
    normalize_isolation_forest,
    normalize_score_sigmoide,
    calibrar_k_sigmoide,
    unified_score_average,
)
from run_kfold_comparacao import CONFIGS, RESULTS_PATH as KFOLD_PATH, _carregar_bundle

RESULTS_PATH = os.path.join(HERE, "..", "results", "results_baselines.jsonl")
BASES = list(CONFIGS)
METRICAS = ("f1", "pr_auc", "specificity", "fpr", "prevalence")
ANOS_TREINO, ANOS_TESTE = (1990, 2001), (2003, 2008)


def zscore_score(X_train, X):
    """Maior |z| do registro entre as colunas (media e desvio do treino)."""
    media = X_train.mean(axis=0)
    desvio = X_train.std(axis=0)
    desvio[desvio == 0] = 1.0
    return np.max(np.abs((X - media) / desvio), axis=1)


def avaliar_p95(score_val, score_test, y_test):
    """Limiar no percentil 95 da validacao, como no estudo principal."""
    m = evaluate(y_test, score_test, threshold=float(np.percentile(score_val, 95)))
    return {k: m[k] for k in METRICAS}


def _pyod_iforest(X_train, X_val, X_test):
    from pyod.models.iforest import IForest
    modelo = IForest(random_state=42).fit(X_train)
    return modelo.decision_function(X_val), modelo.decision_function(X_test)


def _pyod_ae(X_train, X_val, X_test):
    from pyod.models.auto_encoder import AutoEncoder
    # padroes do PyOD, exceto: verbose=0 (sem barra de progresso) e lote de no maximo o
    # tamanho do treino; o PyOD descarta o ultimo lote incompleto (drop_last), e com 16
    # registros de treino (FakeData) e lote de 32 nenhum lote sobraria
    modelo = AutoEncoder(random_state=42, verbose=0, batch_size=min(32, len(X_train))).fit(X_train)
    return modelo.decision_function(X_val), modelo.decision_function(X_test)


def _folds(nome):
    bundle = _carregar_bundle(nome)
    folds = generate_kfold_semi_supervised(bundle.y, n_splits=CONFIGS[nome]["n_splits"], random_state=42,
                                           incluir_calibracao=True)
    return bundle.X, bundle.y, folds


def rodar_base(nome, metodos):
    X, y, folds = _folds(nome)
    for f in folds:
        X_tr, X_va, X_te = X[f["train_idx"]], X[f["val_idx"]], X[f["test_idx"]]
        y_te = y[f["test_idx"]]
        linha = {"tipo": "fold", "dataset": nome, "fold": f["fold"], "semente": 42,
                 "n_test": int(len(y_te)), "n_validacao": int(len(X_va))}
        for metodo in metodos:
            if metodo == "aleatorio":
                rng = np.random.default_rng(1000 + f["fold"])
                linha[metodo] = avaliar_p95(rng.random(len(X_va)), rng.random(len(X_te)), y_te)
            elif metodo == "zscore":
                linha[metodo] = avaliar_p95(zscore_score(X_tr, X_va), zscore_score(X_tr, X_te), y_te)
            elif metodo == "pyod_iforest":
                linha[metodo] = avaliar_p95(*_pyod_iforest(X_tr, X_va, X_te), y_te)
            elif metodo == "pyod_autoencoder":
                linha[metodo] = avaliar_p95(*_pyod_ae(X_tr, X_va, X_te), y_te)
        print(f"{nome} fold {f['fold']}: " + " | ".join(
            f"{m} F1 {linha[m]['f1']:.3f} PR-AUC {linha[m]['pr_auc']:.3f}" for m in metodos))
        append_result_to_jsonl(RESULTS_PATH, linha)


def rodar_temporal():
    nome = "jarfraud_full_experiment_clean"
    config = CONFIGS[nome]
    bundle = _carregar_bundle(nome)
    X, y = bundle.X, bundle.y
    ano = np.array([r["fyear"] for r in bundle.raw_records])
    pool = np.where((ano >= ANOS_TREINO[0]) & (ano <= ANOS_TREINO[1]) & (y == 0))[0]
    teste = np.where((ano >= ANOS_TESTE[0]) & (ano <= ANOS_TESTE[1]))[0]
    tr_local, va_local = split_train_for_pseudo_validation(len(pool), val_fraction=0.2, random_state=42)
    X_tr, X_va, X_te, y_te = X[pool[tr_local]], X[pool[va_local]], X[teste], y[teste]
    print(f"Temporal: treino {len(X_tr)} | validacao {len(X_va)} | teste {len(X_te)} "
          f"({int(y_te.sum())} fraudes, prevalencia {y_te.mean():.4f})")

    res = {}
    # Isolation Forest (valores do artigo original)
    if_model = calibrate_isolation_forest(X_tr, X_va, random_state=42)["model"]
    if_va, if_te = raw_suspicion_score(if_model, X_va), raw_suspicion_score(if_model, X_te)
    res["isolation_forest"] = avaliar_p95(if_va, if_te, y_te)
    # Autoencoder (arquitetura e lambda do estudo principal, limiar MAD)
    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_va_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_va), scaler.transform(X_te)
    ae = calibrate_autoencoder(X_tr_s, X_va_s, param_grid=config["ae_param_grid"], epochs=config["ae_epochs"],
                               patience=config["ae_patience"], sparsity_lambda=config["ae_sparsity_lambda"],
                               random_state=42)["model"]
    ae_tr, ae_va, ae_te = (reconstruction_error(ae, Z) for Z in (X_tr_s, X_va_s, X_te_s))
    m = evaluate(y_te, ae_te, threshold=determine_threshold_mad(ae, X_va_s, k=3.0))
    res["autoencoder"] = {k: m[k] for k in METRICAS}
    # Benford por registro
    b_tr, b_va, b_te = (benford_record_suspicion_score(Z) for Z in (X_tr, X_va, X_te))
    res["benford"] = avaliar_p95(b_va, b_te, y_te)
    # Score unificado, media simples (a ponderada exige uma fatia rotulada de calibracao)
    k_ae = calibrar_k_sigmoide(ae_va, score_ref=float(ae_tr.mean()))
    k_b = calibrar_k_sigmoide(b_va, score_ref=float(b_tr.mean()))

    def _media(if_s, ae_s, b_s):
        return unified_score_average([normalize_isolation_forest(if_s),
                                      normalize_score_sigmoide(ae_s, float(ae_tr.mean()), k_ae),
                                      normalize_score_sigmoide(b_s, float(b_tr.mean()), k_b)])

    res["unificado_media"] = avaliar_p95(_media(if_va, ae_va, b_va), _media(if_te, ae_te, b_te), y_te)
    res["zscore"] = avaliar_p95(zscore_score(X_tr, X_va), zscore_score(X_tr, X_te), y_te)
    rng = np.random.default_rng(1000)
    res["aleatorio"] = avaliar_p95(rng.random(len(X_va)), rng.random(len(X_te)), y_te)

    for metodo, r in res.items():
        print(f"  {metodo:18s} F1 {r['f1']:.4f} PR-AUC {r['pr_auc']:.4f} especificidade {r['specificity']:.3f}")
    append_result_to_jsonl(RESULTS_PATH, {"tipo": "temporal", "dataset": nome, "anos_treino": list(ANOS_TREINO),
                                          "anos_teste": list(ANOS_TESTE), "n_treino": int(len(X_tr)),
                                          "n_validacao": int(len(X_va)), "n_test": int(len(X_te)),
                                          "n_fraudes_teste": int(y_te.sum()), "metodos": res})


def resumo():
    """Medias entre os folds dos baselines e das tecnicas do estudo
    principal (results_kfold_comparacao.jsonl), lado a lado."""
    with open(RESULTS_PATH, encoding="utf-8") as fh:
        linhas = [json.loads(l) for l in fh]
    with open(KFOLD_PATH, encoding="utf-8") as fh:
        kfold = [json.loads(l) for l in fh]
    saida = {}
    for nome in BASES:
        por_fold = {}
        for d in linhas:  # vale a ultima execucao de cada fold e metodo
            if d.get("tipo") == "fold" and d["dataset"] == nome:
                por_fold.setdefault(d["fold"], {}).update({k: v for k, v in d.items() if isinstance(v, dict)})
        estudo = {d["fold"]: d for d in kfold if d.get("tipo") == "fold_individual" and d["dataset"] == nome}
        if not por_fold or not estudo:
            continue
        tabela = {}
        for metodo in ("isolation_forest", "autoencoder", "benford", "unificado_media", "unificado_ponderado"):
            tabela[metodo] = {m: float(np.mean([estudo[k][f"{c}_{metodo}"] for k in estudo]))
                              for m, c in (("f1", "f1"), ("pr_auc", "pr_auc"), ("specificity", "especificidade"))}
        for metodo in sorted({m for v in por_fold.values() for m in v}):
            folds_m = [v[metodo] for v in por_fold.values() if metodo in v]
            tabela[metodo] = {m: float(np.mean([r[m] for r in folds_m])) for m in METRICAS}
        prevalencia = float(np.mean([d["prevalencia_teste"] for d in estudo.values()]))
        saida[nome] = {"prevalencia_teste": prevalencia, "metodos": tabela}
        print(f"\n{nome} (prevalencia do teste {prevalencia:.3f})")
        for metodo, r in tabela.items():
            print(f"  {metodo:20s} F1 {r['f1']:.3f} | PR-AUC {r['pr_auc']:.3f} | especificidade {r['specificity']:.3f}")
    append_result_to_jsonl(RESULTS_PATH, {"tipo": "resumo", "bases": saida})


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    if sys.argv[1] == "resumo":
        resumo()
    elif sys.argv[1] == "temporal":
        rodar_temporal()
    elif sys.argv[1] == "pyod_ae":
        rodar_base(sys.argv[2], ["pyod_autoencoder"])
    else:
        rodar_base(sys.argv[1], ["aleatorio", "zscore", "pyod_iforest"])
