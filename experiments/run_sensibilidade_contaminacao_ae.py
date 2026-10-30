"""
run_sensibilidade_contaminacao_ae.py

Sensibilidade do Sparse Autoencoder a contaminacao do treino (TCC1,
limitacoes e secao 3.1): o AE deve ser treinado so com dados genuinos,
mas na pratica o "genuino" pode conter alguns registros fabricados.
Mede quanto o desempenho cai quando o treino recebe 0%, 5%, 10% e 20%
de anomalias REAIS. Criterio do TCC1: queda de F1 maior que 10% com
apenas 5% de contaminacao aciona estrategias de mitigacao.

Desenho anti-vazamento:
  - as anomalias do teste do split unico sao divididas 50/50, a cada
    repeticao: `pool_contaminacao` (fonte dos registros injetados no
    treino) e `pool_teste` (NUNCA entra em treino nenhum);
  - o teste fixo de cada repeticao e: inliers de teste + pool_teste,
    o MESMO em todos os niveis de contaminacao;
  - so o TREINO e contaminado; a validacao (early stopping e limiar por
    mediana + 3 MAD) continua genuina, para isolar o efeito sobre o
    aprendizado do modelo (decisao declarada).
Contaminacao de p% = anomalias sao p% do treino contaminado
(n_injetado = p/(1-p) * n_treino), limitado ao tamanho do pool.

Mesmo split, arquitetura e lambda dos demais experimentos (CONFIGS de
run_sensibilidade_pesos.py). 5 repeticoes com sorteios diferentes.

Uso:
    python experiments/run_sensibilidade_contaminacao_ae.py <nome_dataset>
"""

import os
import sys

import numpy as np
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from run_sensibilidade_pesos import CONFIGS, DATASETS_SEM_VAL_PROPRIA, _carregar_bundle
from fakenumdetect.preprocessamento.ModuleDatasetBundle import split_train_for_pseudo_validation
from fakenumdetect.ml.ModuleAutoencoder import calibrate_autoencoder, reconstruction_error, determine_threshold_mad
from fakenumdetect.avaliacao.ModuleMetricas import evaluate, append_result_to_jsonl

RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "results_sensibilidade_contaminacao_ae.jsonl")
NIVEIS = [0.0, 0.05, 0.10, 0.20]
N_REPETICOES = 5
LIMIAR_MITIGACAO = 0.10  # TCC1: queda > 10% com 5% de contaminacao


def _ae_unico(X_tr_s, X_val_s, X_te_s, config):
    """Estrategia original: um Sparse AE, limiar mediana + 3 MAD na validacao.
    Retorna (score para o F1, limiar do F1, score continuo para o PR-AUC)."""
    modelo = calibrate_autoencoder(X_tr_s, X_val_s, param_grid=config["ae_param_grid"],
                                   epochs=config["ae_epochs"], patience=config["ae_patience"],
                                   sparsity_lambda=config["ae_sparsity_lambda"])["model"]
    erro = reconstruction_error(modelo, X_te_s)
    return erro, determine_threshold_mad(modelo, X_val_s, k=3.0), erro


def avaliar_contaminacao(nome_dataset, treinar_e_pontuar=_ae_unico, config=None, rotulo=""):
    """Laco de injecao compartilhado com run_mitigacao_contaminacao_ae.py:
    mesmos pools, sementes e niveis para qualquer estrategia. Devolve o
    resumo por nivel e os metadados, sem gravar nada."""
    config = config or CONFIGS[nome_dataset]
    bundle = _carregar_bundle(nome_dataset)
    if nome_dataset in DATASETS_SEM_VAL_PROPRIA:
        tr, va = split_train_for_pseudo_validation(len(bundle.X_train), val_fraction=0.2, random_state=42)
        X_train, X_val = bundle.X_train[tr], bundle.X_train[va]
    else:
        X_train, X_val = bundle.X_train, bundle.X_val
    X_test, y_test = bundle.X_test, bundle.y_test
    anom = np.where(y_test == 1)[0]
    inl = np.where(y_test == 0)[0]
    print(f"{nome_dataset}: treino genuino={len(X_train)} | val={len(X_val)} | "
          f"teste: {len(inl)} inliers + {len(anom)} anomalias (divididas 50/50 a cada repeticao)")

    por_nivel = {p: {"f1": [], "pr_auc": [], "n_injetado": []} for p in NIVEIS}
    for rep in range(N_REPETICOES):
        rng = np.random.default_rng(100 + rep)
        embaralhadas = rng.permutation(anom)
        pool_contam, pool_teste = embaralhadas[: len(anom) // 2], embaralhadas[len(anom) // 2:]
        idx_teste = np.concatenate([inl, pool_teste])
        for p in NIVEIS:
            n_inj = min(int(round(p / (1 - p) * len(X_train))), len(pool_contam))
            injetados = rng.choice(pool_contam, size=n_inj, replace=False) if n_inj else np.array([], dtype=int)
            X_tr = np.vstack([X_train, X_test[injetados]]) if n_inj else X_train

            scaler = StandardScaler()  # ajustado no treino contaminado, como seria na pratica
            X_tr_s, X_val_s, X_te_s = scaler.fit_transform(X_tr), scaler.transform(X_val), scaler.transform(X_test[idx_teste])
            score_f1, limiar, score_continuo = treinar_e_pontuar(X_tr_s, X_val_s, X_te_s, config)
            y = y_test[idx_teste]
            por_nivel[p]["f1"].append(evaluate(y, score_f1, threshold=limiar)["f1"])
            por_nivel[p]["pr_auc"].append(evaluate(y, score_continuo, threshold=limiar)["pr_auc"])
            por_nivel[p]["n_injetado"].append(n_inj)
        print(f"  {rotulo}rep {rep}: " + " | ".join(f"{p:.0%} F1={por_nivel[p]['f1'][-1]:.3f}" for p in NIVEIS))

    base_f1 = np.mean(por_nivel[0.0]["f1"])
    resumo = []
    for p in NIVEIS:
        f1 = np.array(por_nivel[p]["f1"])
        queda = (base_f1 - f1.mean()) / base_f1 if base_f1 > 0 else float("nan")
        n_inj_medio = float(np.mean(por_nivel[p]["n_injetado"]))
        resumo.append({"contaminacao": p, "n_injetado_medio": n_inj_medio,
                       # quando o pool de anomalias e pequeno demais, a contaminacao real fica abaixo da nominal
                       "contaminacao_efetiva": n_inj_medio / (len(X_train) + n_inj_medio),
                       "f1_medio": float(f1.mean()), "f1_desvio": float(f1.std()),
                       "pr_auc_medio": float(np.mean(por_nivel[p]["pr_auc"])), "queda_relativa_f1": float(queda)})
        print(f"  {p:4.0%} (efetiva {resumo[-1]['contaminacao_efetiva']:.1%}): injetados~{n_inj_medio:.0f} | F1={f1.mean():.3f} +/- {f1.std():.3f} | "
              f"PR-AUC={resumo[-1]['pr_auc_medio']:.3f} | queda={100 * queda:+.1f}%")

    queda_5 = next(r["queda_relativa_f1"] for r in resumo if r["contaminacao"] == 0.05)
    return {"dataset": nome_dataset, "n_repeticoes": N_REPETICOES,
            "n_treino_genuino": int(len(X_train)), "n_pool_contaminacao": int(len(anom) // 2),
            "sparsity_lambda": config["ae_sparsity_lambda"], "niveis": resumo, "queda_5pct": float(queda_5)}


def rodar_dataset(nome_dataset):
    r = avaliar_contaminacao(nome_dataset)
    aciona = bool(r["queda_5pct"] > LIMIAR_MITIGACAO)
    print(f"  queda com 5%: {100 * r['queda_5pct']:+.1f}% -> {'ACIONA' if aciona else 'nao aciona'} mitigacao (limiar TCC1: 10%)")
    append_result_to_jsonl(RESULTS_PATH, {"tipo": "sensibilidade_contaminacao_ae", **r,
                                          "aciona_mitigacao_tcc1": aciona})


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    rodar_dataset(sys.argv[1])
