"""
run_escolha_esparsidade.py

Escolhe a forca da esparsidade (`sparsity_lambda`) do Sparse Autoencoder
para cada dataset, SEM usar rotulos de anomalia, via
`choose_sparsity_lambda` (maior lambda que piora a reconstrucao da
validacao em no maximo 10% em relacao a lambda=0).

Usa o mesmo split unico, a mesma pseudo-validacao e a mesma arquitetura
ja calibrada de `run_sensibilidade_pesos.py` (reusa `CONFIGS` e
`_carregar_bundle` de la, para nao duplicar logica). O lambda escolhido
aqui e reusado nos demais experimentos, do mesmo jeito que os outros
hiperparametros do AE (decisao metodologica ja documentada: nao
recalibrar por fold).

Para cada lambda da curva, tambem registra F1/PR-AUC no TESTE, marcados
como `diagnostico_teste`: servem so para mostrar no TCC o efeito da
esparsidade, NAO participam da escolha de lambda (isso seria leakage).

Uso:
    python experiments/run_escolha_esparsidade.py <nome_dataset>
"""

import os
import sys

from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import run_sensibilidade_pesos as base
from fakenumdetect.preprocessamento.ModuleDatasetBundle import split_train_for_pseudo_validation
from fakenumdetect.ml.ModuleAutoencoder import (
    choose_sparsity_lambda,
    build_autoencoder,
    train_autoencoder,
    reconstruction_error,
    determine_threshold_mad,
)
from fakenumdetect.avaliacao.ModuleMetricas import evaluate, append_result_to_jsonl

RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "results_esparsidade_autoencoder.jsonl")


def rodar_dataset(nome_dataset):
    config = base.CONFIGS[nome_dataset]
    bundle = base._carregar_bundle(nome_dataset)

    if nome_dataset in base.DATASETS_SEM_VAL_PROPRIA:
        train_sub_idx, pseudo_val_idx = split_train_for_pseudo_validation(
            len(bundle.X_train), val_fraction=0.2, random_state=42
        )
        X_train, X_val = bundle.X_train[train_sub_idx], bundle.X_train[pseudo_val_idx]
    else:
        X_train, X_val = bundle.X_train, bundle.X_val

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(bundle.X_test)

    params = {k: v[0] for k, v in config["ae_param_grid"].items()}
    escolha = choose_sparsity_lambda(X_train_s, X_val_s, params,
                                     epochs=config["ae_epochs"], patience=config["ae_patience"])
    print(f"{nome_dataset} | arquitetura={params} | lambda escolhido={escolha['sparsity_lambda']}")

    base_loss = escolha["curva"][0]["val_loss"]
    curva = []
    for ponto in escolha["curva"]:
        model = build_autoencoder(X_train_s.shape[1], hidden_cap=params.get("hidden_cap", 256),
                                  dropout=params.get("dropout", 0.1))
        model = train_autoencoder(model, X_train_s, X_val_s, epochs=config["ae_epochs"],
                                  patience=config["ae_patience"], batch_size=params.get("batch_size", 32),
                                  sparsity_lambda=ponto["sparsity_lambda"])["model"]
        m = evaluate(bundle.y_test, reconstruction_error(model, X_test_s),
                     threshold=determine_threshold_mad(model, X_val_s, k=3.0))
        linha = {**ponto, "variacao_val_loss": ponto["val_loss"] / base_loss - 1.0,
                 "diagnostico_teste": {"f1": m["f1"], "pr_auc": m["pr_auc"]}}
        curva.append(linha)
        print(f"  lambda={ponto['sparsity_lambda']:<7g} val_loss={ponto['val_loss']:.4f} "
              f"({100 * linha['variacao_val_loss']:+.1f}%) inativa={ponto['fracao_inativa']:.2f} "
              f"| diagnostico teste F1={m['f1']:.3f} PR-AUC={m['pr_auc']:.3f}")

    append_result_to_jsonl(RESULTS_PATH, {
        "tipo": "escolha_esparsidade",
        "dataset": nome_dataset,
        "arquitetura": params,
        "tolerancia": escolha["tolerancia"],
        "sparsity_lambda_escolhido": escolha["sparsity_lambda"],
        "curva": curva,
    })
    print(f"Resultado salvo em {RESULTS_PATH}")
    return escolha["sparsity_lambda"]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    rodar_dataset(sys.argv[1])
