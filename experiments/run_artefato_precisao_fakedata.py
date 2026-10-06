"""
run_artefato_precisao_fakedata.py

Checagem de um artefato de precisao no FakeData (Bradshaw & Payne, 2021):
no arquivo usado pelo projeto, as 50 amostras reais tem valores com
exatamente 2 casas decimais, e as 25 fabricadas tem precisao cheia. So a
regra "tem mais de 2 casas decimais" ja separa as classes. A pergunta e
quanto do desempenho do Isolation Forest e do Autoencoder no FakeData
vem desse artefato, e nao de um padrao do processo de fabricacao.

Desenho:
  - condicao "original": dados como estao (deve reproduzir os resultados
    de run_isolation_forest_fakedata.py e run_autoencoder_fakedata.py);
  - condicao "fabricados_arredondados": as amostras fabricadas sao
    arredondadas a 2 casas, igualando a precisao a das reais. O treino
    so tem amostras reais, entao treino e validacao nao mudam; so o
    teste muda.
  - mesmo split, grade de hiperparametros, limiar e sementes dos scripts
    originais.
Criterio (definido antes de rodar): queda relativa de F1 ate 10% com os
fabricados arredondados = desempenho nao depende do artefato; acima
disso, os resultados do FakeData precisam ser relidos.

Uso:
    python experiments/run_artefato_precisao_fakedata.py
"""

import os
import sys

import numpy as np
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fakenumdetect.preprocessamento.ModuleLoaderFakeData import load_fakedata
from fakenumdetect.preprocessamento.ModuleDatasetBundle import split_train_for_pseudo_validation
from fakenumdetect.ml.ModuleIsolationForest import calibrate_isolation_forest, raw_suspicion_score
from fakenumdetect.ml.ModuleAutoencoder import calibrate_autoencoder, reconstruction_error, determine_threshold_mad
from fakenumdetect.avaliacao.ModuleMetricas import evaluate, append_result_to_jsonl

from run_isolation_forest_fakedata import DATA_URL, LOCAL_PATH

RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "results_artefato_precisao_fakedata.jsonl")
CASAS = 2
LIMIAR_QUEDA = 0.10


def _fracao_mais_casas(X, casas=CASAS):
    """Fracao de valores de cada linha com mais de `casas` casas decimais."""
    return (np.abs(np.round(X, casas) - X) > 1e-9).mean(axis=1)


def diagnostico(X, y):
    """Textura dos valores por classe (mediana entre as amostras)."""
    out = {}
    for rotulo, nome in ((0, "reais"), (1, "fabricados")):
        M = X[y == rotulo]
        abs_nz = [np.abs(s[s != 0]) for s in M]
        ordens = [np.log10(np.percentile(a, 99) / np.percentile(a, 1)) for a in abs_nz]
        out[nome] = {
            "n": int(len(M)),
            "fracao_com_mais_de_2_casas_min": float(_fracao_mais_casas(M).min()),
            "fracao_com_mais_de_2_casas_max": float(_fracao_mais_casas(M).max()),
            "valores_distintos_mediana": float(np.median([len(np.unique(s)) for s in M])),
            "zeros_exatos_mediana": float(np.median((M == 0).mean(axis=1))),
            "ordens_grandeza_p1_p99_mediana": float(np.median(ordens)),
        }
    return out


def _isolation_forest(bundle, testes):
    """Treina uma vez (o treino nao muda entre condicoes) e avalia cada teste."""
    tr, va = split_train_for_pseudo_validation(len(bundle.train_idx), val_fraction=0.2, random_state=42)
    X_tr, X_va = bundle.X_train[tr], bundle.X_train[va]
    modelo = calibrate_isolation_forest(
        X_tr, X_va, param_grid={"n_estimators": [50, 100, 200], "contamination": [0.05, 0.1, 0.2]})["model"]
    limiar = float(np.percentile(raw_suspicion_score(modelo, X_va), 95))
    return {c: evaluate(bundle.y_test, raw_suspicion_score(modelo, X_te), threshold=limiar) for c, X_te in testes.items()}


def _autoencoder(bundle, testes):
    tr, va = split_train_for_pseudo_validation(len(bundle.train_idx), val_fraction=0.2, random_state=42)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(bundle.X_train[tr])
    X_va = scaler.transform(bundle.X_train[va])
    modelo = calibrate_autoencoder(X_tr, X_va, param_grid={"hidden_cap": [64, 128, 256], "dropout": [0.1, 0.2]},
                                   epochs=100, patience=10, sparsity_lambda=0.03)["model"]
    limiar = determine_threshold_mad(modelo, X_va, k=3.0)
    return {c: evaluate(bundle.y_test, reconstruction_error(modelo, scaler.transform(X_te)), threshold=limiar)
            for c, X_te in testes.items()}


def main():
    if not os.path.exists(LOCAL_PATH):
        import urllib.request
        print(f"Baixando {DATA_URL} ...")
        urllib.request.urlretrieve(DATA_URL, LOCAL_PATH)
    bundle = load_fakedata(LOCAL_PATH)

    X_arred = np.where(bundle.y[:, None] == 1, np.round(bundle.X, CASAS), bundle.X)
    diag = {"original": diagnostico(bundle.X, bundle.y), "fabricados_arredondados": diagnostico(X_arred, bundle.y)}
    for cond, d in diag.items():
        print(f"\n[{cond}]")
        for classe, v in d.items():
            print(f"  {classe:10s} " + " | ".join(f"{k}={v[k]:.3f}" for k in v if k != "n"))

    # a regra trivial de precisao, avaliada no teste: e o piso de comparacao
    regra = evaluate(bundle.y_test, _fracao_mais_casas(bundle.X_test), threshold=0.5)
    print(f"\nRegra trivial 'mais de {CASAS} casas decimais' no teste original: F1={regra['f1']:.3f}")

    testes = {"original": bundle.X_test, "fabricados_arredondados": X_arred[bundle.test_idx]}
    metricas = {}
    for metodo, fn in (("isolation_forest", _isolation_forest), ("autoencoder", _autoencoder)):
        metricas[metodo] = fn(bundle, testes)

    print(f"\n{'metodo':18s} {'F1 orig':>8s} {'F1 arred':>9s} {'PR-AUC orig':>12s} {'PR-AUC arred':>13s} queda F1")
    resumo = {}
    for metodo, m in metricas.items():
        f1_o, f1_a = m["original"]["f1"], m["fabricados_arredondados"]["f1"]
        queda = (f1_o - f1_a) / f1_o if f1_o > 0 else float("nan")
        depende = bool(queda > LIMIAR_QUEDA)
        resumo[metodo] = {"queda_relativa_f1": float(queda), "depende_do_artefato": depende}
        print(f"{metodo:18s} {f1_o:8.3f} {f1_a:9.3f} {m['original']['pr_auc']:12.3f} "
              f"{m['fabricados_arredondados']['pr_auc']:13.3f} {100 * queda:+.1f}% "
              f"-> {'DEPENDE do artefato' if depende else 'nao depende'}")

    chaves = ("precision", "recall", "f1", "pr_auc", "mcc")
    append_result_to_jsonl(RESULTS_PATH, {
        "tipo": "artefato_precisao_fakedata", "dataset": bundle.name, "casas_decimais": CASAS,
        "n_test": int(len(bundle.test_idx)), "n_fabricados_test": int(bundle.y_test.sum()),
        "diagnostico": diag, "regra_trivial_precisao": {k: regra[k] for k in chaves},
        "metricas": {me: {c: {k: v[k] for k in chaves} for c, v in m.items()} for me, m in metricas.items()},
        "resumo": resumo, "limiar_queda": LIMIAR_QUEDA,
    })
    print(f"\nResultado salvo em {RESULTS_PATH}")


if __name__ == "__main__":
    main()
