"""
run_relatorio_exemplo.py

Demonstracao ponta a ponta da FakeNumDetect (tambem usada como demo na
apresentacao do TCC2): para um dataset real,
  1. treina Isolation Forest e Sparse Autoencoder so com dados normais
     (mesmo split unico, hiperparametros e lambda dos outros
     experimentos, via CONFIGS de run_sensibilidade_pesos.py);
  2. calcula o score unificado ponderado (0-100) de cada registro de
     teste, com os pesos medios calibrados no k-fold, e define o limiar
     como o percentil 95 do score na validacao (nunca no teste);
  3. roda a analise por coluna sobre os registros de teste;
  4. gera o relatorio HTML em results/relatorios/relatorio_<dataset>.html.

O relatorio NAO usa rotulos: e o que um usuario real receberia. So o
console mostra, para conferencia, quantos dos registros sinalizados
eram anomalias rotuladas.

Pre-requisito: results_kfold_comparacao.jsonl ja gerado (pesos).

Uso:
    python experiments/run_relatorio_exemplo.py <nome_dataset>
"""

import os
import sys

import numpy as np
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from run_sensibilidade_pesos import CONFIGS, DATASETS_SEM_VAL_PROPRIA, _carregar_bundle, pesos_calibrados_medios
from fakenumdetect.preprocessamento.ModuleDatasetBundle import split_train_for_pseudo_validation
from fakenumdetect.ml.ModuleIsolationForest import calibrate_isolation_forest, raw_suspicion_score
from fakenumdetect.ml.ModuleAutoencoder import calibrate_autoencoder, reconstruction_error
from fakenumdetect.estatisticas.ModuleBenford import benford_record_suspicion_score
from fakenumdetect.estatisticas.ModuleAnaliseColunas import analisar_colunas
from fakenumdetect.pontuacao.ModuleScoreUnificado import (
    normalize_isolation_forest,
    normalize_score_sigmoide,
    calibrar_k_sigmoide,
    unified_score_weighted,
)
from fakenumdetect.relatorio.ModuleRelatorio import gerar_relatorio_html

HERE = os.path.dirname(__file__)
PASTA_SAIDA = os.path.join(HERE, "..", "results", "relatorios")


def rodar_dataset(nome_dataset):
    config = CONFIGS[nome_dataset]
    bundle = _carregar_bundle(nome_dataset)
    if nome_dataset in DATASETS_SEM_VAL_PROPRIA:
        tr, va = split_train_for_pseudo_validation(len(bundle.X_train), val_fraction=0.2, random_state=42)
        X_train, X_val = bundle.X_train[tr], bundle.X_train[va]
    else:
        X_train, X_val = bundle.X_train, bundle.X_val
    X_test = bundle.X_test

    scaler = StandardScaler()
    X_train_s, X_val_s, X_test_s = scaler.fit_transform(X_train), scaler.transform(X_val), scaler.transform(X_test)

    if_model = calibrate_isolation_forest(X_train, X_val, param_grid={k: [v] for k, v in config["if_params"].items()})["model"]
    ae_model = calibrate_autoencoder(X_train_s, X_val_s, param_grid=config["ae_param_grid"],
                                     epochs=config["ae_epochs"], patience=config["ae_patience"],
                                     sparsity_lambda=config["ae_sparsity_lambda"])["model"]

    ae_ref = float(reconstruction_error(ae_model, X_train_s).mean())
    k_ae = calibrar_k_sigmoide(reconstruction_error(ae_model, X_val_s), score_ref=ae_ref)
    benford_ref = float(benford_record_suspicion_score(X_train).mean())
    k_benford = calibrar_k_sigmoide(benford_record_suspicion_score(X_val), score_ref=benford_ref)

    pc = pesos_calibrados_medios(nome_dataset)
    pesos = [pc["isolation_forest"], pc["autoencoder"], pc["benford"]]

    def score(X_bruto, X_s):
        return unified_score_weighted([
            normalize_isolation_forest(raw_suspicion_score(if_model, X_bruto)),
            normalize_score_sigmoide(reconstruction_error(ae_model, X_s), ae_ref, k_ae),
            normalize_score_sigmoide(benford_record_suspicion_score(X_bruto), benford_ref, k_benford),
        ], weights=pesos)

    limiar = float(np.percentile(score(X_val, X_val_s), 95))
    scores_teste = score(X_test, X_test_s)

    nomes = getattr(bundle, "feature_names", None)
    nomes = list(nomes) if nomes is not None else [f"col{j}" for j in range(X_test.shape[1])]
    analise = analisar_colunas(X_test, nomes, correcao="bh")

    os.makedirs(PASTA_SAIDA, exist_ok=True)
    caminho = os.path.join(PASTA_SAIDA, f"relatorio_{nome_dataset}.html")
    gerar_relatorio_html(
        caminho, titulo=f"Relatório FakeNumDetect: {nome_dataset}",
        scores_registros=scores_teste, limiar_registros=limiar, ids_registros=list(bundle.test_idx),
        analise_colunas=analise,
        descricao_dados=f"{len(X_test)} registros de teste, {X_test.shape[1]} colunas",
    )

    sinalizados = scores_teste >= limiar
    acertos = int((bundle.y_test[sinalizados] == 1).sum())
    print(f"{nome_dataset}: limiar={limiar:.1f} | sinalizados={int(sinalizados.sum())} de {len(scores_teste)} "
          f"| dos sinalizados, {acertos} eram anomalias rotuladas | colunas suspeitas={analise['colunas_suspeitas']}")
    print(f"Relatorio: {os.path.abspath(caminho)}")
    return caminho


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    rodar_dataset(sys.argv[1])
