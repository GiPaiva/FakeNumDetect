"""
run_kfold_comparacao.py

Generalizacao de run_kfold_breastw_etapa1.py (ja validado com dado real)
para os 4 datasets do projeto: 4_breastw, AcademicAnomaly,
fakedata_real_experiment, jarfraud_full_experiment_clean.

Mesmas decisoes metodologicas ja confirmadas:
  - Hiperparametros de IF/AE REUSADOS do split original (results/*.jsonl),
    nao recalibrados por fold (custo computacional).
  - Threshold sempre derivado da pseudo-validacao do fold (nunca do
    teste); score unificado normalizado com escala fixada na validacao.
  - n_splits=10, exceto fakedata_real_experiment (so 75 registros/25
    anomalias no total, 10 folds deixaria ~2-3 anomalias por fold;
    usa-se n_splits=5 la, documentado como limitacao de tamanho amostral).

Cada dataset roda F1 por fold (IF, AE, Unificado), depois Wilcoxon +
bootstrap pareado sobre os folds (Unificado vs IF, Unificado vs AE).
Resultados por dataset em results/results_kfold_comparacao.jsonl. Ao
final (com os 4 rodados), `resumo_friedman()` roda o teste de Friedman
entre os 4 datasets (F1 medio de cada metodo por dataset).

Analise adicional (regra de aplicabilidade por registro do TCC1, ver
aplicabilidade_por_registro): mesmos folds, sementes e hiperparametros,
mas cada fold decide, a partir do proprio treino, quais tecnicas entram
no score unificado; o Benford usa so as colunas aplicaveis. As tecnicas
individuais nao mudam. Resultados em results_aplicabilidade_registro.jsonl;
`resumo_aplicabilidade()` compara, fold a fold, o score unificado com e
sem a regra (Wilcoxon e bootstrap, BH sobre as 8 comparacoes).

Uso:
    python experiments/run_kfold_comparacao.py <nome_dataset>
    python experiments/run_kfold_comparacao.py friedman   # depois dos 4 rodados
    python experiments/run_kfold_comparacao.py correcao   # BH/Bonferroni nas comparacoes, depois dos 4 rodados
    python experiments/run_kfold_comparacao.py aplicabilidade <nome_dataset>
    python experiments/run_kfold_comparacao.py resumo_aplicabilidade   # depois dos 4 rodados com a regra
    python experiments/run_kfold_comparacao.py sementes <nome_dataset>  # validacao cruzada repetida, 10 sementes
    python experiments/run_kfold_comparacao.py resumo_sementes          # depois dos 4 rodados com as sementes

Validacao cruzada repetida: a mesma validacao
cruzada, repetida com 10 sementes (1 a 10); a semente muda a divisao dos
folds e a inicializacao do Isolation Forest, do autoencoder e do MLP. Os
hiperparametros sao os mesmos. `resumo_sementes()` informa media e desvio
entre as sementes de F1, PR-AUC, MCC e especificidade (cada semente vale a
media dos seus folds) e o Wilcoxon pareado entre o score unificado e cada
tecnica, com a unidade base x semente (40 pares), corrigido por BH.
"""

import os
import sys
import tempfile

import numpy as np
from sklearn.preprocessing import StandardScaler
from scipy.stats import friedmanchisquare

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fakenumdetect.preprocessamento.ModuleLoaderADBench import load_adbench
from fakenumdetect.preprocessamento.ModuleLoaderMacrOData import load_macrodata
from fakenumdetect.preprocessamento.ModuleLoaderFakeData import load_fakedata
from fakenumdetect.preprocessamento.ModuleLoaderJarFraud import load_jarfraud
from fakenumdetect.preprocessamento.ModuleDatasetBundle import generate_kfold_semi_supervised
from fakenumdetect.ml.ModuleIsolationForest import calibrate_isolation_forest, raw_suspicion_score
from fakenumdetect.ml.ModuleAutoencoder import calibrate_autoencoder, reconstruction_error, determine_threshold_mad
from fakenumdetect.estatisticas.ModuleBenford import benford_record_suspicion_score
from fakenumdetect.avaliacao.ModuleMetricas import evaluate, append_result_to_jsonl
from fakenumdetect.avaliacao.ModuleComparacaoEstatistica import (
    bootstrap_paired_values,
    wilcoxon_paired_datasets,
)
from fakenumdetect.pontuacao.ModuleScoreUnificado import (
    aplicabilidade_por_registro,
    normalize_isolation_forest,
    normalize_score_sigmoide,
    calibrar_k_sigmoide,
    unified_score_average,
    unified_score_weighted,
    calibrate_weights,
    treinar_ensemble_logistico,
    treinar_ensemble_mlp,
    aplicar_ensemble,
)

HERE = os.path.dirname(__file__)
RESULTS_PATH = os.path.join(HERE, "..", "results", "results_kfold_comparacao.jsonl")
APLICABILIDADE_PATH = os.path.join(HERE, "..", "results", "results_aplicabilidade_registro.jsonl")
SEMENTES_PATH = os.path.join(HERE, "..", "results", "results_kfold_sementes.jsonl")
SEMENTES = list(range(1, 11))  # validacao cruzada repetida: 10 sementes, diferentes da 42 do estudo principal

# hiperparametros reusados em todos os folds de cada dataset: Isolation Forest com os
# valores do artigo original (DEFAULT_IF_PARAMS), autoencoder com a arquitetura de
# results_autoencoder.jsonl
CONFIGS = {
    "4_breastw": {
        "if_params": {"n_estimators": 100, "max_samples": "auto"},
        "ae_param_grid": {"hidden_cap": [8], "dropout": [0.0]},
        "ae_epochs": 100, "ae_patience": 10,
        "ae_sparsity_lambda": 0.01,  # Sparse AE, lambda de results_esparsidade_autoencoder.jsonl
        "n_splits": 10,
    },
    "AcademicAnomaly": {
        "if_params": {"n_estimators": 100, "max_samples": "auto"},
        "ae_param_grid": {"hidden_cap": [16], "dropout": [0.0]},
        "ae_epochs": 100, "ae_patience": 10,
        "ae_sparsity_lambda": 0.03,  # Sparse AE, lambda de results_esparsidade_autoencoder.jsonl
        "n_splits": 10,
    },
    "fakedata_real_experiment": {
        "if_params": {"n_estimators": 100, "max_samples": "auto"},
        "ae_param_grid": {"hidden_cap": [256], "dropout": [0.1]},
        "ae_epochs": 100, "ae_patience": 10,
        "ae_sparsity_lambda": 0.03,  # Sparse AE, lambda de results_esparsidade_autoencoder.jsonl
        "n_splits": 5,  # dataset pequeno (75 registros / 25 anomalias), ver docstring
    },
    "jarfraud_full_experiment_clean": {
        "if_params": {"n_estimators": 100, "max_samples": "auto"},
        "ae_param_grid": {"hidden_cap": [32], "dropout": [0.1], "batch_size": [512]},
        "ae_epochs": 20, "ae_patience": 5,
        "ae_sparsity_lambda": 0.03,  # Sparse AE, lambda de results_esparsidade_autoencoder.jsonl
        "n_splits": 10,
    },
}


def _carregar_bundle(nome_dataset):
    if nome_dataset == "4_breastw":
        fixture = os.path.join(HERE, "..", "tests", "fixtures", "4_breastw.npz")
        return load_adbench(fixture)
    if nome_dataset == "AcademicAnomaly":
        fixture = os.path.join(HERE, "..", "tests", "fixtures", "AcademicAnomaly.npz")
        return load_macrodata(fixture)
    if nome_dataset == "fakedata_real_experiment":
        local_path = os.path.join(tempfile.gettempdir(), "fakedata_real_experiment.csv")
        if not os.path.exists(local_path):
            raise FileNotFoundError(
                f"{local_path} nao encontrado, rode antes "
                "experiments/run_comparacao_estatistica.py fakedata_real_experiment "
                "pra baixar o CSV, ou baixe manualmente."
            )
        return load_fakedata(local_path)
    if nome_dataset == "jarfraud_full_experiment_clean":
        local_path = os.path.join(tempfile.gettempdir(), "jarfraud_full_experiment_clean.csv")
        if not os.path.exists(local_path):
            raise FileNotFoundError(
                f"{local_path} nao encontrado, rode antes "
                "experiments/run_comparacao_estatistica.py jarfraud_full_experiment_clean "
                "pra baixar e limpar o CSV."
            )
        return load_jarfraud(local_path)
    raise ValueError(f"Dataset desconhecido: {nome_dataset}")


def rodar_dataset(nome_dataset, config=None, bundle=None, results_path=RESULTS_PATH, aplicabilidade=False,
                  semente=42):
    """Validacao cruzada de um dataset. `config`, `bundle` e `results_path`
    permitem reutilizar o mesmo protocolo em um dataset fora dos 4 do
    estudo principal (ex.: run_seguro_shu2012.py), sem entrar no Friedman
    nem na correcao multipla, que leem apenas RESULTS_PATH.
    `aplicabilidade=True`: o score unificado (media, ponderado e ensembles)
    so usa as tecnicas aplicaveis ao treino do fold, e o Benford so as
    colunas aplicaveis (aplicabilidade_por_registro). Com False, o calculo
    e o mesmo de antes.
    `semente`: divisao dos folds e inicializacao do Isolation Forest, do
    autoencoder e do MLP; 42 (padrao) reproduz o estudo principal."""
    config = config or CONFIGS[nome_dataset]
    bundle = bundle if bundle is not None else _carregar_bundle(nome_dataset)
    y = bundle.y
    X = bundle.X
    n_splits = config["n_splits"]

    print(f"Dataset: {nome_dataset} | X shape: {X.shape} | "
          f"total anomalias: {(y == 1).sum()}/{len(y)} | n_splits={n_splits}")

    folds = generate_kfold_semi_supervised(y, n_splits=n_splits, random_state=semente,
                                            incluir_calibracao=True)
    print(f"{len(folds)} folds gerados (com fatia de calibracao).\n")

    f1_if, f1_ae, f1_benford = [], [], []
    f1_unificado_media, f1_unificado_pond = [], []
    f1_ensemble_log, f1_ensemble_mlp = [], []
    pesos_por_fold = []

    for f in folds:
        fold_num = f["fold"]
        train_idx, val_idx = f["train_idx"], f["val_idx"]
        calib_idx, test_idx = f["calibracao_idx"], f["test_idx"]

        X_train, X_val, X_calib, X_test = X[train_idx], X[val_idx], X[calib_idx], X[test_idx]
        y_calib, y_test = y[calib_idx], y[test_idx]

        ordem = ["isolation_forest", "autoencoder", "benford"]
        cols_benford = slice(None)  # todas as colunas (estudo principal)
        if aplicabilidade:
            # como na API (FakeNumDetect.fit): a regra olha a referencia inteira,
            # treino + validacao, antes da separacao da validacao
            ap = aplicabilidade_por_registro(np.vstack([X_train, X_val]))
            ordem = [m for m in ordem if ap[m]["aplicavel"]]
            cols_benford = ap["benford"]["colunas"]

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)
        X_calib_s = scaler.transform(X_calib)
        X_test_s = scaler.transform(X_test)

        # --- Isolation Forest ---
        if_calib_model = calibrate_isolation_forest(X_train, X_val, param_grid={
            k: [v] for k, v in config["if_params"].items()
        }, random_state=semente)
        if_model = if_calib_model["model"]
        if_val_scores = raw_suspicion_score(if_model, X_val)
        if_threshold = float(np.percentile(if_val_scores, 95))
        if_test_scores = raw_suspicion_score(if_model, X_test)
        m_if = evaluate(y_test, if_test_scores, threshold=if_threshold)

        # --- Autoencoder ---
        ae_calib_model = calibrate_autoencoder(
            X_train_s, X_val_s, param_grid=config["ae_param_grid"],
            epochs=config["ae_epochs"], patience=config["ae_patience"],
            sparsity_lambda=config["ae_sparsity_lambda"], random_state=semente,
        )
        ae_model = ae_calib_model["model"]
        ae_threshold = determine_threshold_mad(ae_model, X_val_s, k=3.0)
        ae_test_errors = reconstruction_error(ae_model, X_test_s)
        m_ae = evaluate(y_test, ae_test_errors, threshold=ae_threshold)

        # --- Benford (score por registro, isolado) ---
        benford_val_scores = benford_record_suspicion_score(X_val)
        benford_threshold = float(np.percentile(benford_val_scores, 95))
        benford_test_scores = benford_record_suspicion_score(X_test)
        m_benford = evaluate(y_test, benford_test_scores, threshold=benford_threshold)

        f1_if.append(m_if["f1"])
        f1_ae.append(m_ae["f1"])
        f1_benford.append(m_benford["f1"])

        # ------------------------------------------------------------
        # Score Unificado - ModuleScoreUnificado
        # ------------------------------------------------------------
        ae_train_errors = reconstruction_error(ae_model, X_train_s)
        ae_ref = float(ae_train_errors.mean())
        ae_val_errors = reconstruction_error(ae_model, X_val_s)
        k_ae = calibrar_k_sigmoide(ae_val_errors, score_ref=ae_ref)

        # Benford do score unificado: so nas colunas aplicaveis quando a regra
        # esta ligada; sem ela, X[:, slice(None)] e a matriz inteira (igual a antes)
        def _benford_unif(X_alvo):
            return benford_record_suspicion_score(X_alvo[:, cols_benford]) if "benford" in ordem else None

        benford_val_unif = _benford_unif(X_val)
        if "benford" in ordem:
            benford_ref = float(_benford_unif(X_train).mean())
            k_benford = calibrar_k_sigmoide(benford_val_unif, score_ref=benford_ref)

        def _normalizar(X_alvo, if_raw, ae_raw, benford_raw):
            norm = {
                "isolation_forest": lambda: normalize_isolation_forest(if_raw),
                "autoencoder": lambda: normalize_score_sigmoide(ae_raw, ae_ref, k_ae),
                "benford": lambda: normalize_score_sigmoide(benford_raw, benford_ref, k_benford),
            }
            return {m: norm[m]() for m in ordem}

        norm_val = _normalizar(X_val, if_val_scores, ae_val_errors, benford_val_unif)
        norm_calib = _normalizar(
            X_calib, raw_suspicion_score(if_model, X_calib),
            reconstruction_error(ae_model, X_calib_s),
            _benford_unif(X_calib),
        )
        norm_test = _normalizar(X_test, if_test_scores, ae_test_errors, _benford_unif(X_test))

        # --- Unificado: media simples ---
        media_val = unified_score_average([norm_val[m] for m in ordem])
        media_threshold = float(np.percentile(media_val, 95))
        media_test = unified_score_average([norm_test[m] for m in ordem])
        m_uni_media = evaluate(y_test, media_test, threshold=media_threshold)
        f1_unificado_media.append(m_uni_media["f1"])

        # --- Unificado: media ponderada (pesos calibrados na fatia de calibracao) ---
        pesos_info = calibrate_weights(norm_calib, y_calib, l2_lambda=0.1)
        pesos = [pesos_info["pesos"][m] for m in ordem]
        pond_val = unified_score_weighted([norm_val[m] for m in ordem], weights=pesos)
        pond_threshold = float(np.percentile(pond_val, 95))
        pond_test = unified_score_weighted([norm_test[m] for m in ordem], weights=pesos)
        m_uni_pond = evaluate(y_test, pond_test, threshold=pond_threshold)
        f1_unificado_pond.append(m_uni_pond["f1"])
        pesos_por_fold.append(pesos_info["pesos"])

        # --- Ensemble supervisionado (regressao logistica e MLP) --
        modelo_log = treinar_ensemble_logistico(norm_calib, y_calib, l2_lambda=0.1)
        log_val = aplicar_ensemble(modelo_log, norm_val)
        log_threshold = float(np.percentile(log_val, 95))
        log_test = aplicar_ensemble(modelo_log, norm_test)
        m_ensemble_log = evaluate(y_test, log_test, threshold=log_threshold)
        f1_ensemble_log.append(m_ensemble_log["f1"])

        modelo_mlp = treinar_ensemble_mlp(norm_calib, y_calib, hidden_layer_sizes=(4,), alpha=0.1,
                                          random_state=semente)
        mlp_val = aplicar_ensemble(modelo_mlp, norm_val)
        mlp_threshold = float(np.percentile(mlp_val, 95))
        mlp_test = aplicar_ensemble(modelo_mlp, norm_test)
        m_ensemble_mlp = evaluate(y_test, mlp_test, threshold=mlp_threshold)
        f1_ensemble_mlp.append(m_ensemble_mlp["f1"])

        print(f"Fold {fold_num}: n_test={f['n_test']} (anomalias={f['n_anomalias_test']}) | "
              f"n_calib={f['n_calibracao']} (anomalias={f['n_anomalias_calibracao']}) | "
              f"F1 IF={m_if['f1']:.4f} AE={m_ae['f1']:.4f} Benford={m_benford['f1']:.4f} | "
              f"Unif.media={m_uni_media['f1']:.4f} Unif.pond={m_uni_pond['f1']:.4f} | "
              f"Ens.log={m_ensemble_log['f1']:.4f} Ens.mlp={m_ensemble_mlp['f1']:.4f} | "
              f"pesos={ {k: round(v, 3) for k, v in pesos_info['pesos'].items()} }")

        metricas_fold = {"isolation_forest": m_if, "autoencoder": m_ae, "benford": m_benford,
                         "unificado_media": m_uni_media, "unificado_ponderado": m_uni_pond,
                         "ensemble_logistico": m_ensemble_log, "ensemble_mlp": m_ensemble_mlp}
        append_result_to_jsonl(results_path, {
            "tipo": "fold_individual",
            "dataset": nome_dataset,
            "fold": fold_num,
            "n_test": f["n_test"],
            "n_anomalias_test": f["n_anomalias_test"],
            "prevalencia_teste": m_if["prevalence"],
            "n_calibracao": f["n_calibracao"],
            "n_anomalias_calibracao": f["n_anomalias_calibracao"],
            "f1_isolation_forest": m_if["f1"],
            "f1_autoencoder": m_ae["f1"],
            "f1_benford": m_benford["f1"],
            "f1_unificado_media": m_uni_media["f1"],
            "f1_unificado_ponderado": m_uni_pond["f1"],
            "f1_ensemble_logistico": m_ensemble_log["f1"],
            "f1_ensemble_mlp": m_ensemble_mlp["f1"],
            "pr_auc_isolation_forest": m_if["pr_auc"],
            "pr_auc_autoencoder": m_ae["pr_auc"],
            "pr_auc_benford": m_benford["pr_auc"],
            "pr_auc_unificado_media": m_uni_media["pr_auc"],
            "pr_auc_unificado_ponderado": m_uni_pond["pr_auc"],
            "pr_auc_ensemble_logistico": m_ensemble_log["pr_auc"],
            "pr_auc_ensemble_mlp": m_ensemble_mlp["pr_auc"],
            "pesos_calibrados": pesos_info["pesos"],
            "coeficientes_brutos": pesos_info["coeficientes_brutos"],
            "semente": semente,
            **{f"{metrica}_{nome}": m[chave] for nome, m in metricas_fold.items()
               for metrica, chave in (("mcc", "mcc"), ("especificidade", "specificity"), ("fpr", "fpr"))},
            **({"metodos_unificado": ordem,
                "n_colunas_benford_unificado": len(cols_benford)} if aplicabilidade else {}),
        })

    print(f"\n{'=' * 70}\n{nome_dataset}: F1 medio +/- desvio padrao entre os {n_splits} folds\n{'=' * 70}")
    print(f"Isolation Forest:      {np.mean(f1_if):.4f} +/- {np.std(f1_if):.4f}")
    print(f"Autoencoder:           {np.mean(f1_ae):.4f} +/- {np.std(f1_ae):.4f}")
    print(f"Benford:               {np.mean(f1_benford):.4f} +/- {np.std(f1_benford):.4f}")
    print(f"Unificado (media):     {np.mean(f1_unificado_media):.4f} +/- {np.std(f1_unificado_media):.4f}")
    print(f"Unificado (ponderado): {np.mean(f1_unificado_pond):.4f} +/- {np.std(f1_unificado_pond):.4f}")
    print(f"Ensemble (logistico):  {np.mean(f1_ensemble_log):.4f} +/- {np.std(f1_ensemble_log):.4f}")
    print(f"Ensemble (MLP):        {np.mean(f1_ensemble_mlp):.4f} +/- {np.std(f1_ensemble_mlp):.4f}")
    pesos_medios = {m: float(np.mean([p.get(m, 0.0) for p in pesos_por_fold]))
                    for m in ("isolation_forest", "autoencoder", "benford")}
    print(f"Pesos medios calibrados entre os folds: {pesos_medios}")

    for nome_unificado, valores_unificado in [
        ("unificado_media", f1_unificado_media),
        ("unificado_ponderado", f1_unificado_pond),
    ]:
        for nome_a, valores_a in [("isolation_forest", f1_if), ("autoencoder", f1_ae), ("benford", f1_benford)]:
            print(f"\n--- {nome_unificado} vs {nome_a} (F1, {n_splits} folds) ---")
            wilc = wilcoxon_paired_datasets(valores_a, valores_unificado,
                                             dataset_names=[f"fold_{f['fold']}" for f in folds])
            boot = bootstrap_paired_values(valores_a, valores_unificado, n_bootstrap=10000, random_state=42)

            print(f"Wilcoxon: W={wilc['statistic']:.4f} | p={wilc['p_valor']:.4f} | "
                  f"efeito(rank-biserial)={wilc['effect_size_rank_biserial']:+.4f}")
            print(f"Bootstrap sobre os folds: dif_media({nome_unificado}-{nome_a})={boot['diff_medio']:+.4f} "
                  f"[IC 95%: {boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}] | p={boot['p_valor']:.4f}")

            append_result_to_jsonl(results_path, {
                "tipo": "comparacao_cv",
                "dataset": nome_dataset,
                "metodo_a": nome_a,
                "metodo_b": nome_unificado,
                "metrica": "f1",
                "n_folds": n_splits,
                "wilcoxon": wilc,
                "bootstrap_sobre_folds": boot,
            })

    # --- Comparacao central: ponderado vs ensemble supervisionado ---
    for nome_ens, valores_ens in [("ensemble_logistico", f1_ensemble_log), ("ensemble_mlp", f1_ensemble_mlp)]:
        print(f"\n--- unificado_ponderado vs {nome_ens} (F1, {n_splits} folds) ---")
        wilc = wilcoxon_paired_datasets(valores_ens, f1_unificado_pond,
                                         dataset_names=[f"fold_{f['fold']}" for f in folds])
        boot = bootstrap_paired_values(valores_ens, f1_unificado_pond, n_bootstrap=10000, random_state=42)
        print(f"Wilcoxon: W={wilc['statistic']:.4f} | p={wilc['p_valor']:.4f} | "
              f"efeito(rank-biserial)={wilc['effect_size_rank_biserial']:+.4f}")
        print(f"Bootstrap sobre os folds: dif_media(unificado_ponderado-{nome_ens})={boot['diff_medio']:+.4f} "
              f"[IC 95%: {boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}] | p={boot['p_valor']:.4f}")

        append_result_to_jsonl(results_path, {
            "tipo": "comparacao_cv",
            "dataset": nome_dataset,
            "metodo_a": nome_ens,
            "metodo_b": "unificado_ponderado",
            "metrica": "f1",
            "n_folds": n_splits,
            "wilcoxon": wilc,
            "bootstrap_sobre_folds": boot,
        })

    print(f"\nResultados salvos em {results_path}")
    return {
        "f1_if_medio": float(np.mean(f1_if)),
        "f1_ae_medio": float(np.mean(f1_ae)),
        "f1_benford_medio": float(np.mean(f1_benford)),
        "f1_unificado_media_medio": float(np.mean(f1_unificado_media)),
        "f1_unificado_ponderado_medio": float(np.mean(f1_unificado_pond)),
        "f1_ensemble_logistico_medio": float(np.mean(f1_ensemble_log)),
        "f1_ensemble_mlp_medio": float(np.mean(f1_ensemble_mlp)),
        "pesos_medios": pesos_medios,
    }


def resumo_friedman():
    """Le todos os resultados de fold_individual ja salvos e roda Friedman
    entre os 4 datasets, usando o F1 MEDIO de cada metodo por dataset
    como a unidade pareada (5 metodos x 4 datasets)."""
    import json

    por_dataset = {}
    with open(RESULTS_PATH) as f:
        for linha in f:
            d = json.loads(linha)
            if d.get("tipo") != "fold_individual":
                continue
            nome = d["dataset"]
            por_dataset.setdefault(nome, {"if": [], "ae": [], "benford": [], "media": [], "pond": []})
            por_dataset[nome]["if"].append(d["f1_isolation_forest"])
            por_dataset[nome]["ae"].append(d["f1_autoencoder"])
            por_dataset[nome]["benford"].append(d["f1_benford"])
            por_dataset[nome]["media"].append(d["f1_unificado_media"])
            por_dataset[nome]["pond"].append(d["f1_unificado_ponderado"])

    nomes = list(CONFIGS.keys())
    faltando = [n for n in nomes if n not in por_dataset]
    if faltando:
        raise ValueError(f"Faltam resultados para: {faltando}. Rode cada dataset antes.")

    medias_if = [float(np.mean(por_dataset[n]["if"])) for n in nomes]
    medias_ae = [float(np.mean(por_dataset[n]["ae"])) for n in nomes]
    medias_benford = [float(np.mean(por_dataset[n]["benford"])) for n in nomes]
    medias_uni_media = [float(np.mean(por_dataset[n]["media"])) for n in nomes]
    medias_uni_pond = [float(np.mean(por_dataset[n]["pond"])) for n in nomes]

    print(f"\n{'=' * 70}\nFriedman entre os {len(nomes)} datasets (F1 medio de cada metodo)\n{'=' * 70}")
    for n, a, b, c, d_, e in zip(nomes, medias_if, medias_ae, medias_benford, medias_uni_media, medias_uni_pond):
        print(f"  {n}: IF={a:.4f} | AE={b:.4f} | Benford={c:.4f} | Unif.media={d_:.4f} | Unif.pond={e:.4f}")

    stat, p = friedmanchisquare(medias_if, medias_ae, medias_benford, medias_uni_media, medias_uni_pond)
    print(f"\nFriedman: estatistica={stat:.4f} | p-valor={p:.4f} | n_datasets={len(nomes)}")
    print("AVISO: com apenas 4 datasets, o Friedman (assim como o Wilcoxon) tem poder "
          "estatistico muito limitado, ler como tendencia/tamanho de efeito, nao "
          "como evidencia forte de significancia.")

    resultado = {
        "tipo": "friedman_entre_datasets",
        "datasets": nomes,
        "f1_medio_isolation_forest": medias_if,
        "f1_medio_autoencoder": medias_ae,
        "f1_medio_benford": medias_benford,
        "f1_medio_unificado_media": medias_uni_media,
        "f1_medio_unificado_ponderado": medias_uni_pond,
        "statistic": float(stat),
        "p_valor": float(p),
    }
    append_result_to_jsonl(RESULTS_PATH, resultado)
    return resultado


def resumo_correcao_multipla():
    """Correcao para multiplas comparacoes (TCC1, validade de conclusao)
    sobre TODAS as linhas comparacao_cv ja salvas (4 datasets x 8
    comparacoes). Familia = o experimento inteiro, a escolha mais
    conservadora, porque as conclusoes do TCC atravessam os datasets.
    Wilcoxon e bootstrap sao corrigidos separadamente (sao dois testes da
    mesma hipotese, nao hipoteses diferentes). BH e a decisao principal;
    Bonferroni fica como referencia. Se um dataset foi rodado mais de uma
    vez, vale a ultima execucao de cada comparacao."""
    import json
    from fakenumdetect.avaliacao.ModuleCorrecaoMultipla import corrigir_pvalores

    ultimas = {}
    with open(RESULTS_PATH, encoding="utf-8") as f:
        for linha in f:
            d = json.loads(linha)
            if d.get("tipo") == "comparacao_cv":
                ultimas[(d["dataset"], d["metodo_a"], d["metodo_b"])] = d
    faltando = [n for n in CONFIGS if n not in {k[0] for k in ultimas}]
    if faltando:
        raise ValueError(f"Faltam resultados para: {faltando}. Rode cada dataset antes.")

    chaves = list(ultimas)
    comparacoes = [{"dataset": k[0], "metodo_a": k[1], "metodo_b": k[2]} for k in chaves]
    resumo_testes = {}
    for teste in ("wilcoxon", "bootstrap_sobre_folds"):
        p = [ultimas[k][teste]["p_valor"] for k in chaves]
        bh, bonf = corrigir_pvalores(p, metodo="bh"), corrigir_pvalores(p, metodo="bonferroni")
        for c, pv, pb, rb, pf, rf in zip(comparacoes, p, bh["p_ajustado"], bh["rejeitado"],
                                         bonf["p_ajustado"], bonf["rejeitado"]):
            c[teste] = {"p_valor": float(pv), "p_bh": float(pb), "rejeitado_bh": bool(rb),
                        "p_bonferroni": float(pf), "rejeitado_bonferroni": bool(rf)}
        resumo_testes[teste] = {"sem_correcao": int(sum(x < 0.05 for x in p)),
                                "bh": int(sum(bh["rejeitado"])), "bonferroni": int(sum(bonf["rejeitado"]))}

    print(f"\n{'=' * 70}\nCorrecao para multiplas comparacoes ({len(chaves)} comparacoes, alpha=0,05)\n{'=' * 70}")
    for teste, r in resumo_testes.items():
        print(f"  {teste}: significativas sem correcao={r['sem_correcao']} | BH={r['bh']} | Bonferroni={r['bonferroni']}")
    for c in comparacoes:
        w, b = c["wilcoxon"], c["bootstrap_sobre_folds"]
        print(f"  {c['dataset'][:16]:16s} {c['metodo_b']:20s} x {c['metodo_a']:18s} "
              f"W p={w['p_valor']:.4f} BH={w['p_bh']:.4f} | boot p={b['p_valor']:.4f} BH={b['p_bh']:.4f}")

    resultado = {"tipo": "correcao_multipla_cv", "alpha": 0.05, "familia": "todas as comparacoes_cv",
                 "n_comparacoes": len(chaves), "resumo": resumo_testes, "comparacoes": comparacoes}
    append_result_to_jsonl(RESULTS_PATH, resultado)
    return resultado


def _folds_por_dataset(caminho):
    """F1 por fold (ultima execucao de cada fold) de um arquivo de resultados."""
    import json
    folds = {}
    with open(caminho, encoding="utf-8") as f:
        for linha in f:
            d = json.loads(linha)
            if d.get("tipo") == "fold_individual":
                folds.setdefault(d["dataset"], {})[d["fold"]] = d
    return folds


def resumo_aplicabilidade():
    """Compara, fold a fold (mesmos folds e sementes), o score unificado
    com a regra de aplicabilidade (APLICABILIDADE_PATH) e sem ela
    (RESULTS_PATH, estudo principal), para a media simples e a media
    ponderada. Familia = 4 datasets x 2 combinacoes; Wilcoxon e bootstrap
    corrigidos por BH separadamente, como no estudo principal."""
    from fakenumdetect.avaliacao.ModuleCorrecaoMultipla import corrigir_pvalores

    sem, com = _folds_por_dataset(RESULTS_PATH), _folds_por_dataset(APLICABILIDADE_PATH)
    faltando = [n for n in CONFIGS if n not in com]
    if faltando:
        raise ValueError(f"Faltam resultados com a regra para: {faltando}.")
    comparacoes = []
    for nome in CONFIGS:
        ids = sorted(com[nome])
        assert ids == sorted(sem[nome]), f"folds diferentes em {nome}"
        metodos = sorted({tuple(com[nome][i]["metodos_unificado"]) for i in ids})
        for comb in ("unificado_media", "unificado_ponderado"):
            a = [sem[nome][i][f"f1_{comb}"] for i in ids]
            b = [com[nome][i][f"f1_{comb}"] for i in ids]
            wilc = wilcoxon_paired_datasets(a, b, dataset_names=[f"fold_{i}" for i in ids])
            boot = bootstrap_paired_values(a, b, n_bootstrap=10000, random_state=42)
            comparacoes.append({"dataset": nome, "combinacao": comb, "n_folds": len(ids),
                                "f1_sem_regra": float(np.mean(a)), "f1_com_regra": float(np.mean(b)),
                                "pr_auc_sem_regra": float(np.mean([sem[nome][i][f"pr_auc_{comb}"] for i in ids])),
                                "pr_auc_com_regra": float(np.mean([com[nome][i][f"pr_auc_{comb}"] for i in ids])),
                                "metodos_com_regra": [list(m) for m in metodos],
                                "wilcoxon": wilc, "bootstrap_sobre_folds": boot})
    for teste in ("wilcoxon", "bootstrap_sobre_folds"):
        bh = corrigir_pvalores([c[teste]["p_valor"] for c in comparacoes], metodo="bh")
        for c, pb, rb in zip(comparacoes, bh["p_ajustado"], bh["rejeitado"]):
            c[teste]["p_bh"], c[teste]["rejeitado_bh"] = float(pb), bool(rb)

    print(f"\n{'=' * 70}\nScore unificado com x sem a regra de aplicabilidade (F1 medio)\n{'=' * 70}")
    for c in comparacoes:
        print(f"  {c['dataset'][:16]:16s} {c['combinacao']:20s} sem={c['f1_sem_regra']:.4f} com={c['f1_com_regra']:.4f} "
              f"dif={c['bootstrap_sobre_folds']['diff_medio']:+.4f} "
              f"IC=[{c['bootstrap_sobre_folds']['ci_low']:+.4f}; {c['bootstrap_sobre_folds']['ci_high']:+.4f}] "
              f"pW_BH={c['wilcoxon']['p_bh']:.4f} pB_BH={c['bootstrap_sobre_folds']['p_bh']:.4f} "
              f"| tecnicas com a regra: {c['metodos_com_regra']}")
    resultado = {"tipo": "comparacao_aplicabilidade", "alpha": 0.05, "n_comparacoes": len(comparacoes),
                 "comparacoes": comparacoes}
    append_result_to_jsonl(APLICABILIDADE_PATH, resultado)
    return resultado


METODOS_SEMENTES = ['isolation_forest', 'autoencoder', 'benford', 'unificado_media', 'unificado_ponderado', 'ensemble_logistico', 'ensemble_mlp']
METRICAS_SEMENTES = ("f1", "pr_auc", "mcc", "especificidade")


def _medias_por_semente(caminho=SEMENTES_PATH):
    """{dataset: {semente: {metrica_metodo: media entre os folds}}}, com a
    ultima execucao de cada (dataset, semente, fold)."""
    import json
    folds = {}
    with open(caminho, encoding="utf-8") as f:
        for linha in f:
            d = json.loads(linha)
            if d.get("tipo") == "fold_individual":
                folds[(d["dataset"], d["semente"], d["fold"])] = d
    medias = {}
    for (ds, sem, _), d in folds.items():
        medias.setdefault(ds, {}).setdefault(sem, []).append(d)
    return {ds: {sem: {f"{mt}_{m}": float(np.mean([d[f"{mt}_{m}"] for d in lista]))
                       for mt in METRICAS_SEMENTES for m in METODOS_SEMENTES}
                 for sem, lista in por_sem.items()}
            for ds, por_sem in medias.items()}


def resumo_sementes():
    """Media e desvio entre as sementes, e Wilcoxon pareado do score
    unificado contra cada tecnica (unidade: base x semente), com BH."""
    from fakenumdetect.avaliacao.ModuleCorrecaoMultipla import corrigir_pvalores

    medias = _medias_por_semente()
    faltando = [n for n in CONFIGS if n not in medias or sorted(medias[n]) != SEMENTES]
    if faltando:
        raise ValueError(f"Faltam sementes para: {faltando}.")
    por_dataset = {}
    for ds in CONFIGS:
        por_dataset[ds] = {chave: {"media": float(np.mean([medias[ds][s][chave] for s in SEMENTES])),
                                   "desvio": float(np.std([medias[ds][s][chave] for s in SEMENTES], ddof=1))}
                           for chave in medias[ds][SEMENTES[0]]}
        print(f"\n{ds} (media +/- desvio entre {len(SEMENTES)} sementes)")
        for m in METODOS_SEMENTES:
            print(f"  {m:20s} " + "  ".join(f"{mt}={por_dataset[ds][f'{mt}_{m}']['media']:.3f}+/-"
                                             f"{por_dataset[ds][f'{mt}_{m}']['desvio']:.3f}" for mt in METRICAS_SEMENTES))

    unidades = [(ds, s) for ds in CONFIGS for s in SEMENTES]
    comparacoes = []
    for mt in ("f1", "pr_auc"):
        for unif in ("unificado_media", "unificado_ponderado"):
            for tec in ("isolation_forest", "autoencoder", "benford"):
                a = [medias[ds][s][f"{mt}_{tec}"] for ds, s in unidades]
                b = [medias[ds][s][f"{mt}_{unif}"] for ds, s in unidades]
                wilc = wilcoxon_paired_datasets(a, b, dataset_names=[f"{ds}_s{s}" for ds, s in unidades])
                comparacoes.append({"metrica": mt, "unificado": unif, "tecnica": tec, "n_pares": len(unidades),
                                    "diferenca_media": float(np.mean(np.array(b) - np.array(a))),
                                    "unificado_maior_em": int(np.sum(np.array(b) > np.array(a))),
                                    "wilcoxon": wilc})
    bh = corrigir_pvalores([c["wilcoxon"]["p_valor"] for c in comparacoes], metodo="bh")
    print(f"\nWilcoxon pareado (unidade base x semente, {len(unidades)} pares), BH sobre {len(comparacoes)} comparacoes")
    for c, pb, rej in zip(comparacoes, bh["p_ajustado"], bh["rejeitado"]):
        c["wilcoxon"]["p_bh"], c["wilcoxon"]["rejeitado_bh"] = float(pb), bool(rej)
        print(f"  {c['metrica']:6s} {c['unificado']:20s} x {c['tecnica']:17s} dif={c['diferenca_media']:+.4f} "
              f"unif maior em {c['unificado_maior_em']}/{c['n_pares']} p={c['wilcoxon']['p_valor']:.4g} p_BH={pb:.4g}")
    resultado = {"tipo": "resumo_sementes", "sementes": SEMENTES, "por_dataset": por_dataset,
                 "comparacoes": comparacoes}
    append_result_to_jsonl(SEMENTES_PATH, resultado)
    return resultado


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    arg = sys.argv[1]
    if arg == "friedman":
        resumo_friedman()
    elif arg == "correcao":
        resumo_correcao_multipla()
    elif arg == "aplicabilidade":
        rodar_dataset(sys.argv[2], results_path=APLICABILIDADE_PATH, aplicabilidade=True)
    elif arg == "resumo_aplicabilidade":
        resumo_aplicabilidade()
    elif arg == "sementes":
        for semente in SEMENTES:
            print(f"\n######## semente {semente} ########")
            rodar_dataset(sys.argv[2], results_path=SEMENTES_PATH, semente=semente)
    elif arg == "resumo_sementes":
        resumo_sementes()
    else:
        rodar_dataset(arg)
