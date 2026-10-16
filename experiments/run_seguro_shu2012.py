"""
run_seguro_shu2012.py

Validacao com FABRICACAO REAL: dados do seguro do Study 3 de Shu et al.
(2012, PNAS), retratado em 2021 (Data Colada #98). Ver
ModuleLoaderShu2012 para a origem dos rotulos e a licenca.

Pre-requisito: `datasets/seguro_shu2012/DrivingdataAll with font.xlsx`,
do ResearchBox #336 (https://researchbox.org/336).

(A) colunas: analise por coluna sobre 16 colunas com verdade conhecida
    (4 genuinas: baseline Calibri dos carros 1 a 4; 12 fabricadas:
    baseline Cambria, update e milhas rodadas). Mesmos parametros padrao
    da biblioteca (BH, alpha 0,05, regras de aplicabilidade), nenhum
    limiar ajustado a este dataset. Os dois criterios sao reportados.

(B) registro: o mesmo protocolo de validacao cruzada dos 4 datasets
    (run_kfold_comparacao.rodar_dataset), com rotulo Cambria e features
    baseline_car1 e update_car1 (o carro 1 nunca e vazio). Decisoes
    declaradas:
      - os registros Cambria sao subamostrados a 1/3 dos Calibri
        (prevalencia de 25%, semente 42): com 50%, a fatia de calibracao
        balanceada consumiria todos os registros originais e o treino
        ficaria vazio;
      - hiperparametros escolhidos numa divisao unica, como nos demais
        datasets (grade do IF, grade do AE e lambda por
        choose_sparsity_lambda), e reusados nos folds;
      - resultados em arquivo proprio: este dataset NAO entra no Friedman
        nem na correcao multipla do estudo principal.
    Expectativa registrada antes de rodar: os registros Cambria sao quase
    copias de registros Calibri, e nenhuma tecnica do projeto procura
    duplicatas; um resultado perto do acaso e plausivel.

Uso:
    python experiments/run_seguro_shu2012.py colunas
    python experiments/run_seguro_shu2012.py registro
"""

import json
import os
import sys

import numpy as np
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from fakenumdetect.preprocessamento.ModuleLoaderShu2012 import load_shu2012, colunas_com_verdade
from fakenumdetect.preprocessamento.ModuleDatasetBundle import DatasetBundle, split_normal_anomaly
from fakenumdetect.estatisticas.ModuleAnaliseColunas import analisar_colunas, CRITERIOS
from fakenumdetect.ml.ModuleIsolationForest import calibrate_isolation_forest
from fakenumdetect.ml.ModuleAutoencoder import calibrate_autoencoder, choose_sparsity_lambda
from fakenumdetect.avaliacao.ModuleMetricas import append_result_to_jsonl

HERE = os.path.dirname(__file__)
CAMINHO = os.path.join(HERE, "..", "datasets", "seguro_shu2012", "DrivingdataAll with font.xlsx")
RESULTS_PATH = os.path.join(HERE, "..", "results", "results_seguro_shu2012.jsonl")
RESULTS_KFOLD = os.path.join(HERE, "..", "results", "results_seguro_shu2012_kfold.jsonl")
FEATURES_REGISTRO = ["baseline_car1", "update_car1"]
FRACAO_CAMBRIA = 1 / 3
IF_GRID = {"n_estimators": [50, 100, 200], "contamination": [0.05, 0.1, 0.2]}
AE_GRID = {"hidden_cap": [8], "dropout": [0.0, 0.1, 0.2]}  # com 2 features, hidden_cap acima de 8 nao muda a rede


def _carregar(**kw):
    if not os.path.exists(CAMINHO):
        raise FileNotFoundError(f"{CAMINHO} nao encontrado; baixe do ResearchBox #336 (ver docstring).")
    return load_shu2012(CAMINHO, name="shu2012", **kw)


def rodar_colunas():
    cols = colunas_com_verdade(_carregar())
    n_max = max(len(c["valores"]) for c in cols)
    X = np.full((n_max, len(cols)), np.nan)
    for j, c in enumerate(cols):
        X[: len(c["valores"]), j] = c["valores"]  # colunas de tamanhos diferentes; NaN e ignorado
    nomes = [c["nome"] for c in cols]

    for criterio in CRITERIOS:
        r = analisar_colunas(X, nomes, correcao="bh", criterio=criterio)
        print(f"\n== criterio={criterio} (BH, {r['n_testes']} testes)")
        linhas = []
        for c, res in zip(cols, r["colunas"]):
            b, t = res["benford"], res["terminacao"]
            linha = {
                "nome": c["nome"], "fabricada": c["fabricada"], "origem": c["origem"], "n": int(len(c["valores"])),
                "termina_0_ou_5": float(np.mean(c["valores"] % 5 == 0)),
                "benford": {k: b.get(k) for k in ("aplicavel", "motivo", "ordens_grandeza", "p_ajustado", "mad",
                                                  "conformidade", "sinalizado")},
                "terminacao": {k: t.get(k) for k in ("aplicavel", "motivo", "p_ajustado", "mad",
                                                     "excesso_redondos", "sinalizado")},
                "suspeita": res["suspeita"],
            }
            linhas.append(linha)
            def fmt(d):
                if not d["aplicavel"]:
                    return f"n/a ({d['ordens_grandeza']:.3f} ordens)" if d.get("ordens_grandeza") is not None else "n/a"
                return f"{'SIN' if d['sinalizado'] else 'ok '} MAD={d['mad']:.4f}"
            print(f"  {'FAB' if c['fabricada'] else 'GEN'} {c['nome']:26s} n={linha['n']:5d} 0/5={linha['termina_0_ou_5']:.3f} | "
                  f"Benford {fmt(b):22s} | Terminacao {fmt(t):20s} excesso 0/5={t.get('excesso_redondos', float('nan')):+.3f}"
                  f" -> {'SUSPEITA' if res['suspeita'] else '-'}")
        fab = [l for l in linhas if l["fabricada"]]
        gen = [l for l in linhas if not l["fabricada"]]
        resumo = {"fabricadas_sinalizadas": sum(l["suspeita"] for l in fab), "n_fabricadas": len(fab),
                  "genuinas_sinalizadas": sum(l["suspeita"] for l in gen), "n_genuinas": len(gen)}
        print(f"  -> fabricadas sinalizadas {resumo['fabricadas_sinalizadas']}/{resumo['n_fabricadas']} | "
              f"genuinas sinalizadas {resumo['genuinas_sinalizadas']}/{resumo['n_genuinas']}")
        append_result_to_jsonl(RESULTS_PATH, {"tipo": "colunas_verdade_conhecida", "criterio": criterio,
                                              "correcao": "bh", "alpha": 0.05, "resumo": resumo, "colunas": linhas})


def dados_registro():
    """X e y do nivel de registro: todos os Calibri e os Cambria
    subamostrados a FRACAO_CAMBRIA (semente 42). Usado tambem por
    run_terminacao_registro.py."""
    completo = _carregar(colunas=FEATURES_REGISTRO)
    rng = np.random.default_rng(42)
    originais = np.flatnonzero(completo.y == 0)
    fabricados = rng.choice(np.flatnonzero(completo.y == 1), size=int(round(FRACAO_CAMBRIA * len(originais))),
                            replace=False)
    manter = np.sort(np.concatenate([originais, fabricados]))
    return completo.X[manter], completo.y[manter]


def rodar_registro():
    from run_kfold_comparacao import rodar_dataset

    X, y = dados_registro()
    print(f"Registros: {len(y)} ({int((y == 0).sum())} Calibri + {int(y.sum())} Cambria, prevalencia {y.mean():.3f})")

    # hiperparametros numa divisao unica (so inliers em treino/validacao)
    tr, va, te = split_normal_anomaly(len(y), y=y, ratios=(0.6, 0.2, 0.2), random_state=42)
    if_params = calibrate_isolation_forest(X[tr], X[va], param_grid=IF_GRID)["params"]
    scaler = StandardScaler()
    X_tr_s, X_va_s = scaler.fit_transform(X[tr]), scaler.transform(X[va])
    ae_params = calibrate_autoencoder(X_tr_s, X_va_s, param_grid=AE_GRID)["params"]
    ae_params = {k: v for k, v in ae_params.items() if k != "sparsity_lambda"}
    lam = choose_sparsity_lambda(X_tr_s, X_va_s, params=ae_params)["sparsity_lambda"]
    config = {"if_params": if_params, "ae_param_grid": {k: [v] for k, v in ae_params.items()},
              "ae_epochs": 100, "ae_patience": 10, "ae_sparsity_lambda": lam, "n_splits": 10}
    print(f"Hiperparametros escolhidos: IF={if_params} | AE={ae_params} | lambda={lam}")

    bundle = DatasetBundle(name="shu2012", X=X, y=y, feature_names=FEATURES_REGISTRO,
                           train_idx=tr, val_idx=va, test_idx=te)
    if os.path.exists(RESULTS_KFOLD):
        os.remove(RESULTS_KFOLD)  # arquivo proprio deste experimento, refeito a cada execucao
    medias = rodar_dataset("shu2012", config=config, bundle=bundle, results_path=RESULTS_KFOLD)

    pr_auc = {}
    for l in open(RESULTS_KFOLD, encoding="utf-8"):
        d = json.loads(l)
        if d.get("tipo") == "fold_individual":
            for k, v in d.items():
                if k.startswith("pr_auc_"):
                    pr_auc.setdefault(k[7:], []).append(v)
    p = float(y.mean())
    referencias = {"prevalencia": p, "f1_sinalizar_tudo": 2 * p / (1 + p), "pr_auc_aleatorio": p}
    print(f"\nReferencias do acaso: F1 sinalizando tudo = {referencias['f1_sinalizar_tudo']:.3f} | "
          f"PR-AUC aleatorio = {p:.3f}")
    for m, v in pr_auc.items():
        print(f"  PR-AUC medio {m:22s} = {np.mean(v):.3f}")
    append_result_to_jsonl(RESULTS_PATH, {
        "tipo": "registro_kfold", "features": FEATURES_REGISTRO, "fracao_cambria": FRACAO_CAMBRIA,
        "n_registros": int(len(y)), "n_fabricados": int(y.sum()), "config": config,
        "f1_medios": medias, "pr_auc_medios": {m: float(np.mean(v)) for m, v in pr_auc.items()},
        "referencias_acaso": referencias,
    })


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("colunas", "registro"):
        print(__doc__)
        sys.exit(1)
    rodar_colunas() if sys.argv[1] == "colunas" else rodar_registro()
