"""
run_terminacao_registro.py

Avaliacao da terminacao de digitos POR REGISTRO
(ModuleTerminacaoDigitos.terminacao_record_suspicion_score), no mesmo
protocolo da validacao cruzada do estudo principal
(run_kfold_comparacao.py): mesmos folds (semente 42), referencia no
treino do fold, limiar no percentil 95 da validacao, metricas no teste.
O Benford por registro e recalculado nos mesmos folds, como comparacao e
como conferencia de que os folds sao os do estudo principal.

Bases: as 4 do estudo principal e o seguro (Shu et al., 2012, unica base
com fabricacao real). A terminacao so se aplica a colunas com pelo menos
100 valores com |x| >= 1000 na referencia (a mesma regra da analise por
coluna); quando nenhuma coluna se aplica, o motivo e registrado e a base
nao e avaliada.

Expectativa registrada antes de rodar:
  - 4_breastw e FakeData: nao se aplica (notas de 1 a 10; valores < 1);
  - AcademicAnomaly: uma coluna aplicavel, score com no maximo 10
    valores distintos; resultado incerto, provavelmente fraco;
  - JarFraud: perto do acaso; a fraude contabil (AAER) nao e numero
    digitado inventado, e so cerca de 27% dos registros tem algum valor
    com |x| >= 1000 (os demais recebem score 0);
  - seguro: algum sinal acima do acaso; as leituras genuinas (Calibri)
    tem excesso de finais 0 e 5 (arredondamento humano), e as fabricadas
    (Cambria, copia + acrescimo aleatorio) tem finais uniformes. O score
    compara com a referencia genuina, entao a FALTA de numeros redondos
    tambem conta. Com 2 colunas, o score e grosseiro.

Uso:
    python experiments/run_terminacao_registro.py <base>
    bases: 4_breastw, AcademicAnomaly, fakedata_real_experiment,
           jarfraud_full_experiment_clean, shu2012
    python experiments/run_terminacao_registro.py resumo

O `resumo` testa, nas bases avaliadas, se o PR-AUC da terminacao fica
acima do acaso (a prevalencia do teste) e se difere do Benford, por
Wilcoxon pareado com o fold como unidade, com BH sobre todas as
comparacoes, e grava uma linha `resumo_geral`.
"""

import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from fakenumdetect.preprocessamento.ModuleDatasetBundle import generate_kfold_semi_supervised
from fakenumdetect.estatisticas.ModuleBenford import benford_record_suspicion_score
from fakenumdetect.estatisticas.ModuleTerminacaoDigitos import terminacao_record_suspicion_score
from fakenumdetect.avaliacao.ModuleMetricas import evaluate, append_result_to_jsonl
from fakenumdetect.avaliacao.ModuleCorrecaoMultipla import corrigir_pvalores
from fakenumdetect.ModuleExcecoes import InsufficientDataError

RESULTS_PATH = os.path.join(HERE, "..", "results", "results_terminacao_registro.jsonl")
BASES = ("4_breastw", "AcademicAnomaly", "fakedata_real_experiment", "jarfraud_full_experiment_clean", "shu2012")
METRICAS = ("f1", "pr_auc", "mcc", "specificity")
N_SPLITS_SEGURO = 10  # o mesmo de run_seguro_shu2012.py


def _dados(base):
    if base == "shu2012":
        from run_seguro_shu2012 import dados_registro
        X, y = dados_registro()
        return X, y, N_SPLITS_SEGURO
    from run_kfold_comparacao import CONFIGS, _carregar_bundle
    bundle = _carregar_bundle(base)
    return bundle.X, bundle.y, CONFIGS[base]["n_splits"]


def _resumir(valores):
    return {"media": float(np.mean(valores)), "desvio": float(np.std(valores, ddof=1))}


def rodar(base):
    X, y, n_splits = _dados(base)
    print(f"{base}: X {X.shape}, {int(y.sum())} anomalias, {n_splits} folds")
    folds = generate_kfold_semi_supervised(y, n_splits=n_splits, random_state=42, incluir_calibracao=True)

    por_fold = []
    for f in folds:
        X_train, X_val, X_test = X[f["train_idx"]], X[f["val_idx"]], X[f["test_idx"]]
        y_test = y[f["test_idx"]]
        try:
            term_val = terminacao_record_suspicion_score(X_val, X_train)
        except InsufficientDataError as erro:
            print(f"  nao se aplica: {erro}")
            append_result_to_jsonl(RESULTS_PATH, {"tipo": "nao_aplicavel", "dataset": base, "motivo": str(erro)})
            return None
        term_test = terminacao_record_suspicion_score(X_test, X_train)
        m_term = evaluate(y_test, term_test, threshold=float(np.percentile(term_val, 95)))

        benf_val = benford_record_suspicion_score(X_val)
        m_benf = evaluate(y_test, benford_record_suspicion_score(X_test),
                          threshold=float(np.percentile(benf_val, 95)))

        registro = {"tipo": "fold_individual", "dataset": base, "fold": f["fold"], "semente": 42,
                    "n_test": int(len(y_test)), "prevalencia_test": float(y_test.mean()),
                    "fracao_test_com_valor_elegivel": float(np.mean(term_test > 0)),
                    **{f"{mt}_terminacao": m_term[mt] for mt in METRICAS},
                    **{f"{mt}_benford": m_benf[mt] for mt in METRICAS}}
        append_result_to_jsonl(RESULTS_PATH, registro)
        por_fold.append(registro)
        print(f"  fold {f['fold']}: terminacao F1={m_term['f1']:.3f} PR-AUC={m_term['pr_auc']:.3f} | "
              f"benford F1={m_benf['f1']:.3f} PR-AUC={m_benf['pr_auc']:.3f} | "
              f"elegiveis {registro['fracao_test_com_valor_elegivel']:.2f}")

    resumo = {"tipo": "resumo_base", "dataset": base, "n_folds": len(por_fold),
              "prevalencia_test": _resumir([r["prevalencia_test"] for r in por_fold]),
              "fracao_test_com_valor_elegivel": _resumir([r["fracao_test_com_valor_elegivel"] for r in por_fold]),
              **{f"{mt}_{tec}": _resumir([r[f"{mt}_{tec}"] for r in por_fold])
                 for tec in ("terminacao", "benford") for mt in METRICAS}}
    append_result_to_jsonl(RESULTS_PATH, resumo)
    for tec in ("terminacao", "benford"):
        print(f"  {tec:10s} " + "  ".join(f"{mt}={resumo[f'{mt}_{tec}']['media']:.3f}+/-"
                                         f"{resumo[f'{mt}_{tec}']['desvio']:.3f}" for mt in METRICAS))
    print(f"  PR-AUC do acaso (prevalencia) = {resumo['prevalencia_test']['media']:.3f}")
    return resumo


def resumo():
    """Ultima linha de cada base (resumo_base ou nao_aplicavel) e os
    Wilcoxon (terminacao x acaso, terminacao x Benford), com BH."""
    ultimas, folds = {}, {}
    with open(RESULTS_PATH, encoding="utf-8") as f:
        for linha in f:
            d = json.loads(linha)
            if d["tipo"] in ("resumo_base", "nao_aplicavel"):
                ultimas[d["dataset"]] = d
            elif d["tipo"] == "fold_individual":
                folds[(d["dataset"], d["fold"])] = d
    for base in BASES:
        d = ultimas.get(base)
        if d is None:
            print(f"{base:32s} (nao rodado)")
        elif d["tipo"] == "nao_aplicavel":
            print(f"{base:32s} nao se aplica: {d['motivo']}")
        else:
            print(f"{base:32s} terminacao F1={d['f1_terminacao']['media']:.3f} PR-AUC={d['pr_auc_terminacao']['media']:.3f} "
                  f"| benford F1={d['f1_benford']['media']:.3f} PR-AUC={d['pr_auc_benford']['media']:.3f} "
                  f"| acaso {d['prevalencia_test']['media']:.3f}")

    comparacoes = []
    for base in BASES:
        if ultimas.get(base, {}).get("tipo") != "resumo_base":
            continue
        rs = [d for (b, _), d in sorted(folds.items()) if b == base]
        for contra, chave in (("acaso", "prevalencia_test"), ("benford", "pr_auc_benford")):
            dif = np.array([r["pr_auc_terminacao"] - r[chave] for r in rs])
            comparacoes.append({"dataset": base, "contra": contra, "n_folds": len(rs),
                                "diferenca_media": float(dif.mean()),
                                "terminacao_maior_em": int(np.sum(dif > 0)),
                                "p_valor": float(wilcoxon(dif).pvalue) if np.any(dif != 0) else 1.0})
    bh = corrigir_pvalores([c["p_valor"] for c in comparacoes], metodo="bh")
    print(f"\nWilcoxon pareado do PR-AUC (unidade: fold), BH sobre {len(comparacoes)} comparacoes")
    for c, pb, rej in zip(comparacoes, bh["p_ajustado"], bh["rejeitado"]):
        c["p_bh"], c["rejeitado_bh"] = float(pb), bool(rej)
        print(f"  {c['dataset']:32s} terminacao x {c['contra']:8s} dif={c['diferenca_media']:+.4f} "
              f"maior em {c['terminacao_maior_em']}/{c['n_folds']} p={c['p_valor']:.4f} p_BH={pb:.4f}")
    append_result_to_jsonl(RESULTS_PATH, {"tipo": "resumo_geral", "comparacoes": comparacoes,
                                          "por_base": {b: ultimas[b] for b in BASES if b in ultimas}})


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in BASES + ("resumo",):
        print(__doc__)
        sys.exit(1)
    resumo() if sys.argv[1] == "resumo" else rodar(sys.argv[1])
