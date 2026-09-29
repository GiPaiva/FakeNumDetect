"""
run_analise_colunas.py

Experimento da analise por coluna (ModuleAnaliseColunas) com correcao
para multiplas comparacoes (ModuleCorrecaoMultipla). Duas partes:

PARTE 1 (`descritivo`): aplica a analise aos 4 datasets reais, sem
alteracao, e conta colunas aplicaveis e colunas sinalizadas sem
correcao, com Bonferroni e com BH. Roda tambem SEM as regras de
aplicabilidade, para medir o alarme falso em massa que elas evitam.
Nenhum dos datasets tem rotulo de fabricacao por coluna, entao aqui
nao ha "acerto": colunas sinalizadas em dados presumidamente genuinos
sao, na leitura mais provavel, falsos positivos.

PARTE 2 (`injecao`): fabricacao SIMULADA em dado REAL, no JarFraud (o
unico dataset com colunas aptas a Benford e Terminacao). Em cada
repeticao, sorteia 5 colunas aptas aos dois testes e substitui uma
fracao dos valores por valores fabricados de um de dois tipos:
  - "inventado": uniforme entre os percentis 1 e 99 da coluna (um
    humano "chutando" valores plausiveis; quebra Benford);
  - "arredondado": o valor real arredondado para a centena (quebra a
    Terminacao).
Mede sensibilidade (colunas fabricadas sinalizadas) e taxa de falso
positivo (colunas intactas sinalizadas), para nenhuma correcao,
Bonferroni e BH, em dois tamanhos: amostra de 5000 linhas e dataset
completo (~126 mil), para medir o excesso de poder do qui-quadrado.

As duas partes sao avaliadas com os DOIS criterios de decisao de
ModuleAnaliseColunas: "p" (so p-valor corrigido) e "p_e_mad" (p-valor
corrigido E MAD acima do limite de "nonconformity", LIMIAR_MAD).

Eficiencia: as colunas intactas nao mudam entre repeticoes, entao seus
p-valores e MADs sao calculados uma vez; a cada repeticao so as 5
colunas fabricadas sao reanalisadas, e a correcao e aplicada sobre a
lista completa de p-valores (mesmo procedimento de `analisar_colunas`).

Uso:
    python experiments/run_analise_colunas.py descritivo
    python experiments/run_analise_colunas.py injecao
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import run_sensibilidade_pesos as base
from fakenumdetect.estatisticas.ModuleAnaliseColunas import (
    analisar_colunas,
    TESTES_COM_PVALOR,
    LIMIAR_MAD,
    CRITERIOS,
)
from fakenumdetect.avaliacao.ModuleCorrecaoMultipla import corrigir_pvalores
from fakenumdetect.avaliacao.ModuleMetricas import append_result_to_jsonl

RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "results_analise_colunas.jsonl")
DATASETS = ["4_breastw", "AcademicAnomaly", "fakedata_real_experiment", "jarfraud_full_experiment_clean"]
CORRECOES = ["nenhuma", "bonferroni", "bh"]
FRACOES = [0.01, 0.05, 0.10, 0.25, 0.50]
TIPOS = ["inventado", "arredondado"]
N_REPETICOES = 20
N_COLUNAS_FABRICADAS = 5
SEM_REGRAS = {"min_valores": 1, "min_ordens_benford": 0.0, "min_abs_terminacao": 0.0}


def _nomes(bundle):
    nomes = getattr(bundle, "feature_names", None)
    return list(nomes) if nomes is not None else [f"col{j}" for j in range(bundle.X.shape[1])]


def _testes_brutos(X, nomes, **kw):
    """{(nome, teste): (p, mad)} para os testes aplicaveis de cada coluna."""
    r = analisar_colunas(X, nomes, correcao="nenhuma", **kw)
    return {(c["nome"], t): (c[t]["p_valor"], c[t]["mad"])
            for c in r["colunas"] for t in TESTES_COM_PVALOR if c[t]["aplicavel"]}, r


def _suspeitas(testes, correcao, criterio):
    """Colunas suspeitas: mesma regra de `analisar_colunas`."""
    chaves = list(testes)
    rej = corrigir_pvalores([testes[k][0] for k in chaves], metodo=correcao)["rejeitado"]
    return {k[0] for k, r in zip(chaves, rej)
            if r and (criterio == "p" or testes[k][1] >= LIMIAR_MAD[k[1]])}


def parte_descritiva():
    for ds in DATASETS:
        bundle = base._carregar_bundle(ds)
        X, nomes = bundle.X, _nomes(bundle)
        linha = {"tipo": "descritivo", "dataset": ds, "n_registros": int(X.shape[0]), "n_colunas": int(X.shape[1])}
        for rotulo, kw in [("com_regras", {}), ("sem_regras", SEM_REGRAS)]:
            testes, bruto = _testes_brutos(X, nomes, **kw)
            info = {
                "n_benford_aplicavel": sum(c["benford"]["aplicavel"] for c in bruto["colunas"]),
                "n_terminacao_aplicavel": sum(c["terminacao"]["aplicavel"] for c in bruto["colunas"]),
                "n_testes": len(testes),
            }
            for criterio in CRITERIOS:
                for corr in CORRECOES:
                    susp = sorted(_suspeitas(testes, corr, criterio))
                    info[f"suspeitas_{criterio}_{corr}"] = len(susp)
                    if rotulo == "com_regras" and corr == "bh":
                        info[f"colunas_suspeitas_{criterio}_bh"] = susp
            if rotulo == "com_regras":
                mads = [c["benford"]["mad"] for c in bruto["colunas"] if c["benford"]["aplicavel"]]
                info["benford_mad_mediano"] = float(np.median(mads)) if mads else None
            linha[rotulo] = info
            print(f"{ds} [{rotulo}] colunas={X.shape[1]} | aplicaveis B={info['n_benford_aplicavel']} "
                  f"T={info['n_terminacao_aplicavel']} | " + " | ".join(
                      f"{crit}: " + " ".join(f"{corr}={info[f'suspeitas_{crit}_{corr}']}" for corr in CORRECOES)
                      for crit in CRITERIOS))
        append_result_to_jsonl(RESULTS_PATH, linha)


def _fabricar(col, fracao, tipo, rng):
    col = col.copy()
    idx = rng.choice(len(col), size=max(1, int(round(fracao * len(col)))), replace=False)
    if tipo == "inventado":
        lo, hi = np.percentile(col[col > 0], [1, 99])
        col[idx] = rng.uniform(lo, hi, size=len(idx))
    else:
        col[idx] = np.round(col[idx], -2)
    return col


def parte_injecao():
    bundle = base._carregar_bundle("jarfraud_full_experiment_clean")
    X_full, nomes = bundle.X, _nomes(bundle)
    amostra = np.random.default_rng(42).choice(len(X_full), size=5000, replace=False)

    for tamanho, X in [("amostra_5000", X_full[amostra]), ("completo", X_full)]:
        t_intactos, bruto = _testes_brutos(X, nomes)
        aptas = [c["nome"] for c in bruto["colunas"] if c["benford"]["aplicavel"] and c["terminacao"]["aplicavel"]]
        com_teste = [c["nome"] for c in bruto["colunas"] if c["benford"]["aplicavel"] or c["terminacao"]["aplicavel"]]
        print(f"\n{tamanho}: {len(X)} linhas | {len(aptas)} colunas aptas aos dois testes | {len(t_intactos)} p-valores")

        for tipo in TIPOS:
            for fracao in FRACOES:
                acum = {(crit, corr): {"sens": [], "fpr": [], "fdr": []} for crit in CRITERIOS for corr in CORRECOES}
                for rep in range(N_REPETICOES):
                    rng = np.random.default_rng(1000 * rep + int(fracao * 100))
                    fabricadas = list(rng.choice(aptas, size=N_COLUNAS_FABRICADAS, replace=False))
                    js = [nomes.index(n) for n in fabricadas]
                    Xf = np.column_stack([_fabricar(X[:, j], fracao, tipo, rng) for j in js])
                    t_fab, _ = _testes_brutos(Xf, fabricadas)
                    testes = {k: v for k, v in t_intactos.items() if k[0] not in fabricadas}
                    testes.update(t_fab)
                    n_intactas = len(set(com_teste) - set(fabricadas))
                    for (crit, corr), a in acum.items():
                        susp = _suspeitas(testes, corr, crit)
                        tp = len(susp & set(fabricadas))
                        fp = len(susp - set(fabricadas))
                        a["sens"].append(tp / len(fabricadas))
                        a["fpr"].append(fp / n_intactas)
                        a["fdr"].append(fp / (tp + fp) if tp + fp else 0.0)

                linha = {"tipo": "injecao", "tamanho": tamanho, "n_linhas": int(len(X)),
                         "fabricacao": tipo, "fracao": fracao, "n_repeticoes": N_REPETICOES,
                         "n_colunas_fabricadas": N_COLUNAS_FABRICADAS, "n_colunas_com_teste": len(com_teste)}
                for crit in CRITERIOS:
                    linha[crit] = {corr: {m: float(np.mean(v)) for m, v in acum[(crit, corr)].items()}
                                   for corr in CORRECOES}
                print(f"  {tipo:11s} {fracao:4.0%} | " + " | ".join(
                    f"{crit}/{corr}: sens={linha[crit][corr]['sens']:.2f} fpr={linha[crit][corr]['fpr']:.3f}"
                    for crit in CRITERIOS for corr in ("bonferroni", "bh")))
                append_result_to_jsonl(RESULTS_PATH, linha)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("descritivo", "injecao"):
        print(__doc__)
        sys.exit(1)
    parte_descritiva() if sys.argv[1] == "descritivo" else parte_injecao()
