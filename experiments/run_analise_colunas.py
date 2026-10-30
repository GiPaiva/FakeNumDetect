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
    humano "chutando" valores plausiveis; quebra Benford), arredondado
    para as mesmas casas decimais do valor real que substitui. Sem esse
    arredondamento, o valor inventado tinha cerca de 15 algarismos
    significativos, contra 5,3 dos reais, e a entropia de Shannon do
    laudo captava a diferenca de precisao, e nao a fabricacao;
  - "arredondado": o valor real arredondado para a centena (quebra a
    Terminacao).
Mede sensibilidade (colunas fabricadas sinalizadas) e taxa de falso
positivo (colunas intactas sinalizadas), para nenhuma correcao,
Bonferroni e BH, em dois tamanhos: amostra de 5000 linhas e dataset
completo (~126 mil), para medir o excesso de poder do qui-quadrado.

PARTE 3 (`z`): estatistica Z por digito do Benford (Nigrini, 2012),
que aponta QUAIS primeiros digitos se afastam do esperado. Nos 4
datasets, conta as colunas em que o Benford se aplica, as sinalizadas
e as que tem algum digito desviante (Z com BH entre os 9 digitos), e
guarda os digitos desviantes das sinalizadas. No seguro (Shu 2012),
guarda os digitos desviantes de cada coluna com verdade conhecida
(genuina ou fabricada). A Z e informativa e nao muda nenhuma decisao.

As partes 1 e 2 sao avaliadas com os DOIS criterios de decisao de
ModuleAnaliseColunas: "p" (so p-valor corrigido) e "p_e_mad" (p-valor
corrigido E MAD acima do limite de "nonconformity", LIMIAR_MAD).

Eficiencia: as colunas intactas nao mudam entre repeticoes, entao seus
p-valores e MADs sao calculados uma vez; a cada repeticao so as 5
colunas fabricadas sao reanalisadas, e a correcao e aplicada sobre a
lista completa de p-valores (mesmo procedimento de `analisar_colunas`).

Uso:
    python experiments/run_analise_colunas.py descritivo
    python experiments/run_analise_colunas.py injecao
    python experiments/run_analise_colunas.py z
    python experiments/run_analise_colunas.py tecnicas

PARTE 4 (`tecnicas`): aplicabilidade das sete tecnicas em cada base do
projeto (as 4, o seguro e a pizza), com o motivo, pelas regras ja
existentes na biblioteca, sem nenhuma regra nova.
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


def _casas_decimais(x):
    """Casas decimais com que o valor esta escrito (15 algarismos
    significativos, sem o ruido do ponto flutuante)."""
    texto = f"{float(x):.15g}"
    return len(texto.split(".")[1]) if "." in texto and "e" not in texto else 0


def _fabricar(col, fracao, tipo, rng):
    col = col.copy()
    idx = rng.choice(len(col), size=max(1, int(round(fracao * len(col)))), replace=False)
    if tipo == "inventado":
        lo, hi = np.percentile(col[col > 0], [1, 99])
        col[idx] = [round(v, _casas_decimais(x)) for v, x in zip(rng.uniform(lo, hi, size=len(idx)), col[idx])]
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


def _desviantes(benford):
    return [{"digito": d["digito"], "direcao": d["direcao"], "z": round(d["z"], 2)}
            for d in benford.get("digitos_desviantes", [])]


def parte_z():
    import run_seguro_shu2012 as seguro

    linha = {"tipo": "z_por_digito", "correcao_entre_digitos": "bh", "alpha": 0.05, "datasets": {}}
    for ds in DATASETS:
        bundle = base._carregar_bundle(ds)
        r = analisar_colunas(bundle.X, _nomes(bundle))
        aplic = [c for c in r["colunas"] if c["benford"]["aplicavel"]]
        info = {"n_benford_aplicavel": len(aplic),
                "n_sinalizadas": sum(c["benford"]["sinalizado"] for c in aplic),
                "n_com_digito_desviante": sum(bool(c["benford"]["digitos_desviantes"]) for c in aplic),
                "sinalizadas": [{"nome": c["nome"], "n": c["benford"]["n"], "mad": c["benford"]["mad"],
                                 "digitos_desviantes": _desviantes(c["benford"])}
                                for c in aplic if c["benford"]["sinalizado"]]}
        linha["datasets"][ds] = info
        print(f"{ds}: Benford aplicavel={info['n_benford_aplicavel']} sinalizadas={info['n_sinalizadas']} "
              f"com digito desviante={info['n_com_digito_desviante']}")
        for c in info["sinalizadas"]:
            print(f"   {c['nome']}: " + ", ".join(f"{d['digito']} ({d['direcao']})" for d in c["digitos_desviantes"]))

    cols = seguro.colunas_com_verdade(seguro._carregar())
    X = np.full((max(len(c["valores"]) for c in cols), len(cols)), np.nan)
    for j, c in enumerate(cols):
        X[: len(c["valores"]), j] = c["valores"]  # colunas de tamanhos diferentes; NaN e ignorado
    r = analisar_colunas(X, [c["nome"] for c in cols])
    linha["seguro_shu2012"] = []
    for c, res in zip(cols, r["colunas"]):
        b = res["benford"]
        if not b["aplicavel"]:
            continue
        linha["seguro_shu2012"].append({"nome": c["nome"], "fabricada": c["fabricada"], "n": b["n"],
                                        "sinalizado": b["sinalizado"], "digitos_desviantes": _desviantes(b)})
        print(f"seguro {'FAB' if c['fabricada'] else 'GEN'} {c['nome']}: "
              + ", ".join(f"{d['digito']} ({d['direcao']})" for d in _desviantes(b)))
    append_result_to_jsonl(RESULTS_PATH, linha)


MOTIVO_SO_PUBLICADAS = "exige médias e desvios publicados (com n e escala), e não registros brutos"
MOTIVO_SEM_BRUTOS = "só há estatísticas publicadas, sem registros brutos"


def _aplicabilidade_registros(X_registros, X_colunas):
    """As cinco tecnicas que olham dados brutos, com as regras da
    biblioteca: IF, AE e Benford por aplicabilidade_por_registro;
    terminacao, Benford por coluna e Shannon pelas regras do laudo."""
    from fakenumdetect.pontuacao.ModuleScoreUnificado import aplicabilidade_por_registro
    from fakenumdetect.pontuacao.ModuleLaudo import aplicabilidade_digitos

    ap = aplicabilidade_por_registro(X_registros)
    info = {m: {"aplicavel": ap[m]["aplicavel"], "motivo": ap[m]["motivo"]}
            for m in ("isolation_forest", "autoencoder")}
    d = X_colunas.shape[1]
    for tec in ("benford", "terminacao", "shannon"):
        res = [aplicabilidade_digitos(X_colunas[:, j], tec) for j in range(d)]
        aptas = sum(r["aplicavel"] for r in res)
        motivos = sorted({r["motivo"].split(" (")[0] for r in res if not r["aplicavel"]})
        info[tec] = {"aplicavel": aptas > 0, "colunas_aptas": aptas, "colunas": d,
                     "motivo": "" if aptas else "; ".join(motivos)}
    for tec in ("grim", "sprite"):
        info[tec] = {"aplicavel": False, "motivo": MOTIVO_SO_PUBLICADAS}
    return info


def parte_tecnicas():
    """Aplicabilidade das sete tecnicas em cada base do projeto, com o
    motivo, pelas regras da biblioteca (nenhuma regra nova). No seguro, as
    tecnicas por registro usam as 2 colunas avaliadas no nivel de registro
    e as de digitos usam as 16 colunas com verdade conhecida. Na pizza,
    so ha estatisticas publicadas."""
    import csv
    import run_seguro_shu2012 as seguro
    from run_grim_sprite_pizza import FIXTURE

    linha = {"tipo": "aplicabilidade_tecnicas", "bases": {}}
    for ds in DATASETS:
        bundle = base._carregar_bundle(ds)
        linha["bases"][ds] = {"n_registros": int(bundle.X.shape[0]), "n_colunas": int(bundle.X.shape[1]),
                              **_aplicabilidade_registros(bundle.X, bundle.X)}

    X_reg, _ = seguro.dados_registro()
    cols = seguro.colunas_com_verdade(seguro._carregar())
    X_col = np.full((max(len(c["valores"]) for c in cols), len(cols)), np.nan)
    for j, c in enumerate(cols):
        X_col[: len(c["valores"]), j] = c["valores"]
    linha["bases"]["shu2012"] = {"n_registros": int(X_reg.shape[0]), "n_colunas": int(X_col.shape[1]),
                                 **_aplicabilidade_registros(X_reg, X_col)}

    with open(FIXTURE, encoding="utf-8") as f:
        pizza = list(csv.DictReader(f))
    likert = sum(l["escala_likert"] == "1" for l in pizza)
    linha["bases"]["pizza_wansink"] = {
        "n_medias": len(pizza), "n_likert": likert,
        **{m: {"aplicavel": False, "motivo": MOTIVO_SEM_BRUTOS}
           for m in ("isolation_forest", "autoencoder", "benford", "terminacao", "shannon")},
        "grim": {"aplicavel": True, "motivo": "", "medias": len(pizza)},
        "sprite": {"aplicavel": True, "motivo": "", "medias_likert": likert,
                   "observacao": "escala suposta de 1 a 9; o artigo não informa a escala"},
    }

    for nome, info in linha["bases"].items():
        print(f"\n{nome}")
        for tec in ("isolation_forest", "autoencoder", "benford", "terminacao", "shannon", "grim", "sprite"):
            t = info[tec]
            extra = f" ({t['colunas_aptas']} de {t['colunas']} colunas)" if "colunas_aptas" in t and t["aplicavel"] else ""
            print(f"  {tec:17s} {'SIM' if t['aplicavel'] else 'nao'}{extra} {t['motivo']}")
    append_result_to_jsonl(RESULTS_PATH, linha)


if __name__ == "__main__":
    partes = {"descritivo": parte_descritiva, "injecao": parte_injecao, "z": parte_z, "tecnicas": parte_tecnicas}
    if len(sys.argv) < 2 or sys.argv[1] not in partes:
        print(__doc__)
        sys.exit(1)
    partes[sys.argv[1]]()
