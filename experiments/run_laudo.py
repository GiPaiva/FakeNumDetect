"""
run_laudo.py

Avaliacao do laudo do lote (ModuleLaudo): as tecnicas juntas separam
lotes fabricados de lotes honestos melhor que cada tecnica sozinha?

Em cada condicao, a interface FakeNumDetect e ajustada numa referencia
honesta, e lotes honestos e fabricados, todos fora da referencia, recebem
o laudo nos 6 niveis de confianca na referencia (0 a 5). Mede-se a AUC
(ROC) de cada tecnica, de "juntas" (Simes) e da media simples das
suspeicoes, com intervalo de confianca por bootstrap estratificado sobre
os lotes, e a taxa de lotes acusados (rigor 5, alpha 5%).

Condicoes (registradas antes da execucao, com a expectativa):
  A seguro (Shu 2012): referencia de 2000 linhas Calibri; 30 lotes
    honestos (Calibri) e 30 fabricados (Cambria, copias com ruido), de 150
    linhas, colunas baseline_car1 e update_car1 (a leitura final e
    fabricada nos dois grupos). Esperado: terminacao vence; Benford, IF e
    AE perto de 0,5; juntas ~ terminacao. AVISO: o seguro motivou a ideia
    de comparar com a referencia, entao nao e validacao independente;
  B JarFraud: referencia de 20000 linhas genuinas; lotes de 500 linhas;
    25% dos valores inventados (uniformes entre P1 e P99, com as casas
    decimais do valor substituido) em 5 colunas.
    Esperado: Benford vence; juntas ~ Benford;
  C JarFraud: 10% dos valores arredondados para a centena em 5 colunas.
    Esperado: terminacao vence; juntas ~ terminacao. Observado antes da
    execucao: em lotes de 500 linhas, a terminacao se aplica a poucas
    colunas (poucos valores >= 1000);
  D JarFraud, misto: cada lote fabricado recebe B ou C, por sorteio.
    TESTE-CHAVE: nenhuma tecnica sozinha pega os dois tipos; juntas
    deveria vencer;
  E JarFraud, fraude real documentada: 6 lotes de 150 linhas de empresas
    com fraude (909 linhas no total) e 30 lotes honestos de 150 linhas.
    Esperado: tudo perto de 0,5.
As 5 colunas fabricadas de cada lote sao sorteadas entre as colunas em
que Benford e terminacao se aplicam na referencia (como na injecao de
run_analise_colunas.py). Os lotes honestos de B, C e D sao os mesmos.

Criterio (nivel 5, o padrao): hipotese APOIADA se, em D, juntas tem AUC
maior que a melhor tecnica, com IC 95% da diferenca acima de zero, e, em
A, B e C, juntas nao fica abaixo da melhor por mais de 0,02; apoio PARCIAL
se juntas empata com a melhor em todas, sem vencer em D; REJEITADA se
juntas fica claramente abaixo da melhor (IC da diferenca abaixo de -0,02)
em alguma condicao. Alarme falso: juntas >= 95 em ate ~5% dos lotes
honestos. Os niveis 0 a 4 sao descritivos.

Uma tecnica que nao opina num lote conta como suspeicao 0 nesse lote
(nenhuma evidencia), e o numero de lotes em que nao opinou e registrado.

Uso:
    python experiments/run_laudo.py seguro
    python experiments/run_laudo.py jarfraud
"""

import os
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from fakenumdetect import FakeNumDetect
from fakenumdetect.avaliacao.ModuleMetricas import append_result_to_jsonl
from fakenumdetect.estatisticas.ModuleAnaliseColunas import benford_aplicavel, terminacao_aplicavel
from fakenumdetect.pontuacao.ModuleLaudo import TECNICAS_LAUDO, gerar_laudo

HERE = os.path.dirname(__file__)
RESULTS_PATH = os.path.join(HERE, "..", "results", "results_laudo.jsonl")
NIVEIS = range(6)
N_BOOT = 2000
SEMENTE = 42
CHAVES = list(TECNICAS_LAUDO) + ["juntas", "media_simples"]


# ---------------------------------------------------------------------------
# laudos e metricas
# ---------------------------------------------------------------------------

def laudos_dos_lotes(det, lotes, nomes):
    """Para cada lote e nivel de confianca: p de cada tecnica e de juntas e
    a media simples. IF/AE e a referencia vem do detector ajustado."""
    saida = []
    for L in lotes:
        brutos = det._scores_brutos(L)
        registros = {m: (brutos[m], lim) for m, lim in det.limites_laudo_.items()}
        por_nivel = {}
        for c in NIVEIS:
            lau = gerar_laudo(L, nomes, det.referencia_digitos_, registros, confianca_referencia=c,
                              n_sorteios=1000, random_state=SEMENTE)
            por_nivel[c] = {**lau["p_por_tecnica"], "juntas": lau["p_juntas"],
                            "media_simples": lau["media_simples"]}
        saida.append(por_nivel)
    return saida


def _suspeicao(r, chave):
    """0-100 de um lote; None (nao opinou) vira 0."""
    if chave == "media_simples":
        return r[chave] if r[chave] is not None else 0.0
    return 0.0 if r[chave] is None else 100 * (1 - r[chave])


def _auc_boot(y, S, rng):
    """AUC de cada linha de S em N_BOOT reamostragens estratificadas dos lotes
    (as mesmas reamostragens para todas as chaves, para comparar pares)."""
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    amostras = np.empty((N_BOOT, len(S)))
    for b in range(N_BOOT):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        amostras[b] = [roc_auc_score(y[idx], linha[idx]) for linha in S]
    return amostras


def metricas(honestos, fabricados, nivel):
    y = np.r_[np.zeros(len(honestos)), np.ones(len(fabricados))]
    todos = [r[nivel] for r in honestos + fabricados]
    S = np.array([[_suspeicao(r, k) for r in todos] for k in CHAVES])
    rng = np.random.default_rng(SEMENTE)
    boot = _auc_boot(y, S, rng)  # (N_BOOT, chaves)
    auc = {k: float(roc_auc_score(y, S[i])) for i, k in enumerate(CHAVES)}
    melhor = max(TECNICAS_LAUDO, key=lambda k: auc[k])
    i_j, i_m = CHAVES.index("juntas"), CHAVES.index(melhor)
    dif = boot[:, i_j] - boot[:, i_m]
    res = {"nivel_confianca": nivel,
           "auc": auc,
           "ic95": {k: [float(np.percentile(boot[:, i], 2.5)), float(np.percentile(boot[:, i], 97.5))]
                    for i, k in enumerate(CHAVES)},
           "melhor_tecnica": melhor,
           "juntas_menos_melhor": {"diferenca": float(auc["juntas"] - auc[melhor]),
                                   "ic95": [float(np.percentile(dif, 2.5)), float(np.percentile(dif, 97.5))]},
           "nao_opinou": {k: int(sum(r[k] is None for r in todos)) for k in TECNICAS_LAUDO + ("juntas",)},
           "acusados_rigor5": {k: {"honestos": float(np.mean(S[i, y == 0] >= 95)),
                                   "fabricados": float(np.mean(S[i, y == 1] >= 95))}
                               for i, k in enumerate(CHAVES)}}
    return res


def avaliar(nome_condicao, det, nomes, honestos, fabricados, extra=None, laudos_honestos=None):
    """`laudos_honestos`: laudos ja calculados dos lotes honestos (B, C e D
    usam os mesmos lotes honestos); senao, calcula a partir de `honestos`."""
    t = time.time()
    r_h = laudos_honestos if laudos_honestos is not None else laudos_dos_lotes(det, honestos, nomes)
    r_f = laudos_dos_lotes(det, fabricados, nomes)
    por_nivel = [metricas(r_h, r_f, c) for c in NIVEIS]
    print(f"\n== {nome_condicao} ({len(r_h)} honestos x {len(r_f)} fabricados, {time.time() - t:.0f}s)")
    for m in por_nivel:
        a = m["auc"]
        print(f"  nivel {m['nivel_confianca']}: " + " ".join(f"{k[:6]}={a[k]:.2f}" for k in CHAVES)
              + f" | melhor={m['melhor_tecnica']} juntas-melhor={m['juntas_menos_melhor']['diferenca']:+.3f} "
              f"IC={['%.3f' % x for x in m['juntas_menos_melhor']['ic95']]} | juntas>=95 honestos "
              f"{m['acusados_rigor5']['juntas']['honestos']:.2f} fabricados {m['acusados_rigor5']['juntas']['fabricados']:.2f}")
    append_result_to_jsonl(RESULTS_PATH, {"tipo": "laudo", "condicao": nome_condicao, **(extra or {}),
                                          "n_honestos": len(r_h), "n_fabricados": len(r_f), "por_nivel": por_nivel,
                                          "p_por_lote": {"honestos": r_h, "fabricados": r_f}})
    return r_h


# ---------------------------------------------------------------------------
# condicoes
# ---------------------------------------------------------------------------

def condicao_seguro():
    import run_seguro_shu2012 as seguro
    rng = np.random.default_rng(SEMENTE)
    b = seguro._carregar(colunas=["baseline_car1", "update_car1"])
    X, y, nomes = b.X, b.y, list(b.feature_names)
    calibri, cambria = rng.permutation(np.flatnonzero(y == 0)), rng.permutation(np.flatnonzero(y == 1))
    ref = X[calibri[:2000]]
    honestos = [X[calibri[2000 + i * 150: 2150 + i * 150]] for i in range(30)]
    fabricados = [X[cambria[i * 150:(i + 1) * 150]] for i in range(30)]
    det = FakeNumDetect(random_state=SEMENTE).fit(ref)
    avaliar("A_seguro", det, nomes, honestos, fabricados, {"tamanho_lote": 150, "n_referencia": 2000})


def _fabricar(L, colunas, tipo, rng):
    from run_analise_colunas import _fabricar as fabricar_coluna
    L = L.copy()
    for j in colunas:
        L[:, j] = fabricar_coluna(L[:, j], 0.25 if tipo == "inventado" else 0.10, tipo, rng)
    return L


def condicao_jarfraud():
    import run_sensibilidade_pesos as base
    from run_kfold_comparacao import CONFIGS
    cfg = CONFIGS["jarfraud_full_experiment_clean"]
    rng = np.random.default_rng(SEMENTE)
    b = base._carregar_bundle("jarfraud_full_experiment_clean")
    X, y = b.X, b.y
    nomes = list(b.feature_names) if b.feature_names is not None else [f"col{j}" for j in range(X.shape[1])]
    gen, fraude = rng.permutation(np.flatnonzero(y == 0)), rng.permutation(np.flatnonzero(y == 1))
    ref = X[gen[:20000]]
    pos = 20000
    honestos = [X[gen[pos + i * 500: pos + (i + 1) * 500]] for i in range(30)]; pos += 30 * 500
    base_fab = [X[gen[pos + i * 500: pos + (i + 1) * 500]] for i in range(30)]; pos += 30 * 500
    honestos_e = [X[gen[pos + i * 150: pos + (i + 1) * 150]] for i in range(30)]; pos += 30 * 150
    fraude_e = [X[fraude[i * 150:(i + 1) * 150]] for i in range(len(fraude) // 150)]
    aptas = [j for j in range(X.shape[1])
             if benford_aplicavel(ref[:, j])["aplicavel"] and terminacao_aplicavel(ref[:, j])["aplicavel"]]
    colunas = [rng.choice(aptas, size=5, replace=False) for _ in range(30)]
    tipos_d = rng.choice(["inventado", "arredondado"], size=30)
    print(f"referencia 20000 | colunas aptas a Benford e terminacao: {len(aptas)} | lotes de fraude real: {len(fraude_e)}")

    t = time.time()
    det = FakeNumDetect(parametros_if={k: [v] for k, v in cfg["if_params"].items()}, grade_ae=cfg["ae_param_grid"],
                        sparsity_lambda=cfg["ae_sparsity_lambda"], epocas=cfg["ae_epochs"],
                        paciencia=cfg["ae_patience"], random_state=SEMENTE).fit(ref)
    print(f"fit: {time.time() - t:.0f}s")
    extra = {"tamanho_lote": 500, "n_referencia": 20000, "colunas_aptas": len(aptas)}

    r_h = avaliar("B_jarfraud_inventado", det, nomes, honestos,
                  [_fabricar(L, c, "inventado", rng) for L, c in zip(base_fab, colunas)], extra)
    avaliar("C_jarfraud_arredondado", det, nomes, None,
            [_fabricar(L, c, "arredondado", rng) for L, c in zip(base_fab, colunas)], extra, laudos_honestos=r_h)
    avaliar("D_jarfraud_misto", det, nomes, None,
            [_fabricar(L, c, t, rng) for L, c, t in zip(base_fab, colunas, tipos_d)],
            {**extra, "tipos_por_lote": tipos_d.tolist()}, laudos_honestos=r_h)
    avaliar("E_jarfraud_fraude_real", det, nomes, honestos_e, fraude_e,
            {"tamanho_lote": 150, "n_referencia": 20000})


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("seguro", "jarfraud"):
        print(__doc__)
        sys.exit(1)
    condicao_seguro() if sys.argv[1] == "seguro" else condicao_jarfraud()
