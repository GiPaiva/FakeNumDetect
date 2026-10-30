"""
run_consistencia_arredondamento.py

Avaliacao de ModuleConsistenciaArredondamento (comparacao do perfil de
arredondamento entre colunas comparaveis). Parametros: os padrao da
biblioteca, fixados ANTES desta execucao (BH, alpha 0,05, criterio p e
MAD com limite 0,012, aplicabilidade >= 100 valores com |x| >= 1000).

AVISO DE HONESTIDADE: o teste foi proposto DEPOIS de ver o resultado dos
dados do seguro (run_seguro_shu2012.py). O seguro e, portanto, o caso
que MOTIVOU o teste, e nao uma validacao independente. A validacao
independente sao as partes 2 e 3.

PARTE 1 (`seguro`), caso motivador. Padrao esperado, registrado antes:
  (a) realista (o analista nao conhece a fonte): as 8 colunas de
      hodometro como estao no arquivo. Pares leitura inicial x leitura
      final devem ser sinalizados (inicial tem metade com arredondamento
      humano; final e toda uniforme); inicial x inicial e final x final
      NAO (mesmo processo; a segunda e a limitacao de fabricacao igual em
      todas as colunas).
  (b) oraculo (separando pela fonte, so diagnostico): por carro, inicial
      Calibri x inicial Cambria e inicial Calibri x final sinalizados;
      inicial Cambria x final nao.

PARTE 2 (`alarme_falso`): colunas GENUINAS divididas aleatoriamente em
duas metades (mesmo processo dos dois lados), 10 repeticoes por coluna:
todas as colunas do JarFraud aptas a terminacao nas duas metades e o
baseline Calibri do seguro. Taxa de pares sinalizados = alarme falso.

PARTE 3 (`poder`): mesmas metades, mas uma fracao (1, 5, 10, 25, 50%) de
UMA delas e substituida por valores fabricados (_fabricar de
run_analise_colunas, mesmas definicoes):
  - "arredondado" (pessoa arredondando para a centena) nas colunas do
    JarFraud, cujos finais sao uniformes;
  - "inventado" (uniforme entre P1 e P99, como um computador sorteando)
    no baseline Calibri do seguro, que tem arredondamento humano.
  Inventar valores uniformes numa coluna JA uniforme nao muda os finais,
  entao esse cruzamento nao e medido (poder zero por construcao).

Uso:
    python experiments/run_consistencia_arredondamento.py seguro
    python experiments/run_consistencia_arredondamento.py alarme_falso
    python experiments/run_consistencia_arredondamento.py poder
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import run_sensibilidade_pesos as base
from run_analise_colunas import _fabricar
from run_seguro_shu2012 import _carregar as carregar_seguro
from fakenumdetect.estatisticas.ModuleConsistenciaArredondamento import comparar_arredondamento
from fakenumdetect.estatisticas.ModuleAnaliseColunas import terminacao_aplicavel
from fakenumdetect.preprocessamento.ModuleLoaderShu2012 import ODOMETROS, colunas_com_verdade
from fakenumdetect.avaliacao.ModuleMetricas import append_result_to_jsonl

RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "results_consistencia_arredondamento.jsonl")
FRACOES = [0.01, 0.05, 0.10, 0.25, 0.50]
N_REPETICOES = 10


def _resumo_pares(r, esperado):
    """Compara cada par com o padrao esperado {frozenset(a, b): bool}."""
    linhas, acertos = [], 0
    for p in r["pares"]:
        esp = esperado[frozenset((p["a"], p["b"]))]
        acertos += p["sinalizado"] == esp
        linhas.append({k: p[k] for k in ("a", "b", "p_ajustado", "mad", "sinalizado", "mais_redonda")} | {"esperado": esp})
        print(f"  {p['a']:26s} x {p['b']:26s} MAD={p['mad']:.4f} p_aj={p['p_ajustado']:.2e} "
              f"{'SIN' if p['sinalizado'] else 'ok '} (esperado {'SIN' if esp else 'ok '})"
              f"{'' if p['sinalizado'] == esp else '  <- diverge'}")
    print(f"  -> {acertos}/{len(linhas)} pares com o padrao esperado")
    return linhas, acertos


def parte_seguro():
    bundle = carregar_seguro()
    col = {n: bundle.X[:, j] for j, n in enumerate(bundle.feature_names)}
    redondos = {n: float(np.mean(np.round(v[np.isfinite(v)]) % 5 == 0)) for n, v in col.items()}
    print("(a) realista: as 8 colunas de hodometro como estao no arquivo")
    print("    finais 0/5: " + " | ".join(f"{n}={redondos[n]:.3f}" for n in ODOMETROS))
    r = comparar_arredondamento({n: col[n] for n in ODOMETROS})
    esperado = {frozenset((a, b)): a.split("_")[0] != b.split("_")[0] for a in ODOMETROS for b in ODOMETROS if a != b}
    linhas, acertos = _resumo_pares(r, esperado)
    append_result_to_jsonl(RESULTS_PATH, {"tipo": "seguro_realista", "pares": linhas, "acertos": int(acertos),
                                          "n_pares": len(linhas), "colunas": r["colunas"]})

    print("\n(b) oraculo: separando pela fonte, por carro")
    verdade = {c["nome"]: c for c in colunas_com_verdade(bundle)}
    for i in range(1, 5):
        nomes = [f"baseline_car{i} (Calibri)", f"baseline_car{i} (Cambria)", f"update_car{i}"]
        r = comparar_arredondamento({n: verdade[n]["valores"] for n in nomes})
        esperado = {frozenset((a, b)): verdade[a]["fabricada"] != verdade[b]["fabricada"] for a in nomes for b in nomes if a != b}
        print(f" carro {i}: " + ", ".join(f"{c['nome']} n={c.get('n', 0)}" + ("" if c["aplicavel"] else " (n/a)")
                                         for c in r["colunas"]))
        linhas, acertos = _resumo_pares(r, esperado)
        append_result_to_jsonl(RESULTS_PATH, {"tipo": "seguro_oraculo", "carro": i, "pares": linhas,
                                              "acertos": int(acertos), "n_pares": len(linhas), "colunas": r["colunas"]})


def _colunas_genuinas():
    """{nome: valores} das colunas genuinas usadas nas partes 2 e 3, so as
    aptas a terminacao em CADA metade (pelo menos 200 valores aptos)."""
    jar = base._carregar_bundle("jarfraud_full_experiment_clean")
    nomes = list(getattr(jar, "feature_names", [f"col{j}" for j in range(jar.X.shape[1])]))
    cols = {f"jarfraud:{n}": jar.X[:, j] for j, n in enumerate(nomes)}
    verdade = {c["nome"]: c for c in colunas_com_verdade(carregar_seguro())}
    cols |= {f"seguro:{n}": verdade[n]["valores"] for n in verdade if not verdade[n]["fabricada"]}
    aptas = {}
    for n, v in cols.items():
        grandes = terminacao_aplicavel(v)["valores"]  # so |x| >= 1000, como o teste
        if len(grandes) >= 200:
            aptas[n] = grandes
    return aptas


def _metades(v, rng):
    idx = rng.permutation(len(v))
    return v[idx[: len(v) // 2]], v[idx[len(v) // 2:]]


def parte_alarme_falso():
    cols = _colunas_genuinas()
    print(f"{len(cols)} colunas genuinas aptas: {sorted(cols)}")
    sinalizados, total, por_coluna = 0, 0, {}
    for n, v in cols.items():
        rng = np.random.default_rng(42)
        s = sum(comparar_arredondamento(dict(zip(("m1", "m2"), _metades(v, rng))))["pares"][0]["sinalizado"]
                for _ in range(N_REPETICOES))
        por_coluna[n] = int(s)
        sinalizados += s
        total += N_REPETICOES
    taxa = sinalizados / total
    print(f"Alarme falso: {sinalizados}/{total} = {taxa:.3f} | colunas com algum alarme: "
          f"{ {k: v for k, v in por_coluna.items() if v} }")
    append_result_to_jsonl(RESULTS_PATH, {"tipo": "alarme_falso", "n_colunas": len(cols), "n_repeticoes": N_REPETICOES,
                                          "sinalizados": int(sinalizados), "total": int(total), "taxa": float(taxa),
                                          "por_coluna": por_coluna})


def parte_poder():
    cols = _colunas_genuinas()
    cenarios = [("arredondado", [n for n in cols if n.startswith("jarfraud:")]),
                ("inventado", [n for n in cols if n.startswith("seguro:")])]
    for tipo, nomes in cenarios:
        print(f"\n== {tipo} em {len(nomes)} colunas")
        for fracao in FRACOES:
            sin, total = 0, 0
            for n in nomes:
                rng = np.random.default_rng(42)
                for _ in range(N_REPETICOES):
                    m1, m2 = _metades(cols[n], rng)
                    sin += comparar_arredondamento({"m1": m1, "m2": _fabricar(m2, fracao, tipo, rng)})["pares"][0]["sinalizado"]
                    total += 1
            print(f"  {fracao:4.0%}: detectado {sin}/{total} = {sin / total:.3f}")
            append_result_to_jsonl(RESULTS_PATH, {"tipo": "poder", "fabricacao": tipo, "fracao": fracao,
                                                  "n_colunas": len(nomes), "colunas": nomes, "n_repeticoes": N_REPETICOES,
                                                  "detectados": int(sin), "total": int(total), "taxa": float(sin / total)})


if __name__ == "__main__":
    partes = {"seguro": parte_seguro, "alarme_falso": parte_alarme_falso, "poder": parte_poder}
    if len(sys.argv) < 2 or sys.argv[1] not in partes:
        print(__doc__)
        sys.exit(1)
    partes[sys.argv[1]]()
