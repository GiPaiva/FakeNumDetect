"""
run_grim_sprite_sintetico.py

Avaliacao do GRIM e do SPRITE num cenario sintetico com verdade
matematica conhecida, complementar a validacao
com medias publicadas (run_grim_sprite_pizza.py).

Escala Likert de 1 a 5, n sorteado entre 10 e 50, media e desvio-padrao
(amostral, ddof=1) informados com duas casas decimais, arredondados
metade para cima. Semente 42. A verdade de cada caso vem da verificacao
EXATA `_possivel_exato` (programacao dinamica sobre todos os pares soma x
soma dos quadrados atingiveis), e nao da construcao.

CENARIO A (`construcao`): 500 casos, 20% impossiveis por construcao.
  - 400 honestos: n notas sorteadas de verdade (probabilidades das cinco
    notas sorteadas de uma Dirichlet(1, 1, 1, 1, 1)); media e desvio
    calculados delas.
  - 50 com media impossivel: a partir de um caso honesto, a media de duas
    casas mais proxima que nenhuma soma inteira de n notas produz; o
    desvio fica o honesto.
  - 50 com desvio impossivel: media honesta e o desvio de duas casas mais
    proximo que nenhuma amostra com essa media produz.
  Mede o acerto da implementacao: a deteccao e esperada por construcao,
  e o ponto principal e a especificidade nos 400 honestos.

CENARIO B (`ajustado`): 200 casos "ajeitados" por alguem: um caso honesto
com media e desvio somados a um ruido uniforme de -0,30 a +0,30 (desvio
mantido >= 0,05). Nada garante a impossibilidade; mede quantos numeros
inventados assim podem ser pegos e quantos o GRIM e o SPRITE pegam, por
faixa de n.

Decisao: o SPRITE roda com o orcamento padrao da biblioteca
(2000 iteracoes x 30 reinicios), cerca de 10 s por caso impossivel.

Uso:
    python experiments/run_grim_sprite_sintetico.py
"""

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from fakenumdetect.avaliacao.ModuleMetricas import append_result_to_jsonl
from fakenumdetect.estatisticas.ModuleGrim import grim_test, round_half_up
from fakenumdetect.estatisticas.ModuleSprite import sprite_test
from run_grim_sprite_pizza import _bate, _possivel_exato

RESULTS_PATH = os.path.join(HERE, "..", "results", "results_grim_sprite_sintetico.jsonl")
ESCALA = (1, 5)
N_MIN, N_MAX = 10, 50
FAIXAS_N = ((10, 19), (20, 29), (30, 39), (40, 50))
N_HONESTOS, N_MEDIA_IMPOSSIVEL, N_DP_IMPOSSIVEL = 400, 50, 50
N_AJUSTADOS, RUIDO_MAX = 200, 0.30


def _fmt(x):
    return f"{round_half_up(x, 2):.2f}"


def _honesto(rng):
    """(media_str, dp_str, n) de uma amostra sorteada de verdade."""
    while True:
        n = int(rng.integers(N_MIN, N_MAX + 1))
        notas = rng.choice(np.arange(ESCALA[0], ESCALA[1] + 1), size=n, p=rng.dirichlet(np.ones(5)))
        dp = float(notas.std(ddof=1))
        if dp > 0:  # todas as notas iguais: desvio zero, caso sem interesse
            return _fmt(float(notas.mean())), _fmt(dp), n


def _media_possivel(media_str, n):
    return any(_bate(s / n, media_str) for s in range(ESCALA[0] * n, ESCALA[1] * n + 1))


def _mais_proximo(valor_str, aceita, minimo):
    """Valor de duas casas mais proximo de valor_str (alternando acima e
    abaixo) que satisfaz `aceita`."""
    base = round(float(valor_str) * 100)
    for passo in range(1, 400):
        for cand in (base + passo, base - passo):
            c = f"{cand / 100:.2f}"
            if cand / 100 >= minimo and aceita(c):
                return c
    raise RuntimeError(f"nenhum valor aceito perto de {valor_str}")


def _faixa(n):
    return next(f"{a}-{b}" for a, b in FAIXAS_N if a <= n <= b)


def _avaliar(caso):
    """Decisoes do GRIM, do SPRITE e do oraculo exato para um caso."""
    media, dp, n = caso["media"], caso["dp"], caso["n"]
    t = time.time()
    sprite = sprite_test(media, dp, n, *ESCALA)
    return {**caso, "faixa_n": _faixa(n),
            "exato_possivel": _possivel_exato(media, dp, n, *ESCALA),
            "exato_media_possivel": _media_possivel(media, n),
            "grim_acusa": not grim_test(media, n)["consistent"],
            "sprite_acusa": not sprite["feasible"], "sprite_motivo": sprite.get("reason"),
            "segundos_sprite": round(time.time() - t, 2)}


def _taxa(casos, chave):
    return {"acusados": int(sum(c[chave] for c in casos)), "total": len(casos)}


def cenario_construcao(rng):
    casos = [dict(zip(("media", "dp", "n"), _honesto(rng)), tipo="honesto") for _ in range(N_HONESTOS)]
    for _ in range(N_MEDIA_IMPOSSIVEL):
        media, dp, n = _honesto(rng)
        media = _mais_proximo(media, lambda c: not _media_possivel(c, n), minimo=ESCALA[0])
        casos.append({"media": media, "dp": dp, "n": n, "tipo": "media_impossivel"})
    for _ in range(N_DP_IMPOSSIVEL):
        media, dp, n = _honesto(rng)
        dp = _mais_proximo(dp, lambda c: not _possivel_exato(media, c, n, *ESCALA), minimo=0.01)
        casos.append({"media": media, "dp": dp, "n": n, "tipo": "dp_impossivel"})

    avaliados = [_avaliar(c) for c in casos]
    # conferencia da construcao: o oraculo tem que concordar com o tipo
    erros = [c for c in avaliados if c["exato_possivel"] != (c["tipo"] == "honesto")]
    if erros:
        raise RuntimeError(f"{len(erros)} casos com construcao diferente do oraculo: {erros[:3]}")

    resumo = {}
    for tipo in ("honesto", "media_impossivel", "dp_impossivel"):
        grupo = [c for c in avaliados if c["tipo"] == tipo]
        resumo[tipo] = {"grim": _taxa(grupo, "grim_acusa"), "sprite": _taxa(grupo, "sprite_acusa"),
                        "por_faixa_n": {f"{a}-{b}": {"grim": _taxa([c for c in grupo if c["faixa_n"] == f"{a}-{b}"], "grim_acusa"),
                                                     "sprite": _taxa([c for c in grupo if c["faixa_n"] == f"{a}-{b}"], "sprite_acusa")}
                                        for a, b in FAIXAS_N}}
    return avaliados, resumo


def cenario_ajustado(rng):
    casos = []
    for _ in range(N_AJUSTADOS):
        media, dp, n = _honesto(rng)
        m = min(max(float(media) + rng.uniform(-RUIDO_MAX, RUIDO_MAX), ESCALA[0]), ESCALA[1])
        d = max(float(dp) + rng.uniform(-RUIDO_MAX, RUIDO_MAX), 0.05)
        casos.append({"media": _fmt(m), "dp": _fmt(d), "n": n, "tipo": "ajustado"})
    avaliados = [_avaliar(c) for c in casos]

    def _bloco(grupo):
        imp = [c for c in grupo if not c["exato_possivel"]]
        pos = [c for c in grupo if c["exato_possivel"]]
        imp_media = [c for c in imp if not c["exato_media_possivel"]]
        imp_so_dp = [c for c in imp if c["exato_media_possivel"]]
        return {"total": len(grupo), "impossiveis": len(imp),
                "media_impossivel": {"total": len(imp_media), "grim": _taxa(imp_media, "grim_acusa")["acusados"],
                                     "sprite": _taxa(imp_media, "sprite_acusa")["acusados"]},
                "so_dp_impossivel": {"total": len(imp_so_dp), "grim": _taxa(imp_so_dp, "grim_acusa")["acusados"],
                                     "sprite": _taxa(imp_so_dp, "sprite_acusa")["acusados"]},
                "possiveis": {"total": len(pos), "grim_acusa": _taxa(pos, "grim_acusa")["acusados"],
                              "sprite_acusa": _taxa(pos, "sprite_acusa")["acusados"]}}

    resumo = {"geral": _bloco(avaliados),
              "por_faixa_n": {f"{a}-{b}": _bloco([c for c in avaliados if c["faixa_n"] == f"{a}-{b}"])
                              for a, b in FAIXAS_N}}
    return avaliados, resumo


def main():
    rng = np.random.default_rng(42)
    inicio = time.time()
    casos_a, resumo_a = cenario_construcao(rng)
    print(f"Cenario A (construcao), {len(casos_a)} casos, {time.time() - inicio:.0f} s")
    for tipo, r in resumo_a.items():
        print(f"  {tipo:17s} GRIM acusa {r['grim']['acusados']}/{r['grim']['total']} | "
              f"SPRITE acusa {r['sprite']['acusados']}/{r['sprite']['total']}")
        for faixa, rf in r["por_faixa_n"].items():
            print(f"      n {faixa:6s} GRIM {rf['grim']['acusados']}/{rf['grim']['total']} "
                  f"SPRITE {rf['sprite']['acusados']}/{rf['sprite']['total']}")
    append_result_to_jsonl(RESULTS_PATH, {"tipo": "construcao", "semente": 42, "escala": list(ESCALA),
                                          "resumo": resumo_a, "casos": casos_a})

    inicio = time.time()
    casos_b, resumo_b = cenario_ajustado(rng)
    print(f"\nCenario B (ajustado), {len(casos_b)} casos, {time.time() - inicio:.0f} s")
    for nome, r in [("geral", resumo_b["geral"])] + [(f"n {k}", v) for k, v in resumo_b["por_faixa_n"].items()]:
        print(f"  {nome:9s} impossiveis {r['impossiveis']}/{r['total']} | "
              f"media imp. {r['media_impossivel']['total']} (GRIM {r['media_impossivel']['grim']}, "
              f"SPRITE {r['media_impossivel']['sprite']}) | so DP imp. {r['so_dp_impossivel']['total']} "
              f"(GRIM {r['so_dp_impossivel']['grim']}, SPRITE {r['so_dp_impossivel']['sprite']}) | "
              f"possiveis {r['possiveis']['total']} (GRIM acusa {r['possiveis']['grim_acusa']}, "
              f"SPRITE acusa {r['possiveis']['sprite_acusa']})")
    append_result_to_jsonl(RESULTS_PATH, {"tipo": "ajustado", "semente": 42, "escala": list(ESCALA),
                                          "ruido_max": RUIDO_MAX, "resumo": resumo_b, "casos": casos_b})


if __name__ == "__main__":
    main()
