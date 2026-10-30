"""
run_grim_sprite_pizza.py

Validacao do GRIM e do SPRITE com medias publicadas de verdade, contra um
gabarito feito por especialistas.

Dados: as medias, desvios-padrao e tamanhos de amostra de tres dos quatro
artigos de pizza do Cornell Food and Brand Lab (Wansink), transcritos por
van der Zee, Anaya e Brown (repositorio OmnesRes/pizzapizza, licenca MIT).
Gabarito: o apendice do artigo "Statistical heartburn" (BMC Nutrition,
2017), que lista 42 medias, 2 porcentagens e 13 desvios-padrao
inconsistentes com o N informado no topo de cada coluna. O artigo 2 fica
de fora porque suas tabelas nao estao no repositorio. A fixture
tests/fixtures/grim_pizza_wansink.csv (gerada por um script auxiliar,
com a origem de cada linha) tem 97 medias, com as exclusoes do proprio
artigo: idade, altura, peso, fatias de pizza e tigelas de salada.
Colunas da Tabela 3 que so repetem a Tabela 2 entram uma vez.

GRIM: todas as 97 medias; o placar compara a decisao da biblioteca com o
gabarito.

SPRITE: so os itens de escala Likert (87), com escala suposta de 1 a 9
(o artigo nao informa a escala; ha medias acima de 7). O placar compara
com os 13 desvios-padrao do gabarito. Como o SPRITE e uma busca
heuristica, cada resultado tambem e conferido por uma verificacao EXATA
(`_possivel_exato`): por programacao dinamica, todos os pares (soma, soma
dos quadrados) atingiveis com N inteiros de 1 a 9, com o mesmo
arredondamento do GRIM e do SPRITE (metade para cima ou metade para par).

O que isto mostra: que as implementacoes concordam com especialistas em
numeros publicados, de artigos depois retratados ou corrigidos. Nao
mostra que detectam fabricacao: uma media impossivel tambem pode ser erro
de digitacao.

Uso:
    python experiments/run_grim_sprite_pizza.py
"""

import csv
import math
import os
import sys
from functools import lru_cache

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fakenumdetect.avaliacao.ModuleMetricas import append_result_to_jsonl
from fakenumdetect.estatisticas.ModuleGrim import grim_test, parse_decimal_places, round_half_even, round_half_up
from fakenumdetect.estatisticas.ModuleSprite import sprite_test

HERE = os.path.dirname(__file__)
FIXTURE = os.path.join(HERE, "..", "tests", "fixtures", "grim_pizza_wansink.csv")
RESULTS_PATH = os.path.join(HERE, "..", "results", "results_grim_sprite_pizza.jsonl")
ESCALA = (1, 9)


def carregar(caminho=FIXTURE):
    with open(caminho, encoding="utf-8") as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=None)
def _atingiveis(n, lo=ESCALA[0], hi=ESCALA[1]):
    """Matriz booleana [soma, soma dos quadrados] atingivel com n inteiros em [lo, hi]."""
    a = np.zeros((hi * n + 1, hi * hi * n + 1), dtype=bool)
    a[0, 0] = True
    for _ in range(n):
        b = np.zeros_like(a)
        for v in range(lo, hi + 1):
            b[v:, v * v:] |= a[: a.shape[0] - v, : a.shape[1] - v * v]
        a = b
    return a


def _bate(valor, alvo_str):
    d = parse_decimal_places(alvo_str)
    return float(alvo_str) in (round_half_up(valor, d), round_half_even(valor, d))


def _possivel_exato(media_str, dp_str, n, lo=ESCALA[0], hi=ESCALA[1]):
    """True se existe uma amostra de n inteiros em [lo, hi] com essa media e esse DP."""
    a = _atingiveis(n, lo, hi)
    for soma in range(lo * n, hi * n + 1):
        if _bate(soma / n, media_str):
            for sq in np.flatnonzero(a[soma]):
                if _bate(math.sqrt(max((sq - soma * soma / n) / (n - 1), 0.0)), dp_str):
                    return True
    return False


def _rotulo(l):
    return {k: l[k] for k in ("artigo", "tabela", "item", "grupo", "n", "media", "dp")}


def avaliar_grim(linhas):
    placar = {"concorda_acusada": 0, "concorda_nao_acusada": 0, "so_biblioteca": 0, "so_gabarito": 0}
    divergencias = []
    for l in linhas:
        r = grim_test(l["media"], int(l["n"]))
        nosso, gab = not r["consistent"], l["media_acusada"] == "1"
        chave = ("concorda_acusada" if gab else "so_biblioteca") if nosso else ("so_gabarito" if gab else "concorda_nao_acusada")
        placar[chave] += 1
        if nosso != gab:
            divergencias.append({**_rotulo(l), "biblioteca_acusa": nosso, "gabarito_acusa": gab,
                                 "soma_prevista": r["predicted_sum"], "media_reconstruida": r["predicted_mean"]})
    return {"n_medias": len(linhas), "placar": placar, "divergencias": divergencias}


def avaliar_sprite(linhas):
    likert = [l for l in linhas if l["escala_likert"] == "1"]
    casos = []
    for l in likert:
        r = sprite_test(l["media"], l["dp"], int(l["n"]), *ESCALA)
        casos.append({**_rotulo(l), "dp_acusado": l["dp_acusado"] == "1", "media_acusada": l["media_acusada"] == "1",
                      "sprite_viavel": r["feasible"], "sprite_motivo": r.get("reason"),
                      "exato_possivel": _possivel_exato(l["media"], l["dp"], int(l["n"]))})
    # so os DP cuja media passa no GRIM avaliam o SPRITE de fato
    com_media_ok = [c for c in casos if c["sprite_motivo"] != "mean_inconsistent_with_grim"]
    resumo = {
        "n_likert": len(likert),
        "escala_suposta": list(ESCALA),
        "media_inconsistente_no_grim": len(casos) - len(com_media_ok),
        "dp_acusados": sum(c["dp_acusado"] for c in casos),
        "dp_acusados_inviaveis_sprite": sum(c["dp_acusado"] and not c["sprite_viavel"] for c in casos),
        "dp_acusados_impossiveis_exato": sum(c["dp_acusado"] and not c["exato_possivel"] for c in casos),
        "dp_nao_acusados_com_media_ok": sum(not c["dp_acusado"] for c in com_media_ok),
        "dp_nao_acusados_viaveis_sprite": sum(not c["dp_acusado"] and c["sprite_viavel"] for c in com_media_ok),
        "dp_nao_acusados_possiveis_exato": sum(not c["dp_acusado"] and c["exato_possivel"] for c in com_media_ok),
        "sprite_diverge_do_exato": [c for c in com_media_ok if c["sprite_viavel"] != c["exato_possivel"]],
    }
    return resumo


def main():
    linhas = carregar()
    grim = avaliar_grim(linhas)
    sprite = avaliar_sprite(linhas)
    print(f"GRIM: {grim['n_medias']} medias | placar {grim['placar']}")
    for d in grim["divergencias"]:
        print(f"   diverge: artigo {d['artigo']} tabela {d['tabela']} '{d['item']}' {d['grupo']} N={d['n']} "
              f"media {d['media']} (reconstruida {d['media_reconstruida']}) biblioteca={d['biblioteca_acusa']} "
              f"gabarito={d['gabarito_acusa']}")
    print("SPRITE:", {k: v for k, v in sprite.items() if k != "sprite_diverge_do_exato"})
    for c in sprite["sprite_diverge_do_exato"]:
        print(f"   SPRITE diverge do exato: artigo {c['artigo']} '{c['item']}' {c['grupo']} N={c['n']} "
              f"media {c['media']} DP {c['dp']} sprite={c['sprite_viavel']} exato={c['exato_possivel']}")
    append_result_to_jsonl(RESULTS_PATH, {"tipo": "grim_sprite_pizza", "fonte_gabarito": "van der Zee, Anaya e Brown (2017), apendice",
                                          "grim": grim, "sprite": sprite})


if __name__ == "__main__":
    main()
