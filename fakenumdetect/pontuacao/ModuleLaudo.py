"""
ModuleLaudo.py

Laudo do LOTE com as sete tecnicas da biblioteca. Cada tecnica responde,
para o lote inteiro analisado, com um p-valor: com que frequencia dados
honestos ficariam tao estranhos quanto este lote, por acaso. A suspeicao
e 100 x (1 - p), na escala 0-100 (a mesma de normalize_p_value). Uma
tecnica que nao se aplica ao dado nao opina, e o laudo diz o motivo
(politica de degradacao prevista no TCC1).

Regua de cada tecnica:
  - Isolation Forest e autoencoder (por registro): numero de registros do
    lote acima do limite da propria tecnica (percentil 95 da validacao no
    fit); por construcao, o esperado em dados honestos e 5%, e o p vem do
    teste binomial unilateral;
  - Benford (1o digito), terminacao (ultimo digito) e Shannon (variedade
    de todos os digitos), por coluna: a estatistica da coluna no lote (MAD
    em relacao a Lei de Benford, MAD em relacao a finais uniformes e
    entropia normalizada) e comparada com `n_sorteios` lotes "honestos" do
    mesmo tamanho, sorteados da regra teorica e/ou da referencia do fit,
    conforme `confianca_referencia`; o p e bicaudal (desvio em relacao a
    mediana dos sorteios, nas duas direcoes). As colunas sao combinadas
    pela correcao de Simes;
  - GRIM e SPRITE: so com estatisticas publicadas informadas; uma media ou
    um desvio-padrao impossivel e certeza de erro (nao de fabricacao),
    entao p = 0 se houver algum impossivel e p = 1 se nao houver;
  - juntas: Simes entre as tecnicas que opinaram. Sobe quando QUALQUER
    tecnica ve um sinal forte e ja desconta o numero de tecnicas; a media
    simples das suspeicoes tambem e informada, so para comparacao.

`confianca_referencia` (0 a 5): nos sorteios dos testes de digitos, cada
valor vem da referencia com probabilidade confianca/5 e da regra teorica
no resto (0 = so a regra teorica; 5, o padrao, = so a referencia). Abaixo
de 5, a parte teorica herda o excesso de poder do teste em amostras
grandes; por isso, como no criterio da analise por coluna, a coluna so
conta como suspeita se o MAD tambem atingir LIMIAR_MAD. O Shannon so opina
com confianca 5: nao ha regra teorica aceita para a variedade de todos os
digitos.

`rigor` (0 a 5): o alarme falso aceito para a coluna "acusa" do laudo, de
5% (nivel 5, padrao) a 0,1% (nivel 0). Nao muda as suspeicoes. O nivel
deve ser escolhido ANTES de olhar o resultado; o laudo registra os dois
niveis usados.

Referencia da combinacao: SIMES, R. J. An improved Bonferroni procedure
for multiple tests of significance. Biometrika, v. 73, n. 3, p. 751-754,
1986.
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from fakenumdetect.estatisticas.ModuleAnaliseColunas import LIMIAR_MAD, benford_aplicavel, terminacao_aplicavel
from fakenumdetect.estatisticas.ModuleBenford import benford_first_digit_probs, extract_first_digit
from fakenumdetect.estatisticas.ModuleGrim import grim_test
from fakenumdetect.estatisticas.ModuleShannon import _natural_digits
from fakenumdetect.estatisticas.ModuleSprite import sprite_test

TECNICAS_LAUDO = ("isolation_forest", "autoencoder", "benford", "terminacao", "shannon", "grim", "sprite")
TECNICAS_DIGITOS = ("benford", "terminacao", "shannon")
NOMES_LAUDO = {"isolation_forest": "Isolation Forest", "autoencoder": "Autoencoder", "benford": "Benford",
               "terminacao": "Terminação de dígitos", "shannon": "Entropia de Shannon", "grim": "GRIM",
               "sprite": "SPRITE"}
OLHOU = {"isolation_forest": "registros", "autoencoder": "registros", "benford": "colunas",
         "terminacao": "colunas", "shannon": "colunas", "grim": "médias publicadas",
         "sprite": "médias e desvios-padrão publicados"}
ALPHA_POR_RIGOR = {0: 0.001, 1: 0.0025, 2: 0.005, 3: 0.01, 4: 0.025, 5: 0.05}
TAXA_ESPERADA_REGISTROS = 0.05  # limite = percentil 95 da validacao
MIN_VALORES_DIGITOS = 100
_PB = benford_first_digit_probs()
_TEORICA = {"benford": np.concatenate([[0.0], _PB]), "terminacao": np.full(10, 0.1)}
_MAX_ELEMENTOS = 4_000_000  # limite de memoria por bloco de sorteios


def _validar_nivel(nome: str, valor) -> int:
    if valor not in range(6):
        raise ValueError(f"{nome} deve ser um inteiro de 0 a 5, recebido {valor!r}.")
    return int(valor)


# ---------------------------------------------------------------------------
# Testes de digitos por coluna
# ---------------------------------------------------------------------------

def contagens_digitos(coluna, tecnica: str) -> np.ndarray:
    """Matriz (valores x 10): quantas vezes cada digito aparece em cada
    valor da coluna, com as mesmas regras de extracao da biblioteca."""
    col = np.asarray(coluna, dtype=float)
    col = col[np.isfinite(col)]
    if tecnica == "benford":
        return np.eye(10)[extract_first_digit(col[col != 0]).astype(int)]
    if tecnica == "terminacao":
        v = col[np.abs(col) >= 1000]
        return np.eye(10)[np.round(np.abs(v)).astype(int) % 10]
    if tecnica == "shannon":
        col = col[col != 0]
        m = np.zeros((len(col), 10))
        for i, x in enumerate(col):
            # float(): com np.float64, repr() inclui o texto "np.float64(...)" e seus digitos
            np.add.at(m[i], _natural_digits(float(x)), 1)
        return m
    raise ValueError(f"tecnica de digitos desconhecida: {tecnica!r}")


def estatistica_digitos(contagens_somadas: np.ndarray, tecnica: str) -> np.ndarray:
    """Estatistica do lote a partir das contagens somadas (..., 10)."""
    p = contagens_somadas / contagens_somadas.sum(axis=-1, keepdims=True)
    if tecnica == "benford":
        return np.abs(p[..., 1:] - _PB).mean(axis=-1)
    if tecnica == "terminacao":
        return np.abs(p - 0.1).mean(axis=-1)
    termos = np.where(p > 0, p * np.log2(np.where(p > 0, p, 1.0)), 0.0)
    return -termos.sum(axis=-1) / np.log2(10)


def aplicabilidade_digitos(coluna, tecnica: str) -> dict:
    """Mesmas regras da analise por coluna; o Shannon exige 100 valores nao nulos."""
    if tecnica == "benford":
        ap = benford_aplicavel(coluna, min_valores=MIN_VALORES_DIGITOS)
        return {"aplicavel": ap["aplicavel"], "motivo": ap["motivo"]}
    if tecnica == "terminacao":
        ap = terminacao_aplicavel(coluna, min_valores=MIN_VALORES_DIGITOS)
        return {"aplicavel": ap["aplicavel"], "motivo": ap["motivo"]}
    col = np.asarray(coluna, dtype=float)
    n = int(np.sum(np.isfinite(col) & (col != 0)))
    if n < MIN_VALORES_DIGITOS:
        return {"aplicavel": False, "motivo": f"menos de {MIN_VALORES_DIGITOS} valores não nulos ({n})"}
    return {"aplicavel": True, "motivo": ""}


def preparar_referencia(X_referencia) -> list:
    """Para cada coluna da referencia, as contagens de digitos de cada
    tecnica (ou o motivo de nao se aplicar). Calculado uma vez, no fit."""
    X = np.asarray(X_referencia, dtype=float)
    ref = []
    for j in range(X.shape[1]):
        info = {}
        for tec in TECNICAS_DIGITOS:
            ap = aplicabilidade_digitos(X[:, j], tec)
            info[tec] = contagens_digitos(X[:, j], tec) if ap["aplicavel"] else ap["motivo"]
        ref.append(info)
    return ref


def _sorteios_honestos(R: Optional[np.ndarray], n: int, tecnica: str, confianca: int, n_sorteios: int,
                       rng: np.random.Generator) -> np.ndarray:
    """Estatistica de `n_sorteios` lotes honestos de tamanho n: cada valor
    vem da referencia R com probabilidade confianca/5, senao da regra teorica."""
    w = confianca / 5
    k_ref = rng.binomial(n, w, size=n_sorteios) if 0 < w < 1 else np.full(n_sorteios, n if w == 1 else 0)
    somas = np.zeros((n_sorteios, 10))
    if w > 0:
        um_digito = tecnica in ("benford", "terminacao")  # cada valor tem um digito so
        rotulos = R.argmax(axis=1) if um_digito else None
        R32 = None if um_digito else R.astype(np.float32)
        bloco = max(1, _MAX_ELEMENTOS // n)
        for ini in range(0, n_sorteios, bloco):
            fim = min(ini + bloco, n_sorteios)
            idx = rng.integers(0, len(R), size=(fim - ini, n))
            usa = np.arange(n)[None, :] < k_ref[ini:fim, None]
            if um_digito:
                # conta os rotulos sorteados; posicoes nao usadas vao para a casa 10, descartada
                lab = np.where(usa, rotulos[idx], 10) + 11 * np.arange(fim - ini)[:, None]
                somas[ini:fim] = np.bincount(lab.ravel(), minlength=11 * (fim - ini)).reshape(-1, 11)[:, :10]
            else:
                for d in range(10):
                    somas[ini:fim, d] = (R32[:, d][idx] * usa).sum(axis=1)
    if w < 1:
        somas += rng.multinomial(n - k_ref, _TEORICA[tecnica])
    return estatistica_digitos(somas, tecnica)


def p_digitos_coluna(ref_coluna, coluna_lote, tecnica: str, confianca: int = 5, n_sorteios: int = 1000,
                     rng: Optional[np.random.Generator] = None) -> dict:
    """p-valor bicaudal de uma coluna do lote. `ref_coluna`: contagens da
    referencia (preparar_referencia) ou o motivo de nao se aplicar.
    Retorna {'p', 'estatistica', 'mediana_honesta', 'n'} ou {'p': None, 'motivo'}."""
    rng = rng if rng is not None else np.random.default_rng(0)
    if tecnica == "shannon" and confianca < 5:
        return {"p": None, "motivo": "não há regra teórica aceita para a variedade de todos os dígitos; "
                                     "o Shannon só opina com confiança na referência 5"}
    ap = aplicabilidade_digitos(coluna_lote, tecnica)
    if not ap["aplicavel"]:
        return {"p": None, "motivo": f"no lote: {ap['motivo']}"}
    if confianca > 0 and isinstance(ref_coluna, str):
        return {"p": None, "motivo": f"na referência: {ref_coluna}"}
    L = contagens_digitos(coluna_lote, tecnica)
    obs = float(estatistica_digitos(L.sum(axis=0), tecnica))
    R = None if confianca == 0 else ref_coluna
    honestos = _sorteios_honestos(R, len(L), tecnica, confianca, n_sorteios, rng)
    med = float(np.median(honestos))
    p = (1 + int(np.sum(np.abs(honestos - med) >= abs(obs - med) - 1e-12))) / (n_sorteios + 1)
    res = {"p": float(p), "estatistica": obs, "mediana_honesta": med, "n": len(L)}
    if confianca < 5 and obs < LIMIAR_MAD[tecnica]:
        # parte teorica: o desvio precisa ser relevante pelo MAD (excesso de poder)
        res.update(p=1.0, nota=f"MAD {obs:.4f} abaixo do limite de relevância {LIMIAR_MAD[tecnica]}")
    return res


def simes(pvalores) -> Optional[float]:
    """p-valor global de Simes (1986): min(m * p_(i) / i). None se vazio."""
    p = np.sort([x for x in pvalores if x is not None])
    if len(p) == 0:
        return None
    return float(min(1.0, np.min(len(p) * p / np.arange(1, len(p) + 1))))


# ---------------------------------------------------------------------------
# Tecnicas por registro e estatisticas publicadas
# ---------------------------------------------------------------------------

def p_registros(scores_lote, limite: float) -> dict:
    """Teste binomial: registros do lote acima do limite (esperado 5%)."""
    scores = np.asarray(scores_lote, dtype=float)
    k, n = int(np.sum(scores >= limite)), len(scores)
    p = binomtest(k, n, TAXA_ESPERADA_REGISTROS, alternative="greater").pvalue
    return {"p": float(p), "achado": f"{k} de {n} registros acima do limite "
                                     f"(esperado por acaso: {TAXA_ESPERADA_REGISTROS * n:.0f})"}


def conferir_publicadas(estatisticas: pd.DataFrame) -> Dict[str, dict]:
    """GRIM e SPRITE sobre uma tabela de estatisticas publicadas, com as
    colunas 'media' e 'n' e, para o SPRITE, 'dp', 'minimo' e 'maximo'.
    Medias e desvios-padrao devem vir como TEXTO, para manter as casas
    decimais publicadas ("3.50" e nao 3.5)."""
    faltando = [c for c in ("media", "n") if c not in estatisticas.columns]
    if faltando:
        raise ValueError(f"estatisticas_publicadas precisa das colunas {faltando}.")
    medias = estatisticas["media"]
    if not all(isinstance(m, str) for m in medias):
        raise ValueError("Informe 'media' (e 'dp') como texto, para manter as casas decimais publicadas "
                         "(ex.: \"3.50\", e nao 3.5).")
    grim = [grim_test(m, int(n)) for m, n in zip(medias, estatisticas["n"])]
    impossiveis = [i for i, r in enumerate(grim) if not r["consistent"]]
    saida = {"grim": {"p": 0.0 if impossiveis else 1.0,
                      "achado": f"{len(impossiveis)} de {len(grim)} médias impossíveis com o N informado",
                      "linhas_impossiveis": impossiveis}}
    colunas_sprite = ("dp", "minimo", "maximo")
    if not all(c in estatisticas.columns for c in colunas_sprite):
        saida["sprite"] = {"p": None, "motivo": "informe 'dp', 'minimo' e 'maximo' (limites da escala)"}
        return saida
    testadas, sem_amostra = 0, []
    for i, linha in enumerate(estatisticas.itertuples(index=False)):
        if i in impossiveis or not isinstance(linha.dp, str):
            continue  # media ja impossivel (GRIM) ou DP nao informado
        testadas += 1
        if not sprite_test(linha.media, linha.dp, int(linha.n), int(linha.minimo), int(linha.maximo))["feasible"]:
            sem_amostra.append(i)
    if testadas == 0:
        saida["sprite"] = {"p": None, "motivo": "nenhum desvio-padrão com média possível para conferir"}
    else:
        saida["sprite"] = {"p": 0.0 if sem_amostra else 1.0,
                           "achado": f"{len(sem_amostra)} de {testadas} desvios-padrão sem amostra possível "
                                     "(busca heurística: indício, e não prova)",
                           "linhas_sem_amostra": sem_amostra}
    return saida


# ---------------------------------------------------------------------------
# Laudo
# ---------------------------------------------------------------------------

def _achado_digitos(por_coluna: dict, alpha: float) -> str:
    opinaram = {c: r for c, r in por_coluna.items() if r["p"] is not None}
    fora = [c for c, r in opinaram.items() if r["p"] <= alpha]
    texto = f"{len(fora)} de {len(opinaram)} colunas fora do esperado"
    if fora:
        texto += ": " + ", ".join(f"{c} ({opinaram[c]['estatistica']:.3f}; honestas ~{opinaram[c]['mediana_honesta']:.3f})"
                                  for c in fora[:5])
        if len(fora) > 5:
            texto += f" e mais {len(fora) - 5}"
    return texto


def _motivo_digitos(por_coluna: dict) -> str:
    """Motivo de uma tecnica de digitos nao opinar: o motivo unico, se for o
    mesmo em todas as colunas, ou o motivo de cada coluna, com o nome dela."""
    motivos = {r["motivo"] for r in por_coluna.values()}
    if len(motivos) == 1:
        return motivos.pop()
    texto = "; ".join(f"{c}: {r['motivo']}" for c, r in list(por_coluna.items())[:3])
    if len(por_coluna) > 3:
        texto += f"; e mais {len(por_coluna) - 3} colunas"
    return texto


def gerar_laudo(X_lote, nomes, referencia_digitos: list, registros: Dict[str, tuple],
                excluidas: Optional[Dict[str, str]] = None, estatisticas_publicadas: Optional[pd.DataFrame] = None,
                confianca_referencia: int = 5, rigor: int = 5, n_sorteios: int = 1000,
                random_state: int = 42) -> dict:
    """Monta o laudo do lote.

    `registros`: {tecnica: (scores brutos do lote, limite)} para as
    tecnicas por registro disponiveis; `excluidas`: {tecnica: motivo} das
    que ficaram de fora no fit. Retorna {'tabela' (DataFrame, uma linha por
    tecnica e a linha 'juntas'), 'detalhes', 'confianca_referencia',
    'rigor', 'alpha', 'p_juntas', 'suspeicao_juntas', 'media_simples'}."""
    confianca_referencia = _validar_nivel("confianca_referencia", confianca_referencia)
    rigor = _validar_nivel("rigor", rigor)
    alpha = ALPHA_POR_RIGOR[rigor]
    excluidas = excluidas or {}
    X = np.asarray(X_lote, dtype=float)
    rng = np.random.default_rng(random_state)
    resultado, detalhes = {}, {}

    for tec in ("isolation_forest", "autoencoder"):
        if tec in registros:
            resultado[tec] = p_registros(*registros[tec])
        else:
            resultado[tec] = {"p": None, "motivo": excluidas.get(tec, "técnica não ajustada")}

    for tec in TECNICAS_DIGITOS:
        por_coluna = {nome: p_digitos_coluna(referencia_digitos[j][tec], X[:, j], tec, confianca_referencia,
                                             n_sorteios, rng) for j, nome in enumerate(nomes)}
        detalhes[tec] = por_coluna
        p = simes(r["p"] for r in por_coluna.values())
        if p is None:
            resultado[tec] = {"p": None, "motivo": _motivo_digitos(por_coluna)}
        else:
            resultado[tec] = {"p": p, "achado": _achado_digitos(por_coluna, alpha)}

    if estatisticas_publicadas is None:
        for tec in ("grim", "sprite"):
            resultado[tec] = {"p": None, "motivo": "nenhuma estatística publicada foi informada"}
    else:
        publicadas = conferir_publicadas(estatisticas_publicadas)
        resultado.update(publicadas)
        detalhes.update(publicadas)

    p_juntas = simes(r["p"] for r in resultado.values())
    suspeicoes = [100 * (1 - r["p"]) for r in resultado.values() if r["p"] is not None]
    linhas = []
    for tec in TECNICAS_LAUDO:
        r = resultado[tec]
        aplicou = r["p"] is not None
        linhas.append({"tecnica": NOMES_LAUDO[tec], "olhou": OLHOU[tec], "aplicou": aplicou,
                       "suspeicao": round(100 * (1 - r["p"]), 1) if aplicou else None,
                       "acusa": bool(r["p"] <= alpha) if aplicou else None,
                       "achado": r.get("achado") if aplicou else r.get("motivo")})
    n_acusam = sum(bool(l["acusa"]) for l in linhas)
    linhas.append({"tecnica": "Juntas", "olhou": "todas as que opinaram", "aplicou": p_juntas is not None,
                   "suspeicao": None if p_juntas is None else round(100 * (1 - p_juntas), 1),
                   "acusa": None if p_juntas is None else bool(p_juntas <= alpha),
                   "achado": f"{n_acusam} de {len(suspeicoes)} técnicas acusam (Simes)"})
    return {"tabela": pd.DataFrame(linhas), "detalhes": detalhes, "p_por_tecnica": {t: resultado[t]["p"] for t in TECNICAS_LAUDO},
            "confianca_referencia": confianca_referencia, "rigor": rigor, "alpha": alpha, "p_juntas": p_juntas,
            "suspeicao_juntas": None if p_juntas is None else 100 * (1 - p_juntas),
            "media_simples": float(np.mean(suspeicoes)) if suspeicoes else None}
