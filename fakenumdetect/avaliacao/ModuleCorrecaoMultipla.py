"""
ModuleCorrecaoMultipla.py

Correcao para multiplas comparacoes (TCC1, secao sobre o problema de
multiplas comparacoes): quando varios testes estatisticos sao aplicados
ao mesmo conjunto de dados (ex.: Benford e Terminacao de Digitos em
cada coluna de uma tabela), a chance de pelo menos um falso positivo
cresce com o numero de testes. Este modulo ajusta os p-valores antes de
decidir quais resultados sao significativos.

Metodos:
  - "bonferroni": controla a FWER (chance de QUALQUER falso positivo).
    p_ajustado = min(1, p * k). Conservador.
  - "bh": Benjamini-Hochberg, controla a FDR (proporcao esperada de
    falsos positivos entre os resultados declarados significativos).
    Usa `scipy.stats.false_discovery_control`, que implementa
    exatamente o procedimento descrito no TCC.
  - "nenhuma": sem correcao (p_ajustado = p), so para comparacao.

So entram aqui testes que produzem p-valor de verdade (Benford,
Terminacao). GRIM/SPRITE (resultado booleano) e Shannon (medida
descritiva) nao produzem p-valor e ficam de fora.

Referencias:
    BONFERRONI, C. E. Il calcolo delle assicurazioni su gruppi di teste.
    Studi in Onore del Professore Salvatore Ortu Carboni, 1935.
    BENJAMINI, Y.; HOCHBERG, Y. Controlling the false discovery rate.
    Journal of the Royal Statistical Society B, v. 57, n. 1, 1995.
"""

from typing import Iterable

import numpy as np
from scipy.stats import false_discovery_control

METODOS = ("bh", "bonferroni", "nenhuma")


def corrigir_pvalores(pvalores: Iterable[float], metodo: str = "bh", alpha: float = 0.05) -> dict:
    """Ajusta uma lista de p-valores para multiplas comparacoes.

    Retorna dict com:
      - 'p_ajustado': array com os p-valores ajustados (mesma ordem da
        entrada);
      - 'rejeitado': array booleano, True onde p_ajustado <= alpha;
      - 'metodo', 'alpha', 'n_testes'.

    Com lista vazia, devolve arrays vazios (nenhum teste aplicavel nao e
    erro: acontece, por exemplo, num dataset sem colunas aptas a Benford).
    """
    if metodo not in METODOS:
        raise ValueError(f"metodo deve ser um de {METODOS}, recebido '{metodo}'.")
    if not (0 < alpha < 1):
        raise ValueError("alpha deve estar em (0, 1).")

    p = np.asarray(list(pvalores), dtype=float)
    if np.any(np.isnan(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("p-valores devem estar em [0, 1] e nao podem ser NaN.")

    if len(p) == 0:
        ajustado = p
    elif metodo == "bh":
        ajustado = false_discovery_control(p, method="bh")
    elif metodo == "bonferroni":
        ajustado = np.minimum(1.0, p * len(p))
    else:
        ajustado = p.copy()

    return {
        "p_ajustado": ajustado,
        "rejeitado": ajustado <= alpha,
        "metodo": metodo,
        "alpha": alpha,
        "n_testes": int(len(p)),
    }
