"""
ModuleSprite.py

SPRITE (Sample Parameter Reconstruction via Iterative TEchniques) -
verifica se existe uma amostra plausivel de N valores inteiros, dentro de
um intervalo [min_val, max_val] (ex.: escala Likert 1-5), cuja media E
desvio-padrao reconstroem simultaneamente os valores reportados.

Diferenca em relacao ao GRIM: o GRIM so checa a media. O Sprite tambem
checa o desvio-padrao, o que e uma restricao muito mais forte, exige
encontrar (ou nao) uma amostra concreta que satisfaca as duas condicoes
ao mesmo tempo.

IMPORTANTE - limitacao desta implementacao:
Este e um algoritmo de busca heuristica (hill-climbing com reinicios
aleatorios), como na proposta original de Heathers et al. Se ele NAO
encontra uma amostra valida dentro do orcamento de busca (iteracoes x
reinicios), isso e EVIDENCIA de inconsistencia, mas NAO e uma prova
matematica de impossibilidade. Isso e reportado explicitamente no
resultado (`feasible=False` com `reason="no_solution_found"`), para nao
superestimar a garantia do teste.

Referencia:
    HEATHERS, J. A. J. et al. Recovering the Data from the Peer-Review
    Process I: The SPRITE Case. PeerJ Preprints, 2018.
"""

from typing import Optional

import numpy as np

from fakenumdetect.ModuleExcecoes import InsufficientDataError

from fakenumdetect.estatisticas.ModuleGrim import (
    parse_decimal_places,
    round_half_up,
    round_half_even,
    grim_test,
)


def _sd_matches(current_sd: float, target_sd: float, decimals: int) -> bool:
    up = round_half_up(current_sd, decimals)
    even = round_half_even(current_sd, decimals)
    return target_sd in (up, even)


def _build_initial_sample(predicted_sum: int, n: int, min_val: int, max_val: int,
                           rng: np.random.Generator) -> np.ndarray:
    if predicted_sum < n * min_val or predicted_sum > n * max_val:
        raise ValueError(
            "A soma prevista pela media reportada esta fora dos limites da escala "
            f"[{min_val}, {max_val}] para n={n}."
        )
    base, remainder = divmod(predicted_sum, n)
    sample = np.full(n, base, dtype=int)
    if remainder > 0:
        idx = rng.choice(n, size=remainder, replace=False)
        sample[idx] += 1
    return sample


def _step(sample: np.ndarray, increase_variance: bool, min_val: int, max_val: int,
          mean_val: float, rng: np.random.Generator) -> bool:
    """Aplica um passo (+1 em um elemento, -1 em outro) que preserva a soma.

    Retorna False se nao houver movimento possivel (busca travada).
    """
    if increase_variance:
        down_candidates = np.where((sample > min_val) & (sample <= mean_val))[0]
        up_candidates = np.where((sample < max_val) & (sample >= mean_val))[0]
    else:
        down_candidates = np.where((sample > min_val) & (sample >= mean_val))[0]
        up_candidates = np.where((sample < max_val) & (sample <= mean_val))[0]

    if len(down_candidates) == 0:
        down_candidates = np.where(sample > min_val)[0]
    if len(up_candidates) == 0:
        up_candidates = np.where(sample < max_val)[0]

    if len(down_candidates) == 0 or len(up_candidates) == 0:
        return False

    i = rng.choice(down_candidates)
    # o elemento que desce nao pode ser o mesmo que sobe; antes, sortear o
    # mesmo elemento encerrava a tentativa inteira (ver test_sprite.py)
    up_candidates = up_candidates[up_candidates != i]
    if len(up_candidates) == 0:
        return False
    j = rng.choice(up_candidates)

    sample[i] -= 1
    sample[j] += 1
    return True


def sprite_test(mean_str: str, sd_str: str, n: int, min_val: int, max_val: int,
                 max_iterations: int = 2000, n_restarts: int = 30,
                 random_state: Optional[int] = 42) -> dict:
    """Busca uma amostra de N inteiros em [min_val, max_val] consistente com
    a media e o desvio-padrao reportados.

    Retorna um dicionario com `feasible` (bool), a amostra encontrada
    (se houver), e o motivo caso nao seja viavel.
    """
    if n <= 1:
        raise InsufficientDataError("n deve ser maior que 1 (desvio-padrao exige ao menos 2 observacoes).")
    if min_val >= max_val:
        raise ValueError("min_val deve ser menor que max_val.")

    grim_result = grim_test(mean_str, n)
    if not grim_result["consistent"]:
        return {
            "feasible": False,
            "reason": "mean_inconsistent_with_grim",
            "grim_result": grim_result,
            "sample": None,
        }

    predicted_sum = grim_result["predicted_sum"]
    target_sd = float(sd_str)
    sd_decimals = parse_decimal_places(sd_str)

    rng = np.random.default_rng(random_state)

    try:
        _build_initial_sample(predicted_sum, n, min_val, max_val, rng)
    except ValueError as exc:
        return {
            "feasible": False,
            "reason": "mean_outside_scale_bounds",
            "detail": str(exc),
            "sample": None,
        }

    total_iterations = 0
    for restart in range(n_restarts):
        sample = _build_initial_sample(predicted_sum, n, min_val, max_val, rng)
        mean_val = predicted_sum / n
        for _ in range(max_iterations):
            total_iterations += 1
            current_sd = float(sample.std(ddof=1))
            if _sd_matches(current_sd, target_sd, sd_decimals):
                return {
                    "feasible": True,
                    "sample": sample.tolist(),
                    "achieved_sd": current_sd,
                    "restarts_used": restart + 1,
                    "iterations_used": total_iterations,
                }
            increase_variance = current_sd < target_sd
            moved = _step(sample, increase_variance, min_val, max_val, mean_val, rng)
            if not moved:
                break  # busca travada nesta tentativa, parte para o proximo reinicio

    return {
        "feasible": False,
        "reason": "no_solution_found",
        "note": (
            "Nenhuma amostra valida encontrada dentro do orcamento de busca. "
            "Isso e evidencia de inconsistencia, mas nao e uma prova matematica "
            "de impossibilidade (busca heuristica, nao exaustiva)."
        ),
        "restarts_used": n_restarts,
        "iterations_used": total_iterations,
        "sample": None,
    }