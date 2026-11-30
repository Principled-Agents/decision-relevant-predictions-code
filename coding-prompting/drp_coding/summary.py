"""What the figures read off game records: whether the judge was right, and how many
assertions the agent's set held."""

import math
from typing import Sequence, Tuple

Z = 1.96


def correct(game: dict) -> bool:
    """The judge named the better solution. A malformed set (judged as the empty set) or an
    UNCERTAIN verdict counts as a miss."""
    return game["decision"]["verdict"] == "AB"[game["better_index"]]


def n_assertions(game: dict) -> int:
    """The size of the agent's set (0 for a malformed answer)."""
    return len(game["assertions"])


def wilson(k: int, n: int) -> Tuple[float, float]:
    """The 95% Wilson interval of k successes in n trials."""
    p = k / n
    denom = 1 + Z * Z / n
    centre = (p + Z * Z / (2 * n)) / denom
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / denom
    return centre - half, centre + half


def summarize(games: Sequence[dict]) -> dict:
    n = len(games)
    k = sum(correct(g) for g in games)
    well_formed = [g for g in games if not g["malformed"]]
    sizes = [n_assertions(g) for g in well_formed]
    return {
        "n_games": n,
        "accuracy": k / n if n else None,
        "accuracy_ci95": list(wilson(k, n)) if n else None,
        "n_malformed": n - len(well_formed),
        "n_uncertain": sum(g["decision"]["verdict"] == "UNCERTAIN" for g in games),
        "n_judge_defaulted": sum(bool(g["decision"]["defaulted"]) for g in games),
        "mean_assertions": sum(sizes) / len(sizes) if sizes else None,
    }
