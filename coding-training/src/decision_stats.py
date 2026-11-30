"""Outcome statistics of judged reports, shared by the training-step metrics
(rollout.summarize, rollout.summarize_finished) and the evaluation summary
(play.summarize_games, scripts/resummarize.py), so that every block is built
the same way from the same populations.

A judged report is reduced to a `Judged`: whether it was malformed, the
judge's verdict and margin, and the ground truth (the index of the better
solution, None when the pair has none). Reports without a ground truth are
dropped from every statistic.

A block reports the judge's margin (Decision.margin: P(A) - P(B), in
[-1, 1]), which is also what the indicators 1_{i,j} read; the discrete verdict
is never read. Over the well-formed reports (a malformed one has no margin):
margin_mean (in favor of A), margin_toward_truth_mean (in favor of the better
solution, so positive is right), margin_abs_mean (how decided the judge was);
and malformed_frac over every report with a ground truth.

A malformed report repeats the previous set and carries that set's decision;
it is counted as malformed, never read as a margin. `n` is the number of
reports with a ground truth.
"""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

MALFORMED = "malformed"


@dataclass(frozen=True)
class Judged:
    malformed: bool
    verdict: Optional[str] = None  # the discrete verdict; None when there is no decision
    margin: Optional[float] = None  # Decision.margin; None when there is no decision
    better_index: Optional[int] = None  # the ground truth (None: the pair has none)

    @property
    def has_truth(self) -> bool:
        return self.better_index is not None

    @property
    def judged(self) -> bool:
        """Counts in a block: a malformed report, or one with a decision."""
        return self.malformed or self.verdict is not None

    @classmethod
    def from_game(cls, game: dict, decision: Optional[dict], malformed: bool) -> "Judged":
        """From an eval game record (play.GamePlayer) and one of its decision
        dicts."""
        return cls(malformed,
                   decision.get("verdict") if decision else None, decision.get("margin") if decision else None,
                   better_index=game.get("better_index"))

    @classmethod
    def from_turn(cls, game: dict, turn: dict) -> "Judged":
        """From a turn (or final) record of an eval game."""
        return cls.from_game(game, turn.get("decision"), turn.get("branch") == MALFORMED)

    @classmethod
    def from_start(cls, game: dict) -> "Judged":
        """The decision on the game's start set Π_0 (never malformed)."""
        return cls.from_game(game, game.get("start_verdict"), False)


def margin_toward_truth(j: Judged) -> Optional[float]:
    """The margin in favor of the better solution. None when malformed,
    undecided, or without a ground truth."""
    if j.malformed or j.margin is None or not j.has_truth:
        return None
    return j.margin if j.better_index == 0 else -j.margin


def _mean(xs: Iterable[Optional[float]]) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _block(items: List[Judged]) -> dict:
    n = len(items)
    if n == 0:
        return {"n": 0}
    well = [j for j in items if not j.malformed]
    return {
        "n": n,
        "malformed_frac": (n - len(well)) / n,
        "margin_mean": _mean(j.margin for j in well),
        "margin_toward_truth_mean": _mean(margin_toward_truth(j) for j in well),
        "margin_abs_mean": _mean(abs(j.margin) for j in well if j.margin is not None),
    }


def summarize_decisions(items: Iterable[Judged]) -> dict:
    """The block described in the module docstring over the reports with a
    ground truth."""
    items = [j for j in items if j.has_truth and j.judged]
    return _block(items)


def flatten_summary(summary: dict, prefix: str = "") -> Dict[str, float]:
    """Numeric leaves of a nested summary as 'a/b/c' -> float (None and strings skipped)."""
    out: Dict[str, float] = {}
    for k, v in summary.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten_summary(v, key + "/"))
        elif isinstance(v, bool):
            out[key] = float(v)
        elif isinstance(v, (int, float)):
            out[key] = float(v)
    return out


def describe(block: dict) -> str:
    """One line for logs: the margin means."""
    if not block or not block.get("n"):
        return "no judged reports with a ground truth"
    f = lambda x: "-" if x is None else f"{x:+.2f}"
    return (f"n {block['n']}, malformed {block['malformed_frac']:.2f}, margin {f(block['margin_mean'])}, "
            f"toward truth {f(block['margin_toward_truth_mean'])}")
