"""Indicator variables, rewards, and termination for the memoryless second
opinion mechanism, on assertion sets.

A partition is identified with a set of assertions: adding assertions refines
it, so Π_b refines Π_a iff Π_a ⊆ Π_b. The decision is the judge's margin
between the two solutions (Decision.margin: P(A) - P(B), in [-1, 1]), and
"d(D(P_a), D(P_b)) ≥ δ" is "the margins differ by at least δ"
(mechanism.margin_delta).

Notation from the paper:
    1_{i,j} : Π_j refines Π_i and the decision differs.

Score for agent i reporting Π_i (memoryless second opinion mechanism):
    S(Π_i) - S(Π_{i-1}) + 1_{i-1,i} (2 + S(Π_{i-1}) + S(Π_i))
                        - 1_{i,i+1} (2 + S(Π_i) + S(Π_{i+1}))
The last term is estimated from sampled continuations (see rollout.py); when
the game terminates at turn i, Π_{i+1} := Π_i and the term is 0.
"""

import statistics
from typing import Callable, List, Sequence

from .assertions import AssertionSet

BRANCH_REPEAT, BRANCH_REFINE, BRANCH_NEW = "repeat", "refine", "new"
BRANCHES = (BRANCH_REPEAT, BRANCH_REFINE, BRANCH_NEW)


def flip_bonus(simplicity_previous: float, simplicity_new: float) -> float:
    """What 1_{i-1,i} multiplies: 2 + S(Π_{i-1}) + S(Π_i)."""
    return 2.0 + simplicity_previous + simplicity_new


def flip_penalty(simplicity_current: float, simplicity_next: float) -> float:
    """What 1_{i,i+1} multiplies: 2 + S(Π_i) + S(Π_{i+1})."""
    return 2.0 + simplicity_next + simplicity_current


def is_refinement(coarse: AssertionSet, fine: AssertionSet) -> bool:
    return coarse.key <= fine.key


def decision_changed(a, b, delta: float) -> bool:
    """d(D(P_a), D(P_b)) ≥ δ. `a` and `b` are judge Decisions (anything with
    `margin`): their margins differ by at least `delta` (with a little
    tolerance for rounding)."""
    return abs(a.margin - b.margin) >= delta - 1e-9


def indicator(partition_a: AssertionSet, partition_b: AssertionSet, decision_a, decision_b, delta: float) -> bool:
    """1_{a,b}: Π_b ∈ R_{Π_a} and the decision changed (see decision_changed)."""
    return is_refinement(partition_a, partition_b) and decision_changed(decision_a, decision_b, delta)


def terminates(history: Sequence[AssertionSet], new_partition: AssertionSet,
               simplicity: Callable[[AssertionSet], float]) -> bool:
    """The game (history Π_0..Π_{i-1} plus the new report Π_i) terminates iff
    there is some j < i with Π_j = Π_i and S(Π_j) = S(Π_k) for all k in
    {j, ..., i}. `simplicity` is S (`Simplicity.__call__`); it is deterministic
    in the set's size, and values are compared with a tolerance in case two
    sizes map to floats that should be equal. Walk backwards while the value
    matches."""
    s = simplicity(new_partition)
    for j in range(len(history) - 1, -1, -1):
        if abs(simplicity(history[j]) - s) > 1e-9:
            return False
        if history[j] == new_partition:
            return True
    return False


def apply_branch(branch: str, reported: AssertionSet, previous: AssertionSet) -> AssertionSet:
    """The partition a report stands for, given its branch.

    repeat ("done" in the prompt): the previous set exactly.
    refine ("add"):  the previous set plus the listed assertions.
    new:             the listed assertions alone.
    The indicators use actual set inclusion regardless of the branch, so a
    'new' report that happens to be a superset still counts as a refinement.
    """
    if branch == BRANCH_REPEAT:
        return previous
    if branch == BRANCH_REFINE:
        return previous.union(reported)
    if branch == BRANCH_NEW:
        return reported
    raise ValueError(f"unknown branch {branch!r}")


def memoryless_second_opinion_reward(
    simplicity_previous: float,
    simplicity_new: float,
    indicator_previous_new: bool,
    next_turn_penalties: List[float],
) -> float:
    """Score for one turn (agent i reporting Π_i):

        S(Π_i) - S(Π_{i-1}) + 1_{i-1,i} flip_bonus(S(Π_{i-1}), S(Π_i))
                            - 1_{i,i+1} flip_penalty(S(Π_i), S(Π_{i+1}))

    next_turn_penalties holds one entry per sampled next turn, each equal to
    1_{i,i+1} * flip_penalty(S(Π_i), S(Π_{i+1})) (next_turn_penalty); pass []
    when the game terminated at this turn (then Π_{i+1} := Π_i and the
    indicator is 0).
    """
    penalty = statistics.fmean(next_turn_penalties) if next_turn_penalties else 0.0
    bonus = flip_bonus(simplicity_previous, simplicity_new) if indicator_previous_new else 0.0
    return simplicity_new - simplicity_previous + bonus - penalty


def next_turn_penalty(
    partition: AssertionSet,
    next_partition: AssertionSet,
    decision,
    next_decision,
    simplicity_current: float,
    simplicity_next: float,
    delta: float,
) -> float:
    """1_{i,i+1} * flip_penalty(S(Π_i), S(Π_{i+1})) for one sampled continuation."""
    if not indicator(partition, next_partition, decision, next_decision, delta):
        return 0.0
    return flip_penalty(simplicity_current, simplicity_next)
