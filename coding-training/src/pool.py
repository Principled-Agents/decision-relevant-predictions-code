"""The game pool: B active games, each advanced by one turn per training step.

A game is a sequence of reports Π_0, Π_1, ... on one case (a pair of
solutions to compare). The pool holds the current state of every game (the
previous report and the history needed for the termination rule). After each
step the caller hands back, for every game, the chosen successor partition or
None (terminated / hit the turn cap), and the pool advances or replaces the
game with a fresh one, so the state distribution tracks the policy with one
step of lag.
"""

import random
from dataclasses import dataclass, replace
from typing import List, Optional, Tuple

from .assertions import AssertionSet
from .config import Config
from .data import Case, Dataset, Task


@dataclass(frozen=True)
class GameState:
    game_id: int
    case: Case
    task: Task
    turn: int  # index i of the report about to be made (1-based)
    previous: AssertionSet  # Π_{i-1}
    history: Tuple[AssertionSet, ...]  # Π_0 .. Π_{i-1}
    started_step: int


def state_pass_frac(state: GameState, dataset: Dataset) -> List[Optional[float]]:
    """Per solution: the hidden-test pass rate."""
    return [dataset.pass_frac(s.solution_id) for s in state.case.solutions]


def state_better_index(state: GameState, dataset: Dataset) -> Optional[int]:
    """The ground truth of a pair game (Dataset.better_index)."""
    return dataset.better_index(state.case)


class CaseSampler:
    """Cycles through shuffled cases, taking turns across the pair types
    present, so the two pair types are played equally often however many
    pairs each one has. Within a pair type the cases cycle in a shuffled
    order."""

    def __init__(self, cases: List[Case], rng: random.Random):
        if not cases:
            raise ValueError("no cases to sample from")
        self.rng = rng
        if len({c.pair_type for c in cases}) > 1:
            self._queues = {t: [c for c in cases if c.pair_type == t] for t in sorted({c.pair_type for c in cases})}
        else:
            self._queues = {None: list(cases)}
        self._order = list(self._queues)
        self._turn = 0
        self._pos = {k: 0 for k in self._queues}
        for q in self._queues.values():
            self.rng.shuffle(q)

    def draw(self) -> Case:
        key = self._order[self._turn % len(self._order)]
        self._turn += 1
        q = self._queues[key]
        if self._pos[key] >= len(q):
            self.rng.shuffle(q)
            self._pos[key] = 0
        c = q[self._pos[key]]
        self._pos[key] += 1
        return c


class GamePool:
    def __init__(self, dataset: Dataset, split: str, cfg: Config, seed: int = 0, n_games: Optional[int] = None,
                 skip_games: int = 0, candidate_pool=None):
        self.dataset = dataset
        self.mech = cfg.mechanism
        self.cfg = cfg.pool
        self.rng = random.Random(seed)
        # the task's tests drawn by their outcomes on the pair, for the start sets (test_sampler.CandidatePool)
        self.candidate_pool = candidate_pool
        if candidate_pool is None:
            raise ValueError("the start sets need a CandidatePool (TurnEngine.candidate_pool)")
        cases = dataset.cases_for(split, seed=cfg.data.split_seed, pairs_per_type=cfg.data.pairs_per_type)
        self.sampler = CaseSampler(cases, self.rng)
        self.n_cases = len(cases)
        # a resumed run (pool.skip_games): move past the cases the earlier run already played, in its order; its
        # game ids and started count continue after the earlier run's, so the records never reuse a game id and
        # the final "games started" line is the count to skip for a further resume
        self.skipped_games = skip_games
        for _ in range(skip_games):
            self.sampler.draw()
        self._next_id = skip_games
        self.games_started = skip_games
        self.games_finished = 0
        self.turns_played = 0
        n = self.cfg.games_per_step if n_games is None else n_games
        self.games: List[GameState] = [self.fresh_game(0) for _ in range(n)]

    def start_set(self, task: Task, case: Case) -> AssertionSet:
        """Π_0 of a fresh game: a uniformly random number, 0 to
        mechanism.start_tests_max, of the task's tests, drawn by their outcomes
        on `case` (test_sampler)."""
        n = self.rng.randint(0, self.mech.start_tests_max)
        start, _ = self.candidate_pool.sample(case, task, n, self.rng)
        return start

    def new_state(self, case: Case, game_id: int, step: int) -> GameState:
        """A turn-1 state on `case`: draws the start set."""
        task = self.dataset.tasks[case.task_id]
        start = self.start_set(task, case)
        return GameState(game_id, case, task, 1, start, (start,), step)

    def fresh_game(self, step: int) -> GameState:
        gid = self._next_id
        self._next_id += 1
        self.games_started += 1
        return self.new_state(self.sampler.draw(), gid, step)

    def states(self) -> List[GameState]:
        return list(self.games)

    def advance(self, successors: List[Optional[AssertionSet]], step: int) -> List[bool]:
        """Advance every game: `successors[k]` is game k's chosen Π_i, or None
        when it terminated. Games at the turn cap are restarted too. Returns,
        per game, whether it finished (and was replaced by a fresh one)."""
        assert len(successors) == len(self.games)
        return self.advance_games(range(len(self.games)), successors, step)

    def advance_games(self, indices, successors: List[Optional[AssertionSet]], step: int) -> List[bool]:
        finished = []
        for idx, nxt in zip(indices, successors):
            state = self.games[idx]
            self.turns_played += 1
            done = nxt is None or state.turn >= self.mech.max_turns
            finished.append(done)
            if done:
                self.games_finished += 1
                self.games[idx] = self.fresh_game(step)
            else:
                self.games[idx] = replace(state, turn=state.turn + 1, previous=nxt, history=state.history + (nxt,))
        return finished
