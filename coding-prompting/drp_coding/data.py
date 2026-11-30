"""The pairs of solutions the experiments are played on, and their labels.

  data/tasks.jsonl       the tasks (scripts/data/build_pairs.py): split (eval or train),
                         entry point, description, and the program the labeller checks
                         the hidden tests' expectations with
  data/pairs.jsonl       the buggy-vs-buggy pairs (scripts/data/build_pairs.py): both
                         solutions' ids, programs, and pass rates on the task's tests
  data/labels/           Fable 5.1's labels of the pairs (scripts/labels/label_pairs.py) and
                         the consensus pairs kept from them (scripts/labels/consensus.py):
                         the experiments' ground truth
  data/run_order.json    the order the runs play the consensus pairs in, and the pairs of
                         Figure 4 (scripts/data/run_order.py)
"""

import gzip
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TASKS = DATA / "tasks.jsonl"
PAIRS = DATA / "pairs.jsonl"
LABELS = DATA / "labels"
CONSENSUS = {"eval": LABELS / "consensus_eval.jsonl", "train": LABELS / "consensus_train.jsonl"}
RUN_ORDER = DATA / "run_order.json"


def read_jsonl(path: Path) -> List[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


@dataclass(frozen=True)
class Solution:
    solution_id: str  # <task_id>#<model>-t<temperature>-<sample>
    program: str
    pass_frac: float  # the fraction of the task's counted tests it passes (below 1: it is buggy)


@dataclass(frozen=True)
class Case:
    """A pair of buggy solutions to one task, in the order the agent and the judge see them
    (A first); `better_index` is the better one's index under the ground truth, or None."""

    case_id: str  # <task_id>#<A's suffix>|<B's suffix>
    task_id: str
    split: str
    description: str
    solutions: Tuple[Solution, Solution]
    better_index: Optional[int] = None

    @property
    def programs(self) -> Tuple[str, str]:
        return tuple(s.program for s in self.solutions)

    def swapped(self) -> "Case":
        """The pair shown the other way round (B first)."""
        a, b = self.solutions
        return replace(self, case_id=swapped_case_id(self.case_id), solutions=(b, a),
                       better_index=None if self.better_index is None else 1 - self.better_index)


def swapped_case_id(case_id: str) -> str:
    task, sols = case_id.split("#", 1)
    return task + "#" + "|".join(reversed(sols.split("|")))


def pair_key(case_id: str) -> Tuple[str, Tuple[str, ...]]:
    """A pair's identity, whatever its order: (task, its two solution suffixes sorted)."""
    task, codes = case_id.split("#", 1)
    return task, tuple(sorted(codes.split("|")))


def load_tasks(path: Path = TASKS) -> Dict[str, dict]:
    return {rec["task_id"]: rec for rec in read_jsonl(path)}


def load_pairs(path: Path = PAIRS, tasks_path: Path = TASKS) -> Dict[str, Case]:
    """Every pair by its id, in data/pairs.jsonl's order (task order)."""
    tasks = load_tasks(tasks_path)
    out = {}
    for rec in read_jsonl(path):
        task = tasks[rec["task_id"]]
        sols = tuple(Solution(s["solution_id"], s["program"], s["pass_frac"]) for s in rec["solutions"])
        out[rec["case_id"]] = Case(rec["case_id"], rec["task_id"], task["split"], task["description"], sols)
    return out


def winners(path: Path) -> Dict[FrozenSet[str], Optional[str]]:
    """The better solution's id per labelled pair of a labels file, keyed by the pair's
    solution ids, or None where the labels give no ranking (an UNCERTAIN, or two records of
    the pair naming different winners). A record's verdict A names its first solution."""
    picks: Dict[FrozenSet[str], set] = {}
    for rec in read_jsonl(path):
        if rec.get("verdict") not in ("A", "B", "UNCERTAIN"):
            continue
        ids = rec["solution_ids"]
        picks.setdefault(frozenset(ids), set()).add("TIE" if rec["verdict"] == "UNCERTAIN" else ids["AB".index(rec["verdict"])])
    return {pair: (next(iter(w)) if len(w) == 1 and "TIE" not in w else None) for pair, w in picks.items()}


def labelled(case: Case, ranking: Dict[FrozenSet[str], Optional[str]]) -> Case:
    """The case with its better solution under a ranking (winners)."""
    ids = [s.solution_id for s in case.solutions]
    winner = ranking.get(frozenset(ids))
    return replace(case, better_index=None if winner is None else ids.index(winner))


def run_cases(split: str, order: str, n_games: int, only: Optional[str] = None) -> List[Tuple[int, Case]]:
    """The games a run plays, as (game id, case): the first `n_games` consensus pairs of the
    split in the run order (the game id is the place in that order), labelled with the
    consensus, shown B first when `order` is 'ba'; with `only`, just the pairs on the run
    order's list of that name (Figure 4's)."""
    if order not in ("ab", "ba"):
        raise ValueError(f"order is 'ab' or 'ba', not {order!r}")
    run_order = json.loads(RUN_ORDER.read_text(encoding="utf-8"))
    ids = run_order[split]
    if n_games > len(ids):
        raise ValueError(f"{n_games} games, but the {split} split has {len(ids)} consensus pairs")
    games = list(enumerate(ids[:n_games]))
    if only is not None:
        keep = {pair_key(c) for c in run_order[only]}
        games = [(i, c) for i, c in games if pair_key(c) in keep]
    pairs, ranking = load_pairs(), winners(CONSENSUS[split])
    out = []
    for i, c in games:
        case = labelled(pairs[c], ranking)
        if case.better_index is None:
            raise ValueError(f"{c} has no consensus label")
        out.append((i, case.swapped() if order == "ba" else case))
    return out
