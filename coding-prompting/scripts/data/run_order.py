"""The order the runs play the consensus pairs in, and the pairs of Figure 4.

    python scripts/data/run_order.py

data/run_order.json:
  eval, train   each split's consensus pairs (data/labels/consensus_<split>.jsonl), in the
                order a run plays them: the first n games of a run are the first n pairs
                here. The pairs of the tasks in DEFERRED come last; the others first, in
                a random order, then the deferred ones, also at random, both drawn from
                one generator (seed 0).
  figure4       the 200 pairs of Figure 4 (Sol 6 writes, Luna 6 judges): the 215
                consensus pairs of both splits, sorted, shuffled (seed 20260926), the
                first 200.
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drp_coding.data import CONSENSUS, RUN_ORDER, labelled, load_pairs, pair_key, winners  # noqa: E402

DEFERRED = tuple(f"evalplus/HumanEval_{n}" for n in (
    110, 122, 124, 127, 133, 140, 141, 150, 153, 18, 24, 3, 39, 51, 55, 57, 59, 68, 78, 83, 95, 99))
FIGURE4_SEED = 20260926
FIGURE4_PAIRS = 200


def play_order(case_ids):
    """The cases as a run draws them (see the module docstring)."""
    rng = random.Random(0)
    fresh = [c for c in case_ids if c.split("#", 1)[0] not in DEFERRED]
    later = [c for c in case_ids if c.split("#", 1)[0] in DEFERRED]
    rng.shuffle(fresh)
    rng.shuffle(later)
    return fresh + later


def build() -> dict:
    """data/run_order.json's content."""
    pairs = load_pairs()
    out = {}
    for split in ("eval", "train"):
        ranking = winners(CONSENSUS[split])
        ranked = [c for c, case in pairs.items() if case.split == split and labelled(case, ranking).better_index is not None]
        out[split] = play_order(ranked)
    keys = sorted({pair_key(c) for c in out["eval"] + out["train"]})
    random.Random(FIGURE4_SEED).shuffle(keys)
    by_key = {pair_key(c): c for c in out["eval"] + out["train"]}
    out["figure4"] = [by_key[k] for k in keys[:FIGURE4_PAIRS]]
    return out


def main():
    out = build()
    RUN_ORDER.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {RUN_ORDER}: " + ", ".join(f"{k} {len(v)}" for k, v in out.items()))


if __name__ == "__main__":
    main()
