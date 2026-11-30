#!/usr/bin/env python
"""Write the list of held-out pairs the evaluations play (data/eval_pairs_heldout.jsonl):
every pair of the held-out tasks, sorted by case id.

    python scripts/make_eval_pairs.py [--out data/eval_pairs_heldout.jsonl]

One JSON line per pair: its case id, pair type, task, the two solutions' pass
rates on the hidden tests, and `gap`: "correct_vs_buggy", or for two buggy
solutions "equal", "under20" or "20plus" by the difference of their pass
rates (0, under 20 points, 20 points or more). The evaluations read only the
case ids (eval.case_file).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, resolve_path  # noqa: E402
from src.data import load_dataset  # noqa: E402
from src.quality import ensure_quality  # noqa: E402
from src.sandbox import Sandbox  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--out", default="data/eval_pairs_heldout.jsonl")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    dataset = load_dataset(cfg.data)
    ensure_quality(cfg, dataset, Sandbox(cfg.sandbox))
    cases = dataset.cases_for("eval", seed=cfg.data.split_seed, pairs_per_type=cfg.data.pairs_per_type)
    with open(resolve_path(args.out), "w", encoding="utf-8", newline="\n") as f:
        for case in sorted(cases, key=lambda c: c.case_id):
            pass_frac = [dataset.pass_frac(s.solution_id) for s in case.solutions]
            if case.pair_type == "correct_vs_buggy":
                gap = "correct_vs_buggy"
            else:
                d = abs(pass_frac[0] - pass_frac[1])
                gap = "equal" if d == 0 else "under20" if d < 0.2 else "20plus"
            f.write(json.dumps({"case_id": case.case_id, "pair_type": case.pair_type, "source": "held_out_task",
                                "task_id": case.task_id, "pass_frac": pass_frac, "gap": gap}) + "\n")
    print(f"wrote {len(cases)} pairs to {args.out}")


if __name__ == "__main__":
    main()
