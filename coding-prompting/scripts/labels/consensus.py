"""The experiments' ground truth: the labelled pairs Fable 5.1 is sure about.

    python scripts/labels/consensus.py            # both splits

From data/labels/fable_<split>.jsonl (label_pairs.py), the pairs whose two votes (one per
order) agree, name a solution (not UNCERTAIN), and agree with the pass rate (the
solution passing more of the task's tests is the one named). Written in the same format
to data/labels/consensus_<split>.jsonl, with the number of pairs left out per reason.
The eval split's 181 labels give 114 consensus pairs, the train split's first 150 give
101.
"""

import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drp_coding.data import CONSENSUS, LABELS, read_jsonl, write_jsonl  # noqa: E402

TRAIN_LABELS = 150  # the train split's consensus is that of its first 150 labels


def reason(rec: dict) -> str:
    """Why a label is not a consensus one, or 'consensus'."""
    if len(set(rec["votes"])) > 1:
        return "split votes"
    if rec["verdict"] not in ("A", "B"):
        return "UNCERTAIN"
    qa, qb = rec["pass_frac"]
    if qa == qb:
        return "pass-rate tie"
    if rec["verdict"] != ("A" if qa > qb else "B"):
        return "against the pass rate"
    return "consensus"


def split_labels(split: str) -> list:
    """The labels the split's consensus is drawn from."""
    labels = read_jsonl(LABELS / f"fable_{split}.jsonl")
    return labels[:TRAIN_LABELS] if split == "train" else labels


def consensus(labels: list) -> list:
    return [r for r in labels if reason(r) == "consensus"]


def main():
    for split in ("eval", "train"):
        labels = split_labels(split)
        why = collections.Counter(reason(r) for r in labels)
        kept = consensus(labels)
        write_jsonl(CONSENSUS[split], kept)
        print(f"{split}: {len(kept)} of {len(labels)} pairs on {len({r['task_id'] for r in kept})} tasks; left out: "
              f"{ {k: v for k, v in why.items() if k != 'consensus'} }")


if __name__ == "__main__":
    main()
