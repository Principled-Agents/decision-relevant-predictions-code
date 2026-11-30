"""Label pairs with Claude Fable 5.1, given the code and every distinguishing hidden test.

    python scripts/labels/label_pairs.py eval            # the eval split's 182 pairs
    python scripts/labels/label_pairs.py train --limit 150

The pairs are the split's pairs in data/pairs.jsonl's order (task order), the first
--limit of them. For each task, its kept tests (data/evalplus/test_groups.jsonl) are
written as assertions (evalplus.test_assertions; duplicates and assertions longer than
2000 characters left out) and run on the task's reference program (data/tasks.jsonl: its
first correct solution); those it passes are the task's checked tests. Both solutions of
a pair run on them, and the labeller sees the task, both programs, and every checked
test whose outcome differs between the two, with the outcomes. It votes twice, once with
the pair shown the other way round, as the judge does (judge.Judge, the labeller's
prompt: it reasons, then ends with a VERDICT line).

One record per pair in data/labels/fable_<split>.jsonl:
    {"case_id", "task_id", "solution_ids", "pass_frac", "n_tests" (checked tests),
     "n_distinguishing", "verdict", "votes", "n_unparsed", "n_truncated", "texts"}
A pair whose votes all fail to parse gets no record (a rerun asks again; one eval pair,
HumanEval_39's, has none). Pairs with a record are skipped, and the answers are cached in
data/labels/cache_<split>/, so a rerun sends only what is missing. Needs the sandbox
(Linux or macOS) and the Claude Code CLI, logged in.
"""

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drp_coding.data import LABELS, load_pairs, load_tasks, read_jsonl  # noqa: E402
from drp_coding.evalplus import EVALPLUS, hidden_tests, kept_module, load_tasks as load_release, test_assertions  # noqa: E402
from drp_coding.judge import Judge, JudgeRequest  # noqa: E402
from drp_coding.llm import ModelConfig  # noqa: E402
from drp_coding.sandbox import Sandbox  # noqa: E402

LABELLER = ModelConfig("claude-fable-5-1", "claude_code", effort="high", max_tokens=16000, concurrency=12)
MAX_ASSERT_CHARS = 2000


def checked_tests(task_ids, sandbox: Sandbox, tasks: dict) -> dict:
    """task id -> its kept tests as assertions its reference program passes, in suite order."""
    release = load_release()
    hidden = hidden_tests(release)
    with (EVALPLUS / "test_groups.jsonl").open(encoding="utf-8") as f:
        kept = {rec["task_id"]: rec["kept"] for rec in map(json.loads, f)}
    raw = {}
    for t in task_ids:
        items = test_assertions(kept_module(hidden[t]["module"], kept[t]), release[t]["entry_point"],
                                float(release[t].get("atol") or 0.0))
        raw[t] = [a for a in dict.fromkeys(items) if len(a) <= MAX_ASSERT_CHARS]
    todo = [t for t in task_ids if raw[t]]
    outs = sandbox.run_many([(tasks[t]["reference_program"], raw[t]) for t in todo])
    pools = {t: [] for t in task_ids}
    for t, out in zip(todo, outs):
        pools[t] = [a for a, o in zip(raw[t], out) if o == "PASS"]
    return pools


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("split", choices=["eval", "train"])
    ap.add_argument("--limit", type=int, default=0, help="only the split's first N pairs (0: all)")
    args = ap.parse_args()

    out_path = LABELS / f"fable_{args.split}.jsonl"
    done = {r["case_id"] for r in read_jsonl(out_path)} if out_path.exists() else set()
    tasks = load_tasks()
    cases = [c for c in load_pairs().values() if c.split == args.split]
    if args.limit:
        cases = cases[:args.limit]
    cases = [c for c in cases if c.case_id not in done]
    print(f"{len(cases)} pairs to label ({len(done)} labelled)")
    if not cases:
        return
    sandbox = Sandbox()
    task_ids = list(dict.fromkeys(c.task_id for c in cases))
    pools = checked_tests(task_ids, sandbox, tasks)
    jobs = list(dict.fromkeys((s.program, c.task_id) for c in cases for s in c.solutions))
    outs = dict(zip(jobs, sandbox.run_many([(p, pools[t]) for p, t in jobs])))

    requests, evidence = [], []
    for c in cases:
        pool = pools[c.task_id]
        oa, ob = (outs[(s.program, c.task_id)] for s in c.solutions)
        keep = [i for i in range(len(pool)) if oa[i] != ob[i]]
        evidence.append((len(pool), len(keep)))
        requests.append(JudgeRequest(c.task_id, c.description, tuple(pool[i] for i in keep),
                                     (tuple(oa[i] for i in keep), tuple(ob[i] for i in keep)), c.programs))
    judge = Judge(LABELLER, LABELS / f"cache_{args.split}", labeller=True)
    decisions = judge.decide_many(requests)

    written = collections.Counter()
    with out_path.open("a", encoding="utf-8", newline="\n") as f:
        for c, (n_tests, n_dist), d in zip(cases, evidence, decisions):
            if d.defaulted:
                written["no parsed vote"] += 1
                continue
            f.write(json.dumps({"case_id": c.case_id, "task_id": c.task_id,
                                "solution_ids": [s.solution_id for s in c.solutions],
                                "pass_frac": [s.pass_frac for s in c.solutions], "n_tests": n_tests,
                                "n_distinguishing": n_dist, "verdict": d.verdict, "votes": list(d.votes),
                                "n_unparsed": d.n_unparsed, "n_truncated": d.n_truncated, "texts": list(d.texts)}) + "\n")
            written[d.verdict] += 1
    print(f"wrote {sum(v for k, v in written.items() if k != 'no parsed vote')} labels to {out_path}: {dict(written)}")


if __name__ == "__main__":
    main()
