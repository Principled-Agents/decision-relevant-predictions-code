#!/usr/bin/env python
"""Training contexts for the distilled logits judge (scripts/train_judge.py,
scripts/train_judge_tinker.py): weighted test samples on pairs of the judge
draw, labelled by the reasoning judge.

    python scripts/judge_data.py --config configs/granite_3b.yaml \
        --set paths.run_name=judge_data_granite_3b --split all --limit 175 --parts 5

The config is the model's ordinary one, whose `judge` section describes the
distilled judge the games are judged by. The labelling judge is derived from
it (labelling_judge): the same model, backend, chat-template settings and
budgets, but reasoning (judge.mode cot), with `--votes` sampled verdicts per
context, half per A/B order, and on the base model (no adapter: a local judge
server serves the base model, scripts/serve_judge.sh without LORA).

The cases are the pairs (Dataset.cases_for) of the judge draw,
data/evalplus_he_judge.jsonl: a second draw of solutions by the same criteria
(scripts/select_evalplus.py), sharing no program with the solutions the agents
play on, so the judge is not distilled on the agents' training pairs. `--split
train` (the default) takes the pairs of the training tasks only, so the
held-out tasks the policy evals play stay out of the judge's data too;
`--split all` those of every task. The split is by task and depends only on
the task list and data.split_seed / data.eval_fraction, so both draws have the
same held-out tasks. For each pair, `--contexts-per-pair` assertion sets are
drawn from the task's kept tests by the weighted sampler
(test_sampler.CandidatePool; n uniform on 0..8; same-outcome tests 0.25,
only-A 0.125, only-B 0.125, any distinguishing 0.5) and run on both
solutions. The reasoning judge decides each context through the ordinary
judge cache (<run dir>/judge_cache.jsonl, so a rerun resumes); the
mapped-back votes of both orders give the *symmetrised* target distribution
over A / B / UNCERTAIN the distilled judge is trained towards.

The pairs are shuffled and the first `--limit` of them cut into `--parts`
parts, judged and written in order (<run dir>/contexts.jsonl, one record per
context with its `part`; parts.json lists the finished ones); the
distillation holds one part out for its evaluation. `--only-parts` labels
some of the parts, to split the work over machines.
"""

import argparse
import collections
import json
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.assertions import AssertionSet  # noqa: E402
from src.config import JudgeConfig, dump_config, load_config  # noqa: E402
from src.data import load_dataset  # noqa: E402
from src.judge import JudgeRequest  # noqa: E402
from src.prompts import PAIR_VERDICTS  # noqa: E402
from src.quality import ensure_quality  # noqa: E402
from src.sandbox import ExecSpec, Sandbox  # noqa: E402
from src.test_sampler import CandidatePool, weighted_draw  # noqa: E402
from src.utils import JsonlWriter, make_run_dir, setup_logging  # noqa: E402

JUDGE_DRAW = ["data/evalplus_he_judge.jsonl"]  # the solutions the contexts are drawn on (project-relative)
MAX_TESTS = 8  # a context holds n of the task's tests, n uniform on 0..this
SEED = 0  # of the pairs' shuffle and of each pair's draws


def labelling_judge(judge: JudgeConfig, votes: int) -> JudgeConfig:
    """The reasoning judge that labels the contexts for the distilled judge
    `judge` describes: the same model, backend, chat-template settings and
    budgets, sampling `votes` verdicts per decision after reasoning (half per
    order), from the base model (no adapter)."""
    return replace(judge, mode="cot", votes=votes, served_model="", tinker_path="")


def target_of(decision) -> dict:
    """The vote shares over the pair verdicts (a defaulted decision: one-hot on its verdict)."""
    if decision.votes:
        n = len(decision.votes)
        return {v: sum(x == v for x in decision.votes) / n for v in PAIR_VERDICTS}
    return {v: float(v == decision.verdict) for v in PAIR_VERDICTS}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], help="dot.path=value config override")
    ap.add_argument("--votes", type=int, default=20, help="the reasoning judge's sampled verdicts per context (half per order)")
    ap.add_argument("--contexts-per-pair", type=int, default=6)
    ap.add_argument("--parts", type=int, default=8)
    ap.add_argument("--only-parts", default="", help="label only these parts, e.g. 0-3 (splitting the work over machines)")
    ap.add_argument("--split", choices=("train", "all"), default="train",
                    help="the tasks whose pairs are labelled: 'train' keeps the held-out (eval) tasks out")
    ap.add_argument("--limit", type=int, default=0, help="pairs (after the shuffle); 0 = all")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    cfg.data.evalplus_files = list(JUDGE_DRAW)
    cfg.judge = labelling_judge(cfg.judge, args.votes)
    run_dir = make_run_dir(cfg, "judge_data")
    log = setup_logging(run_dir)
    dump_config(cfg, run_dir / "config.yaml")
    dataset = load_dataset(cfg.data)
    sandbox = Sandbox(cfg.sandbox)
    ensure_quality(cfg, dataset, sandbox)
    cases = dataset.cases_for(args.split, seed=cfg.data.split_seed, pairs_per_type=cfg.data.pairs_per_type)
    held_out = set(dataset.eval_task_ids)
    n_held = len({c.solutions[0].task_id for c in cases} & held_out)
    if args.split == "train" and n_held:
        raise RuntimeError(f"{n_held} held-out tasks in the training split's pairs")
    log.info("judge data from split %s: %d tasks, %d of them held out (the policy evals' tasks)", args.split,
             len({c.solutions[0].task_id for c in cases}), n_held)
    rng = random.Random(SEED)
    rng.shuffle(cases)
    if args.limit:
        cases = cases[: args.limit]
    parts = [cases[k * len(cases) // args.parts:(k + 1) * len(cases) // args.parts] for k in range(args.parts)]
    log.info("judge data: %d pairs (%s) in %d parts, %d contexts per pair -> %d contexts",
             len(cases), dict(collections.Counter(c.pair_type for c in cases)), args.parts, args.contexts_per_pair,
             len(cases) * args.contexts_per_pair)

    from src.judge import make_judge
    from src.policy import ChatTokenizer

    chat = None
    if cfg.judge.backend in ("openai", "tinker"):  # the judge renders its own prompts
        from transformers import AutoTokenizer

        chat = ChatTokenizer(AutoTokenizer.from_pretrained(cfg.judge.model), chat_template_kwargs=cfg.judge.chat_template_kwargs)
    if cfg.judge.backend == "tinker":  # the reasoning judge labels on Tinker (the key from tinker.api_key_file)
        from src.tinker_backend import load_api_key

        load_api_key(cfg.tinker)
    judge = make_judge(cfg.judge, run_dir / "judge_cache.jsonl", chat=chat, timeout_s=cfg.sandbox.timeout_s,
                       tinker_cfg=cfg.tinker)
    spec = ExecSpec(cfg.sandbox.timeout_s)
    pool = CandidatePool(sandbox, lambda task: spec, cfg.data.quality_max_tests,
                         min(cfg.data.test_pool_max_chars, cfg.sandbox.max_assert_chars), dataset=dataset)
    parts_file = run_dir / "parts.json"
    done = json.loads(parts_file.read_text()) if parts_file.exists() else []
    writer = JsonlWriter(run_dir / "contexts.jsonl")
    wanted = set(range(args.parts))
    if args.only_parts:
        wanted = set()
        for piece in args.only_parts.split(","):
            a, _, b = piece.partition("-")
            wanted.update(range(int(a), int(b or a) + 1))
    for k, part_cases in enumerate(parts):
        if k in done or k not in wanted:
            log.info("part %d/%d %s", k, args.parts, "already done" if k in done else "not this machine's")
            continue
        t0 = time.perf_counter()
        drawn_sets = []
        for case in part_cases:
            task = dataset.tasks[case.task_id]
            p = pool.pool(case, task)
            crng = random.Random(f"{SEED}:{case.case_id}")
            for j in range(args.contexts_per_pair):
                n = crng.randint(0, MAX_TESTS)
                drawn = weighted_draw(p.kinds, n, crng)
                idx = sorted(drawn)
                drawn_sets.append((case, task, j, n, drawn, [p.kinds[i] for i in idx], AssertionSet(tuple(p.items[i] for i in idx))))
        # the drawn sets' outcomes on both solutions, one sandbox batch for the part
        all_outcomes = pool.outcomes_many([(case, task, assertions) for case, task, j, n, drawn, kinds, assertions in drawn_sets])
        contexts = []
        for (case, task, j, n, drawn, kinds, assertions), outcomes in zip(drawn_sets, all_outcomes):
            req = JudgeRequest(task.task_id, task.description, assertions, outcomes,
                               tuple(sol.program for sol in case.solutions), timeout_s=spec.timeout_s)
            contexts.append((case, task, j, n, drawn, kinds, assertions, outcomes, req))
            pool.forget(case.case_id)
        decisions = judge.decide_many([c[-1] for c in contexts])
        stats = collections.Counter()
        for (case, task, j, n, drawn, kinds, assertions, outcomes, req), d in zip(contexts, decisions):
            target = target_of(d)
            stats["contexts"] += 1
            stats["defaulted"] += int(d.defaulted)
            stats[f"verdict_{d.verdict}"] += 1
            writer.write({
                "part": k, "case_id": case.case_id, "task_id": task.task_id, "pair_type": case.pair_type,
                "solution_ids": [s.solution_id for s in case.solutions], "better_index": dataset.better_index(case),
                "context": j, "n": n, "drawn": list(drawn), "kinds": kinds, "assertions": list(assertions.items),
                "outcomes": [[o.label() for o in outs] for outs in outcomes],
                "decision": d.to_record(), "target": target,
            })
        done.append(k)
        parts_file.write_text(json.dumps(done))
        log.info("part %d/%d: %d pairs, %s in %.0fs; judge %s", k, args.parts, len(part_cases), dict(stats),
                 time.perf_counter() - t0, dict(judge.stats))
    writer.close()
    log.info("judge data done: %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
