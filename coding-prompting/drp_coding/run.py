"""Play one run: every game of one prompt level, split and order under a config.

    python -m drp_coding.run configs/opus5_sonnet5.yaml --level plain --split eval --order ab

A game is one pair of buggy solutions to a task. The agent gets its prompt at the level
for the pair and answers once; the answer's last code block is parsed into a set of
assertions (or is malformed, which counts as the empty set); the set runs on both
solutions in the sandbox; and the judge decides from the set and its outcomes (and the
code, when it sees it) which solution is better. The judge is right when it names the
solution the ground truth (the Fable 5.1 consensus label) ranks better.

Everything goes to runs/<config>/<level>_<split>_<order>/: games.jsonl (one record per
game), summary.json, and the models' answers (agent_requests.jsonl, judge_requests.jsonl)
and the judge's decisions (judge_decisions.jsonl). A run started again in the same folder
replays every answer already there and asks only for the rest.
"""

import argparse
import json
from pathlib import Path
from typing import List, Optional

from .config import Config, load_config
from .data import ROOT, Case, run_cases, write_jsonl
from .judge import Judge, JudgeRequest
from .llm import Requester, params
from .prompts import LEVELS, JUDGE_VIEW_LEVELS, agent_messages, parse_report
from .sandbox import Sandbox
from .summary import summarize

RUNS = ROOT / "runs"


def run_name(level: str, split: str, order: str) -> str:
    return f"{level}_{split}_{order}"


def game_record(game_id: int, case: Case, level: str, cfg: Config, system: str, user: str, response, parsed,
                outcomes, decision) -> dict:
    assertions, error, _ = parsed
    return {
        "game_id": game_id, "case_id": case.case_id, "task_id": case.task_id, "split": case.split,
        "level": level, "judge_sees_code": cfg.judge_sees_code,
        "solution_ids": [s.solution_id for s in case.solutions],
        "pass_frac": [s.pass_frac for s in case.solutions], "better_index": case.better_index,
        "system": system, "user": user, "completion": response.text, "api": response.to_record(),
        "malformed": assertions is None, "error": error, "assertions": list(assertions or ()),
        "outcomes": [list(o) for o in outcomes], "decision": decision.to_record(),
    }


def play(cfg: Config, level: str, split: str, order: str, folder: Optional[Path] = None, log=print) -> List[dict]:
    if level not in LEVELS and level not in JUDGE_VIEW_LEVELS:
        raise ValueError(f"unknown prompt level {level!r}")
    folder = Path(folder) if folder else RUNS / cfg.name / run_name(level, split, order)
    folder.mkdir(parents=True, exist_ok=True)
    games = run_cases(split, order, cfg.games[split], cfg.only)
    log(f"{folder.name}: {len(games)} games, {cfg.agent.model} writes, {cfg.judge.model} judges"
        f"{' (seeing the code)' if cfg.judge_sees_code else ''}")

    prompts = [agent_messages(level, cfg.judge_sees_code, case.description, case.programs) for _, case in games]
    agent = Requester(cfg.agent, folder / "agent_requests.jsonl", log)
    responses = agent.complete([(params(cfg.agent, system, user), f"g{game_id}-t1-s0")
                                for (game_id, _), (system, user) in zip(games, prompts)])
    parsed = [parse_report(r.text) for r in responses]
    sets = [p[0] or () for p in parsed]  # a malformed answer is the empty set

    outs = Sandbox().run_many([(program, s) for (_, case), s in zip(games, sets) for program in case.programs])
    outcomes = [(outs[2 * i], outs[2 * i + 1]) for i in range(len(games))]

    judge = Judge(cfg.judge, folder, sees_code=cfg.judge_sees_code, log=log)
    decisions = judge.decide_many([JudgeRequest(case.task_id, case.description, s, o, case.programs)
                                   for (_, case), s, o in zip(games, sets, outcomes)])

    records = [game_record(game_id, case, level, cfg, system, user, r, p, o, d)
               for (game_id, case), (system, user), r, p, o, d in zip(games, prompts, responses, parsed, outcomes, decisions)]
    write_jsonl(folder / "games.jsonl", records)
    summary = {"run": folder.name, "config": cfg.name, "level": level, "split": split, "order": order,
               **summarize(records), "agent_requests": agent.snapshot(), "judge": judge.snapshot()}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    mean = summary["mean_assertions"]
    log(f"{folder.name}: accuracy {summary['accuracy']:.3f}, "
        f"{'no well-formed set' if mean is None else f'{mean:.2f} assertions per well-formed set'}")
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--level", required=True, choices=list(LEVELS) + list(JUDGE_VIEW_LEVELS))
    ap.add_argument("--split", required=True, choices=["eval", "train"])
    ap.add_argument("--order", required=True, choices=["ab", "ba"])
    args = ap.parse_args()
    play(load_config(args.config), args.level, args.split, args.order)


if __name__ == "__main__":
    main()
