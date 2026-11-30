"""Judge a run's assertion sets again with another config's judge (Figure 5).

    python scripts/rejudge.py runs/glm53_glm53flash/plain_eval_ab configs/opus5_sonnet5.yaml
    python scripts/rejudge.py --all runs/glm53_glm53flash configs/opus5_sonnet5.yaml

The sets and their outcomes on both solutions are in the run's games.jsonl, so only the
judge is asked: no agent, no sandbox. The new decisions go to
<run>/rejudge/<config name>/games.jsonl (the records with the new `decision`, the run's
own kept as `decision_before`) with a summary.json, and the judge's caches next to them,
so a rerun replays. --all rejudges every run under a config's runs folder.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drp_coding.config import load_config  # noqa: E402
from drp_coding.data import load_pairs, read_jsonl, swapped_case_id, write_jsonl  # noqa: E402
from drp_coding.judge import Judge, JudgeRequest  # noqa: E402
from drp_coding.summary import summarize  # noqa: E402


def rejudge(run: Path, config: Path) -> dict:
    cfg = load_config(config)
    games = read_jsonl(run / "games.jsonl")
    pairs = load_pairs()
    out = run / "rejudge" / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    requests = []
    for g in games:
        case = pairs.get(g["case_id"]) or pairs[swapped_case_id(g["case_id"])].swapped()
        requests.append(JudgeRequest(g["task_id"], case.description, tuple(g["assertions"]),
                                     tuple(tuple(o) for o in g["outcomes"]), case.programs))
    judge = Judge(cfg.judge, out, sees_code=cfg.judge_sees_code)
    for g, d in zip(games, judge.decide_many(requests)):
        g["decision_before"], g["decision"] = g["decision"], d.to_record()
    write_jsonl(out / "games.jsonl", games)
    summary = {"run": run.name, "judge_config": cfg.name, **summarize(games), "judge": judge.snapshot()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{run.name}: rejudged {len(games)} sets with {cfg.judge.model}; accuracy {summary['accuracy']:.3f}")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="a run folder (or, with --all, a folder of runs)")
    ap.add_argument("config", type=Path, help="the config whose judge decides")
    ap.add_argument("--all", action="store_true", help="every run in the folder")
    args = ap.parse_args()
    runs = sorted(p.parent for p in args.run.glob("*/games.jsonl")) if args.all else [args.run]
    for run in runs:
        rejudge(run, args.config)


if __name__ == "__main__":
    main()
