"""Play full games with a trained adapter (or the base model) and measure
the outputs against the ground truth the training loop never uses.

    python -m src.evaluate --config configs/granite_3b.yaml \
        --set eval.adapter=<run>/checkpoints/checkpoint-120

Every pair listed in eval.case_file is played once: the game starts at a Π_0
drawn from eval.seed and runs until the termination rule fires or
eval.max_turns is hit, one sampled report per turn. No rewards are computed
(that would need continuation samples); eval/games.jsonl holds every prompt,
every raw completion, every judge output, and the ground truth, so anything
can be scored offline.

The summary (play.summarize_games) reads the judge's decisions as margins
(src/decision_stats.py): the margins in favor of A and in favor of the ground
truth (the better solution by hidden-test pass rate). Every game's final
report also gets the R^S_δ check (src/rs_delta.py): refined with the task's
hidden tests supporting each side and judged again; a refinement that changes
the decision rules the report out of the mechanism's target set (`rs_delta`
per game and in the summary).
"""

import json
from pathlib import Path

from .config import Config, parse_args, resolve_path
from .data import load_dataset
from .play import GamePlayer, build_starts, read_case_ids, summarize_games
from .policy import ChatTokenizer, VLLMPolicy
from .quality import ensure_quality
from .rollout import TurnEngine
from .rs_delta import RSDeltaChecker, describe as describe_rs_delta
from .sandbox import Sandbox
from .simplicity import Simplicity
from .train import make_judge_for
from .utils import JsonlWriter, make_run_dir, set_seed, setup_logging


def make_policy(cfg: Config, chat, run_dir: Path = None):
    e = cfg.eval
    if e.backend == "vllm":
        return VLLMPolicy(cfg.train.model, chat, cfg.agent, e.adapter, e.gpu_memory_utilization, e.max_model_len, e.seed,
                          max_num_seqs=e.max_num_seqs)
    if e.backend == "tinker":  # eval.adapter: the sampler weights' tinker:// path ("" = the base model)
        from .tinker_backend import tinker_policy_for

        return tinker_policy_for(cfg, chat, e.adapter)
    if e.backend == "shared":  # the policy on the judge's vLLM server: one copy of the base model serves both
        import os

        from .policy import SharedServerPolicy

        if cfg.judge.backend != "openai" or not cfg.judge.base_url:
            raise ValueError("eval.backend 'shared' samples the policy from the judge's vLLM server "
                             "(judge.backend openai, judge.base_url; scripts/serve_judge.sh with POLICY_LORA=1)")
        if cfg.judge.model != cfg.train.model:
            raise ValueError(f"eval.backend 'shared' needs the judge and the policy on one base model, got judge.model "
                             f"{cfg.judge.model!r} and train.model {cfg.train.model!r}")
        policy = SharedServerPolicy(cfg.judge.base_url, chat, cfg.agent, (run_dir or Path(".")) / "policy_adapter",
                                    api_key=os.environ.get(cfg.judge.api_key_env, "EMPTY"))
        policy.serve(e.adapter or None, base_model=cfg.judge.model)
        return policy
    raise ValueError(f"unknown eval backend {e.backend!r}")


def main(cfg: Config = None):
    cfg = cfg or parse_args("Evaluate a DRP coding agent")
    set_seed(cfg.eval.seed)
    if "tinker" in (cfg.eval.backend, cfg.judge.backend):
        from .tinker_backend import load_api_key

        load_api_key(cfg.tinker)
    run_dir = make_run_dir(cfg, "eval_pair")
    log = setup_logging(run_dir)
    dataset = load_dataset(cfg.data)
    sandbox = Sandbox(cfg.sandbox)
    ensure_quality(cfg, dataset, sandbox)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.train.model)
    chat = ChatTokenizer(tokenizer, chat_template_kwargs=cfg.agent.chat_template_kwargs)
    policy = make_policy(cfg, chat, run_dir)
    judge = make_judge_for(cfg, run_dir)
    engine = TurnEngine(cfg, dataset, chat, sandbox, judge, Simplicity(cfg.sandbox.max_asserts), policy)
    case_ids = read_case_ids(resolve_path(cfg.eval.case_file))
    starts = build_starts(dataset, cfg, cfg.eval.seed, engine.candidate_pool, case_ids)
    log.info("playing %d games (%d listed pairs from %s) with backend %s adapter=%r",
             len(starts), len(case_ids), cfg.eval.case_file, cfg.eval.backend, cfg.eval.adapter)
    records = JsonlWriter(run_dir / "eval" / "games.jsonl")
    checker = RSDeltaChecker(cfg, engine, seed=cfg.eval.seed)  # the R^S_δ check of every game's final report
    player = GamePlayer(cfg, engine, records, checker)
    games = player.play(starts)
    summary = summarize_games(games)
    summary["judge_stats"] = judge.snapshot()
    with open(run_dir / "eval" / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    log.info("summary: %s", json.dumps(summary, indent=2))
    if "rs_delta" in summary:
        log.info("R^S_δ: %s", describe_rs_delta(summary["rs_delta"]))
    return run_dir


if __name__ == "__main__":
    main()
