"""Train the agent policy with Dr. GRPO under the memoryless second-opinion mechanism.

Usage:
    python -m src.train_agent --config configs/agent_28.yaml \
        --set agent_train.judge_checkpoint=<judge run>/checkpoints/judge_final.pt

One policy plays every turn of every game (game.py); each training step collects
agent_train.games_per_step games on random training images and applies one Dr. GRPO update
(grpo.py). Checkpoints go to <run>/checkpoints/step_<N>.pt, metrics to <run>/metrics/metrics.jsonl.
"""

import random

import torch

from .agent import UNetPolicy
from .config import config_to_dict, load_config, load_stored_config, standard_parser
from .data import group_images, load_mnist
from .decision import DecisionRule
from .flip_search import find_decision_flips
from .game import Collector
from .grpo import drgrpo_update
from .judge import DecisionOracle, GroupedJudge, load_judge
from .simplicity import make_simplicity_fn, make_tensor_simplicity_fn
from .utils import (
    MetricsLogger, Timer, count_params, format_metrics, load_checkpoint, new_run_dir,
    resolve_device, save_checkpoint, set_seed, setup_logging,
)

# games per find_decision_flips call in the in-training eval (memory bound only)
FLIP_SEARCH_CHUNK = 4

# Config sections that define the training environment: a resumed run must keep them identical
# to the checkpoint's, or the restored weights and the rewards would disagree with each other.
RESUME_MUST_MATCH = ("data", "simplicity", "agent_model", "mechanism", "decision")


def save_agent_checkpoint(path, model, optimizer, step, cfg):
    save_checkpoint(path, {
        "step": step,
        "config": config_to_dict(cfg),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "rng_states": {
            "python": random.getstate(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
        },
    })


def check_resume_compatible(cfg, stored_config_dict):
    stored = config_to_dict(load_stored_config(stored_config_dict))
    current = config_to_dict(cfg)
    mismatched = [s for s in RESUME_MUST_MATCH if stored[s] != current[s]]
    if current["agent_train"]["judge_checkpoint"] != stored["agent_train"]["judge_checkpoint"]:
        mismatched.append("agent_train.judge_checkpoint")
    if mismatched:
        raise SystemExit(
            f"cannot resume: config sections differ from the checkpoint's: {mismatched}. Either "
            "drop --config (the checkpoint's config is then adopted) or make them match."
        )


def restore_training_state(model, optimizer, payload, logger):
    """Load model/optimizer/RNG state from a train_agent checkpoint; returns its step."""
    model.load_state_dict(payload["model_state"])
    optimizer.load_state_dict(payload["optimizer_state"])
    rng = payload.get("rng_states")
    if rng is not None:
        try:
            random.setstate(rng["python"])
            torch.set_rng_state(rng["torch_cpu"])
            if rng["torch_cuda"] is not None and torch.cuda.is_initialized():
                torch.cuda.set_rng_state_all(rng["torch_cuda"])
        except Exception as error:  # e.g. cpu <-> gpu moves; not fatal
            logger.warning("could not restore RNG states: %s", error)
    return int(payload["step"])


def eval_due(step: int, every: int) -> bool:
    """Whether an in-training eval falls on `step`: every step through 20, every 5th through 60,
    then every `every` (dense early, where the compression transition can happen)."""
    if step <= 20:
        return True
    if step <= 60:
        return step % 5 == 0
    return step % every == 0


def main():
    args = standard_parser("Train the agent with Dr. GRPO").parse_args()
    cfg = load_config(args.config, args.overrides)

    resume_payload = None
    if cfg.agent_train.resume_checkpoint:
        resume_payload = load_checkpoint(cfg.agent_train.resume_checkpoint, "cpu")
        if args.config is None:
            # adopt the checkpoint's config wholesale, CLI overrides on top
            cfg = load_stored_config(resume_payload["config"], args.overrides)
        else:
            check_resume_compatible(cfg, resume_payload["config"])
    if not cfg.agent_train.judge_checkpoint:
        raise SystemExit("agent_train.judge_checkpoint is required")

    device = resolve_device(cfg.device)
    set_seed(cfg.seed)
    run_dir = new_run_dir(cfg, "agent")
    logger = setup_logging(run_dir)
    metrics = MetricsLogger(run_dir, cfg=cfg)
    logger.info("run dir: %s | device: %s", run_dir, device)

    train_images, train_labels = load_mnist(cfg, "train")
    test_images, test_labels = load_mnist(cfg, "test")
    # K images per game: fixed random groups, each stored as one tall image (data.group_images);
    # from here on a "game image" is a group
    k_images = cfg.data.images_per_game
    train_images, train_labels = group_images(train_images, train_labels, k_images, cfg.seed + 1)
    test_images, test_labels = group_images(test_images, test_labels, k_images, cfg.seed + 2)
    n_pixels = cfg.data.image_size ** 2  # ONE mask per game, whatever K is

    judge, judge_meta = load_judge(cfg.agent_train.judge_checkpoint, device)
    if judge_meta["image_size"] != cfg.data.image_size:
        raise SystemExit(
            f"judge was trained at image_size={judge_meta['image_size']}, "
            f"config says {cfg.data.image_size}"
        )
    if k_images > 1:
        judge = GroupedJudge(judge, k_images)  # still reads one image at a time
        logger.info("%d images per game, one mask for all of them: %d train groups, %d test groups",
                    k_images, len(train_images), len(test_images))
    rule = DecisionRule.from_config(cfg.decision, cfg.judge_model.n_classes, k_images)
    logger.info("decision rule: %s", rule.describe())
    oracle = DecisionOracle(judge, train_images, device, rule, n_pixels=n_pixels)
    eval_oracle = DecisionOracle(judge, test_images, device, rule, n_pixels=n_pixels)
    s_fn = make_simplicity_fn(cfg.simplicity)
    s_t_fn = make_tensor_simplicity_fn(cfg.simplicity)

    at = cfg.agent_train
    policy = UNetPolicy(cfg.data.image_size, cfg.agent_model, k_images).to(device)
    logger.info("policy parameters: %d", count_params(policy))
    optimizer = torch.optim.AdamW(policy.parameters(), lr=at.lr, weight_decay=at.weight_decay)

    image_size = cfg.data.image_size
    collector = Collector(policy, image_size, oracle, s_fn, s_t_fn, cfg.mechanism.max_turns, at,
                          device, labels=train_labels, images_per_game=k_images)
    eval_collector = Collector(policy, image_size, eval_oracle, s_fn, s_t_fn,
                               cfg.mechanism.max_turns, at, device, labels=test_labels,
                               images_per_game=k_images)

    start_step = 0
    if resume_payload is not None:
        start_step = restore_training_state(policy, optimizer, resume_payload, logger)
        logger.info("resumed from %s at step %d (training to step %d)",
                    at.resume_checkpoint, start_step, at.steps)

    # One eval set, drawn once and reused at every eval, from its own RNG so the eval schedule
    # does not shift the training trajectory.
    eval_idxs = random.Random(cfg.seed + 10_000).sample(
        range(len(test_images)), min(at.eval_games, len(test_images))
    )

    def digits(value):  # a record's decision: one digit, or one per image
        return list(value) if isinstance(value, (list, tuple)) else [value]

    def run_eval(step):
        """One in-training eval at `step`: sampled games, their metrics, and the R^S_δ search on
        the finals that match the full-image decision."""
        eimgs = [test_images[i].reshape(-1) for i in eval_idxs]
        records = eval_collector.play(eval_idxs, eimgs)
        n = len(records)
        ev = {
            "eval/match": sum(r["match"] for r in records) / n,
            "eval/final_pixels": sum(r["final_pixels"] for r in records) / n,
            "eval/final_S": sum(r["final_S"] for r in records) / n,
            "eval/n_turns": sum(r["n_turns"] for r in records) / n,
            "eval/frac_force_stopped": sum(not r["terminated_naturally"] for r in records) / n,
            "eval/top_digit_match": sum(r["final_decision"] == r["full_decision"] for r in records) / n,
        }
        # against the truth rather than the judge: the gap between the two says whether a wrong
        # report lost information or inherited a wrong judgement
        truths = [[int(t) for t in test_labels[r["image_idx"]].reshape(-1)] for r in records]
        final_ok = [[d == t for d, t in zip(digits(r["final_decision"]), truth)]
                    for r, truth in zip(records, truths)]
        full_ok = [[d == t for d, t in zip(digits(r["full_decision"]), truth)]
                   for r, truth in zip(records, truths)]
        n_eval_images = sum(len(ok) for ok in final_ok)
        ev["eval/top_digit_correct"] = sum(map(sum, final_ok)) / n_eval_images
        ev["eval/full_image_correct"] = sum(map(sum, full_ok)) / n_eval_images
        if k_images > 1:
            ev["eval/group_all_correct"] = sum(map(all, final_ok)) / n
            ev["eval/full_image_group_all_correct"] = sum(map(all, full_ok)) / n
            ev["eval/top_digit_match_per_image"] = sum(
                a == b for r in records
                for a, b in zip(digits(r["final_decision"]), digits(r["full_decision"]))
            ) / n_eval_images
        # R^S_δ: a game counts if its final decision matches the full image's AND the beam search
        # finds no decision-changing refinement (see evaluate.py)
        checked = [(i, r) for i, r in zip(eval_idxs, records) if r["match"]]
        robust_sizes = []
        if checked:
            parts = torch.zeros(len(checked), n_pixels, dtype=torch.bool)
            for row, (_, record) in enumerate(checked):
                parts[row, record["final_partition"]] = True
            base = rule.stack([r["final_decision_probs"] for _, r in checked])
            image_rows = [i for i, _ in checked]
            flipped_rows = []
            for start in range(0, len(checked), FLIP_SEARCH_CHUNK):
                rows = slice(start, start + FLIP_SEARCH_CHUNK)
                found, _, _, _ = find_decision_flips(
                    judge, test_images[image_rows[rows]], parts[rows], base[rows],
                    cfg.eval, device, rule, shrink=False,
                )
                flipped_rows.extend(found.tolist())
            if device.type == "cuda":
                torch.cuda.empty_cache()  # the search's varied shapes bloat the allocator cache
            robust_sizes = [r["final_pixels"] for (_, r), f in zip(checked, flipped_rows) if not f]
        ev["eval/robust_match"] = len(robust_sizes) / n
        if robust_sizes:
            ev["eval/robust_final_pixels"] = sum(robust_sizes) / len(robust_sizes)
        metrics.log(step, ev)
        logger.info("eval step %d %s", step, format_metrics(ev))

    n_train = len(train_images)
    # the untrained policy's baseline (a resumed run already has one)
    if at.eval_games > 0 and start_step == 0:
        run_eval(0)
    timer = Timer()
    for step in range(start_step + 1, at.steps + 1):
        idxs = [random.randrange(n_train) for _ in range(at.games_per_step)]
        imgs_flat = [train_images[i].reshape(-1) for i in idxs]
        atoms, collect_stats = collector.collect(idxs, imgs_flat)
        update_stats = drgrpo_update(policy, optimizer, atoms, at, device)

        if step % at.log_every_steps == 0:
            m = dict(collect_stats)
            m.update({f"policy/{k}": v for k, v in update_stats.items()})
            m.update(oracle.cache_stats())
            m["sec_per_step"] = timer.lap() / at.log_every_steps
            metrics.log(step, m)
            logger.info(
                "step %d reward=%.3f final_px=%.1f match=%.2f %s", step,
                collect_stats.get("all_turns/reward", float("nan")),
                collect_stats.get("game/final_pixels", float("nan")),
                collect_stats.get("game/final_matches_full", float("nan")),
                format_metrics(update_stats, max_items=6),
            )

        if at.eval_games > 0 and eval_due(step, at.eval_every_steps):
            run_eval(step)

        if step % at.checkpoint_every_steps == 0 or step == at.steps:
            save_agent_checkpoint(
                run_dir / "checkpoints" / f"step_{step}.pt", policy, optimizer, step, cfg
            )
            logger.info("checkpoint saved at step %d", step)

    logger.info("done: %d steps", at.steps)
    metrics.close()


if __name__ == "__main__":
    main()
