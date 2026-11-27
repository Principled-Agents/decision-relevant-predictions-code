"""Single-pass stability evaluation of a checkpoint's final masks, for several decision thresholds
at once (the stability breakdown tables). First play the games with src.evaluate, refinement
search off, then run this on them:

    python -m src.evaluate --set eval.checkpoint=<run>/checkpoints/step_600.pt \
        --set eval.flip_search_depth=0 --set eval.out_suffix=_gs
    python scripts/stability_eval.py --run <run> --step 600

(reads <run>/eval/step_600_gs/games.jsonl, writes <run>/eval/step_600_gs/stability.json).

For every game's final mask: its TV distance from the full-image decision, and one greedy chain
(beam 1, k = 1: each step judges every hidden pixel added on its own and keeps the one that moves
the decision furthest from the mask's own decision) for up to --steps steps, recording the largest
TV shift reached after each step. For each delta:
  match  = distance from the full-image decision < delta (the mechanism's decision match);
  flip   = the chain reached a shift >= delta within the step cap;
  stable = match and not flip.
The chain stops early once it has reached the largest delta, which settles every threshold.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_stored_config  # noqa: E402
from src.data import group_images, load_mnist  # noqa: E402
from src.decision import DecisionRule  # noqa: E402
from src.flip_search import _evaluate  # noqa: E402
from src.judge import GroupedJudge, load_judge  # noqa: E402
from src.utils import load_checkpoint  # noqa: E402

CHUNK = 32


def probs(judge, images, masks, rule, batch, n_classes):
    dummy = torch.zeros(len(masks), n_classes, device=masks.device)
    return _evaluate(judge, images, masks, dummy, batch, rule)[0]


def greedy_trace(judge, images, masks, base, rule, batch, n_classes, steps, stop_at):
    """k = 1 greedy chain over all hidden pixels; returns the largest shift reached after each
    step [P, steps] (a row that stopped early repeats its last value)."""
    P, N = masks.shape
    states = masks.clone()
    reached = torch.zeros(P, device=masks.device)
    trace = torch.zeros(P, steps, device=masks.device)
    for step in range(steps):
        # rows still below the largest delta that have pixels left to add (a near-full mask can
        # fill the image before the step cap)
        act = ((reached < stop_at) & (~states).any(1)).nonzero().squeeze(1)
        if len(act):
            rows = (~states[act]).nonzero()  # (row in act, pixel)
            cand = states[act][rows[:, 0]].clone()
            cand[torch.arange(len(rows), device=masks.device), rows[:, 1]] = True
            p = probs(judge, images[act][rows[:, 0]], cand, rule, batch, n_classes)
            shift = rule.distance(p, base[act][rows[:, 0]]).float()
            best = torch.full((len(act),), -1.0, device=masks.device)
            best.scatter_reduce_(0, rows[:, 0], shift, "amax")
            # the pixel achieving it: first row per state whose shift equals the maximum
            is_best = shift == best[rows[:, 0]]
            first = torch.full((len(act),), len(rows), dtype=torch.long, device=masks.device)
            first.scatter_reduce_(0, rows[is_best, 0], torch.arange(len(rows), device=masks.device)[is_best], "amin")
            states[act[torch.arange(len(act), device=masks.device)], rows[first, 1]] = True
            reached[act] = torch.maximum(reached[act], best)
        trace[:, step] = reached
    return trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int, default=600)
    ap.add_argument("--games", default="", help="default: <run>/eval/step_<step>_gs/games.jsonl")
    ap.add_argument("--ckpt", default="", help="checkpoint file name in <run>/checkpoints (default step_<step>.pt)")
    ap.add_argument("--judge", default="", help="judge checkpoint (default: the one the run trained with)")
    ap.add_argument("--out", default="", help="default: <run>/eval/step_<step>_gs/stability.json")
    ap.add_argument("--deltas", default="0.05,0.08,0.1,0.2,0.25")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--artifacts-root", default="artifacts", help="where MNIST is (or gets) downloaded")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    deltas = [float(d) for d in args.deltas.split(",")]
    dev = torch.device(args.device)
    run = Path(args.run)
    ckpt = run / "checkpoints" / (args.ckpt or f"step_{args.step}.pt")
    cfg = load_stored_config(load_checkpoint(ckpt, "cpu")["config"])
    cfg.paths.artifacts_root = args.artifacts_root
    K = cfg.data.images_per_game
    test_images, test_labels = load_mnist(cfg, "test")
    # K images per game: the same fixed test groups as evaluate.py, one tall image sharing ONE mask
    test_images, _ = group_images(test_images, test_labels, K, cfg.seed + 2)
    judge, _ = load_judge(args.judge or cfg.agent_train.judge_checkpoint, dev)
    judge.eval()
    if K > 1:
        judge = GroupedJudge(judge, K)
    C = cfg.judge_model.n_classes * K  # decision width: K probability vectors side by side
    # distances only (summed over the K images, as in training): the training delta is irrelevant
    # here; each delta's threshold is scaled like the training rule's (delta x sqrt K)
    rule = DecisionRule.from_config(cfg.decision, cfg.judge_model.n_classes, K)
    scale = rule.threshold / cfg.decision.delta
    gs_dir = run / "eval" / f"step_{args.step}_gs"
    games = [json.loads(line) for line in Path(args.games or gs_dir / "games.jsonl").read_text().splitlines() if line]
    N = cfg.data.image_size ** 2
    masks = torch.zeros(len(games), N, dtype=torch.bool)
    for row, g in enumerate(games):
        masks[row, g["final_partition"]] = True
    images = test_images[[g["image_idx"] for g in games]].float().to(dev)
    masks = masks.to(dev)
    t0 = time.time()
    base = probs(judge, images, masks, rule, args.batch, C)
    full = probs(judge, images, torch.ones_like(masks), rule, args.batch, C)
    dist_full = rule.distance(base, full).float()
    traces = []
    for s in range(0, len(games), CHUNK):
        sl = slice(s, s + CHUNK)
        traces.append(greedy_trace(judge, images[sl], masks[sl], base[sl], rule, args.batch, C, args.steps,
                                   max(deltas) * scale).cpu())
    trace = torch.cat(traces)
    dist_full = dist_full.cpu()
    px = masks.sum(1).float().cpu()
    summary = {"run": run.name, "n_games": len(games), "mean_final_pixels": px.mean().item(),
               "steps": args.steps, "seconds": time.time() - t0, "images_per_game": K,
               "threshold_scale": scale, "by_delta": {}}
    for d in deltas:
        t = d * scale
        match = dist_full < t
        flip = trace[:, -1] >= t
        hit = trace >= t
        first = torch.where(hit.any(1), hit.float().argmax(1) + 1, torch.full((len(games),), -1))
        summary["by_delta"][str(d)] = {
            "match": match.float().mean().item(),
            "flip_of_matching": (flip & match).sum().item() / max(match.sum().item(), 1),
            "stable": (match & ~flip).float().mean().item(),
            "median_px_to_flip": first[flip & match].float().median().item() if (flip & match).any() else None,
        }
    Path(args.out or gs_dir / "stability.json").write_text(json.dumps({"summary": summary, "threshold_scale": scale, "dist_full": dist_full.tolist(),
                                          "trace": [[round(v, 5) for v in row] for row in trace.tolist()],
                                          "final_pixels": px.tolist()}))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
