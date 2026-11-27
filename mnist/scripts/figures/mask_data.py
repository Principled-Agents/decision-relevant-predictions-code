"""Data for the mask panels of the paper figure: play each trained 2-digit policy on the same 2000
random (6, 7) test pairs, map how often each pixel position is in the final (shared) mask, average
the maps over the policies, and pick one typical game of the first policy.

Each pair holds one 6 and one 7 in random order, drawn with replacement from the test-set 6s and 7s.
Games are played as in evaluation (random start mask, the run's turn cap). The
typical game is one where the judge reads both digits correctly through the mask, the decision stays
within the threshold, and the mask size equals the median over the first policy's games.

Usage:
    python scripts/figures/mask_data.py --runs artifacts/runs/k2_seed0 ... artifacts/runs/k2_seed3 \
        --judge artifacts/runs/judge_28/checkpoints/judge_final.pt [--checkpoint step_800.pt] \
        [--pairs 2000] [--pick 0] [--out figures/mask_data.npz]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.agent import UNetPolicy  # noqa: E402
from src.config import load_stored_config  # noqa: E402
from src.data import load_mnist  # noqa: E402
from src.decision import DecisionRule  # noqa: E402
from src.game import Collector  # noqa: E402
from src.judge import DecisionOracle, GroupedJudge, load_judge  # noqa: E402
from src.simplicity import make_simplicity_fn, make_tensor_simplicity_fn  # noqa: E402
from src.utils import load_checkpoint, set_seed  # noqa: E402

SEED = 2024


def play(run_dir: Path, checkpoint: str, judge_path: str, n_pairs: int, device, artifacts_root: str):
    payload = load_checkpoint(run_dir / "checkpoints" / checkpoint, device)
    cfg = load_stored_config(payload["config"])
    cfg.paths.artifacts_root = artifacts_root
    assert cfg.data.images_per_game == 2, f"{run_dir} is not a 2-digit run"
    size = cfg.data.image_size
    images, labels = load_mnist(cfg, "test")
    sixes = (labels == 6).nonzero(as_tuple=True)[0]
    sevens = (labels == 7).nonzero(as_tuple=True)[0]
    g = torch.Generator().manual_seed(SEED)  # the same pairs for every run
    six_pick = sixes[torch.randint(len(sixes), (n_pairs,), generator=g)]
    seven_pick = sevens[torch.randint(len(sevens), (n_pairs,), generator=g)]
    six_first = torch.rand(n_pairs, generator=g) < 0.5
    first = torch.where(six_first, six_pick, seven_pick)
    second = torch.where(six_first, seven_pick, six_pick)
    pair_images = torch.cat([images[first], images[second]], dim=1)  # [n, 2*size, size]
    pair_labels = torch.stack([labels[first], labels[second]], dim=1)

    judge, _ = load_judge(judge_path, device)
    rule = DecisionRule.from_config(cfg.decision, cfg.judge_model.n_classes, 2)
    oracle = DecisionOracle(GroupedJudge(judge, 2), pair_images, device, rule, n_pixels=size * size)
    policy = UNetPolicy(size, cfg.agent_model, 2).to(device)
    policy.load_state_dict(payload["model_state"])
    policy.eval()
    collector = Collector(policy, size, oracle, make_simplicity_fn(cfg.simplicity),
                          make_tensor_simplicity_fn(cfg.simplicity), cfg.mechanism.max_turns,
                          cfg.agent_train, device, labels=pair_labels, images_per_game=2)
    set_seed(SEED)
    records = []
    for start in range(0, n_pairs, 250):  # chunks only bound memory
        idx = list(range(start, min(start + 250, n_pairs)))
        records += collector.play(idx, [pair_images[i].reshape(-1) for i in idx])
    counts = np.zeros(size * size)
    for rec in records:
        counts[rec["final_partition"]] += 1
    freq = (counts / n_pairs).reshape(size, size)  # share of games with each pixel in the final mask
    return dict(size=size, freq=freq, records=records, pair_images=pair_images,
                pair_labels=pair_labels, six_first=six_first, step=payload["step"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="2-digit run directories; the first gives the example")
    ap.add_argument("--judge", required=True)
    ap.add_argument("--checkpoint", default="step_800.pt")
    ap.add_argument("--pairs", type=int, default=2000)
    ap.add_argument("--pick", type=int, default=0, help="which qualifying typical game of the first run")
    ap.add_argument("--out", default="figures/mask_data.npz")
    ap.add_argument("--artifacts-root", default="artifacts")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = torch.device(args.device)

    played = [play(Path(r), args.checkpoint, args.judge, args.pairs, device, args.artifacts_root)
              for r in args.runs]
    for run, p in zip(args.runs, played):
        px = [r["final_pixels"] for r in p["records"]]
        print(f"{run} (step {p['step']}): mean final mask {np.mean(px):.1f} px")
    average = np.mean([p["freq"] for p in played], axis=0)

    first = played[0]
    size, records = first["size"], first["records"]
    median = int(np.median([r["final_pixels"] for r in records]))
    typical = [i for i, r in enumerate(records)
               if r["match"] and r["final_pixels"] == median
               and all(d == int(t) for d, t in zip(r["final_decision"], first["pair_labels"][i]))]
    i = typical[args.pick]
    mask = np.zeros(size * size, dtype=bool)
    mask[records[i]["final_partition"]] = True
    mask = mask.reshape(size, size)
    image = first["pair_images"][i]
    top, bottom = image[:size].numpy() > 0.5, image[size:].numpy() > 0.5
    six, seven = (top, bottom) if bool(first["six_first"][i]) else (bottom, top)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, average=average, mask=mask, six=six, seven=seven, pair=i,
             step=first["step"], mask_pixels=int(mask.sum()))
    print(f"wrote {args.out}: pair {i} of the first run, mask {int(mask.sum())} px (median {median}), "
          f"{len(typical)} typical pairs to choose from")


if __name__ == "__main__":
    main()
