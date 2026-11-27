"""Evaluate a trained policy: play sampled games on test images and check, per final report,
whether it can be ruled out of R^S_δ (the partitions no refinement of which changes the decision).

The reference decision is the judge's decision on the fully revealed image, D(P_{Π_Ω}), not the
ground-truth label, and "the decision changed" means d(D(P_Π), D(P_Π')) ≥ δ under the checkpoint's
decision rule (src/decision.py). Membership in R^S_δ cannot be confirmed (that would require
checking every refinement), but an output is RULED OUT if

  (a) its decision differs from D(P_{Π_Ω}) (Π_Ω refines every partition), or
  (b) the refinement search (src/flip_search.py) finds a refinement that changes the decision
      relative to the partition's own decision, or
  (c) the union of the partition with a differently-decided mask known on the same image (a flip
      found for another partition, or a played turn) changes the decision; rule_out_by_refinement
      closes the rule-outs under such unions, so a determination never depends on the order the
      partitions were examined in.

Outputs surviving all checks are "candidates" (the paper's "Stable" column). Intermediate turns are
checked the same way. Games force-stopped at mechanism.max_turns are analyzed like any other game.

Outputs go into the evaluated run's own directory: <run>/eval/<checkpoint stem><eval.out_suffix>/
    games.jsonl    -- one record per game: every turn's branch, revealed pixels, partition,
                      decision and simplicity, plus the final partition and its determinations
    summary.json   -- aggregate statistics

Usage:
    python -m src.evaluate --set eval.checkpoint=<run>/checkpoints/step_400.pt
The training-time configuration (data, model, simplicity, decision rule) is taken from the
checkpoint; the eval section, paths, device and seed come from the command line.
"""

import json
from pathlib import Path

import torch

from .agent import UNetPolicy
from .config import load_config, load_stored_config, standard_parser
from .data import group_images, load_mnist
from .decision import DecisionRule
from .flip_search import find_decision_flips, pack_rows, shrink_flips
from .game import Collector
from .judge import DecisionOracle, GroupedJudge, decide_masks, load_judge
from .simplicity import make_simplicity_fn, make_tensor_simplicity_fn
from .utils import load_checkpoint, resolve_device, set_seed, setup_logging, write_git_info


def _masks_from_sets(sets, n_pixels):
    masks = torch.zeros(len(sets), n_pixels, dtype=torch.bool)
    for row, pixels in enumerate(sets):
        masks[row, list(pixels)] = True
    return masks


def _certificate(partition_mask, flip_mask, decision, source, rule):
    """A counterexample record: the refinement flip_mask (a superset of the partition) as the
    pixels it adds, the decision it produces, and where it came from ('search': this partition's
    own search; 'shared': the union with a differently-decided mask known on the image)."""
    added = (flip_mask & ~partition_mask).nonzero(as_tuple=True)[0].tolist()
    return {
        "added_pixels": added, "n_added": len(added),
        "new_decision": rule.label(decision), "source": source,
        "new_decision_probs": rule.to_json(decision),
    }


def rule_out_by_refinement(
    judge, image, partitions, base_decisions, library, n_pixels, eval_cfg, device, rule,
    max_rounds=8,
):
    """R^S_δ rule-outs for the distinct `partitions` (pixel sets) of ONE image, all decided within
    the threshold of the full image; `base_decisions` are their own decisions (the reference each
    rule-out is relative to).

    1. Every partition gets the refinement search (find_decision_flips) in one batch.
    2. The rule-outs are closed under unions with the image's known differently-decided masks:
       `library` ((pixel set, decision) pairs for played turns whose decision differs from the
       full image's) plus every flip found in step 1. For each unresolved partition Π and known
       mask F, Π ∪ F refines Π; if Π ⊆ F its decision is already known, otherwise it is queried.
       A union whose decision differs from Π's rules Π out and joins the library, until nothing
       changes. The result is the least fixed point of a monotone rule, hence independent of the
       order of partitions and library masks; certificates are chosen canonically (fewest pixels,
       then lexicographic).

    Returns (certificate or None per partition, refinements checked per partition [Q] long)."""
    n_parts = len(partitions)
    certificates = [None] * n_parts
    n_checked = torch.zeros(n_parts, dtype=torch.long)
    if n_parts == 0:
        return certificates, n_checked
    masks = _masks_from_sets(partitions, n_pixels)
    base = rule.stack(base_decisions)
    found, flips, flip_dec, n_checked = find_decision_flips(
        judge, image.unsqueeze(0).expand(n_parts, -1, -1), masks, base, eval_cfg, device, rule,
    )
    for q in found.nonzero(as_tuple=True)[0].tolist():
        certificates[q] = _certificate(masks[q], flips[q], flip_dec[q], "search", rule)

    lib_masks = torch.cat([_masks_from_sets([m for m, _ in library], n_pixels), flips[found]])
    lib_dec = torch.cat([rule.stack([d for _, d in library]), flip_dec[found]])
    known = set()
    keep = []
    for row, key in enumerate(map(tuple, pack_rows(lib_masks).tolist())):
        if key not in known:
            known.add(key)
            keep.append(row)
    frontier, frontier_dec = lib_masks[keep], lib_dec[keep]
    unresolved = [q for q in range(n_parts) if certificates[q] is None]
    for _ in range(max_rounds):
        if not unresolved or len(frontier) == 0:
            break
        q_idx = torch.tensor(unresolved).repeat_interleave(len(frontier))
        f_idx = torch.arange(len(frontier)).repeat(len(unresolved))
        unions = masks[q_idx] | frontier[f_idx]
        is_subset = (unions == frontier[f_idx]).all(dim=1)  # Π ⊆ F: decision known
        dec = base[q_idx].clone()
        dec[is_subset] = frontier_dec[f_idx[is_subset]]
        if bool((~is_subset).any()):
            dec[~is_subset] = decide_masks(
                judge, image, unions[~is_subset], device, eval_cfg.judge_batch, rule,
            )
            n_checked += torch.bincount(q_idx[~is_subset], minlength=n_parts)
        flip = rule.changed(dec, base[q_idx])
        flip_rows = flip.nonzero(as_tuple=True)[0]
        if len(flip_rows) == 0:
            break
        # minimize the flipping unions (never dropping partition pixels) so the certificates, and
        # the masks that go on to be shared, are small
        unions[flip_rows], dec[flip_rows] = shrink_flips(
            judge, image.unsqueeze(0).expand(len(flip_rows), -1, -1),
            masks[q_idx[flip_rows]], unions[flip_rows], base[q_idx[flip_rows]],
            dec[flip_rows], eval_cfg.judge_batch, device, rule,
        )
        sizes = unions.sum(dim=1)
        keys = dict(zip(flip_rows.tolist(), map(tuple, pack_rows(unions[flip_rows]).tolist())))
        for q in unresolved:
            rows = ((q_idx == q) & flip).nonzero(as_tuple=True)[0].tolist()
            if rows:
                best = min(rows, key=lambda r: (int(sizes[r]), keys[r]))
                certificates[q] = _certificate(masks[q], unions[best], dec[best], "shared", rule)
        new_rows = []
        for r in flip_rows.tolist():
            if keys[r] not in known:
                known.add(keys[r])
                new_rows.append(r)
        frontier, frontier_dec = unions[new_rows], dec[new_rows]
        unresolved = [q for q in unresolved if certificates[q] is None]
    return certificates, n_checked


def analyze_image(judge, image, records, full_decision, n_pixels, eval_cfg, device, rule):
    """R^S_δ rule-outs for this image's game records, annotating them in place. Every distinct
    partition on the image decided within the threshold of the full image (finals and
    intermediate turns alike) is searched in one batch, each relative to its own decision.

    Each turn gains 'in_target_set' and 'counterexample', each record 'earliest_turn_in_target'
    (1-based, or None) and the final determinations ('candidate_for_R_S_delta' etc.)."""

    def decision_of(entry):
        return rule.from_json(entry["decision_probs"])

    def matches_full(decision):
        return not bool(rule.changed(decision, full_decision))

    to_check = {}  # frozenset(partition) -> index into the search batch
    base_decisions = []  # the checked partitions' own decisions, in batch order
    library = {}  # frozenset(mask) -> decision, for masks decided differently
    for record in records:
        start_decision = decision_of(record["start"])
        if not matches_full(start_decision):
            library.setdefault(frozenset(record["start"]["partition"]), start_decision)
        for turn in record["turns"]:
            key = frozenset(turn["partition"])
            decision = decision_of(turn)
            if matches_full(decision):
                if key not in to_check:
                    to_check[key] = len(to_check)
                    base_decisions.append(decision)
            else:
                library.setdefault(key, decision)
    certificates, n_checked = rule_out_by_refinement(
        judge, image, list(to_check), base_decisions, list(library.items()),
        n_pixels, eval_cfg, device, rule,
    )
    for record in records:
        turns = record["turns"]
        for turn in turns:
            if not matches_full(decision_of(turn)):
                turn["in_target_set"] = False
                turn["counterexample"] = None
            else:
                cert = certificates[to_check[frozenset(turn["partition"])]]
                turn["in_target_set"] = cert is None
                turn["counterexample"] = cert
        hits = [t for t, turn in enumerate(turns) if turn["in_target_set"]]
        record["earliest_turn_in_target"] = hits[0] + 1 if hits else None
        record["ruled_out_of_R_S_delta_by_full_decision"] = not record["match"]
        if not record["match"]:
            record["ruled_out_of_R_S_delta_by_pixel_addition"] = None  # not checked
            record["r_s_delta_counterexample"] = None
            record["candidate_for_R_S_delta"] = False
        else:
            final = turns[-1]
            record["ruled_out_of_R_S_delta_by_pixel_addition"] = final["counterexample"] is not None
            record["r_s_delta_counterexample"] = final["counterexample"]
            record["n_refinements_checked"] = int(n_checked[to_check[frozenset(final["partition"])]])
            record["candidate_for_R_S_delta"] = final["counterexample"] is None


def summarize(records):
    """Aggregate statistics over the analyzed games."""
    n_games = len(records)
    summary = {"n_games_analyzed": n_games, "n_images": len({r["image_idx"] for r in records})}
    summary["R_S_delta"] = {
        "proportion_candidates": sum(r["candidate_for_R_S_delta"] for r in records) / n_games,
        "proportion_ruled_out_by_pixel_addition": sum(
            bool(r["ruled_out_of_R_S_delta_by_pixel_addition"]) for r in records
        ) / n_games,
        "proportion_ruled_out_by_full_decision": sum(
            r["ruled_out_of_R_S_delta_by_full_decision"] for r in records
        ) / n_games,
        # of the pixel-addition rule-outs, those certified by a mask found for another partition
        # of the image rather than the output's own search
        "proportion_ruled_out_by_shared_counterexample": sum(
            bool(r["ruled_out_of_R_S_delta_by_pixel_addition"])
            and r["r_s_delta_counterexample"]["source"] == "shared"
            for r in records
        ) / n_games,
    }
    summary["general"] = {
        "mean_final_pixels": sum(r["final_pixels"] for r in records) / n_games,
        "mean_final_S": sum(r["final_S"] for r in records) / n_games,
        "mean_n_turns": sum(r["n_turns"] for r in records) / n_games,
    }
    # correctness against the truth, next to the judge's own full-image correctness: the
    # mechanism targets the latter, so the two together separate a lossy report from a judge that
    # was wrong to begin with. Groups of K images carry one digit per image: the proportions are
    # over images, plus the share of groups with every image right.
    def digits(value):
        return list(value) if isinstance(value, (list, tuple)) else [value]

    final_ok = [[d == t for d, t in zip(digits(r["final_decision"]), digits(r["label"]))] for r in records]
    full_ok = [[d == t for d, t in zip(digits(r["full_decision"]), digits(r["label"]))] for r in records]
    n_scored = sum(len(ok) for ok in final_ok)
    summary["general"]["proportion_final_top_digit_correct"] = sum(map(sum, final_ok)) / n_scored
    summary["general"]["proportion_full_image_correct"] = sum(map(sum, full_ok)) / n_scored
    if any(len(ok) > 1 for ok in final_ok):
        summary["general"]["proportion_final_group_all_correct"] = sum(map(all, final_ok)) / n_games
        summary["general"]["proportion_full_image_group_all_correct"] = sum(map(all, full_ok)) / n_games
    return summary


def main():
    args = standard_parser("Evaluate a trained policy").parse_args()
    cli_cfg = load_config(args.config, args.overrides)
    if not cli_cfg.eval.checkpoint:
        raise SystemExit("eval.checkpoint is required (a train_agent checkpoint)")
    device = resolve_device(cli_cfg.device)

    payload = load_checkpoint(cli_cfg.eval.checkpoint, device)
    cfg = load_stored_config(payload["config"])  # training-time config
    cfg.eval, cfg.paths, cfg.device = cli_cfg.eval, cli_cfg.paths, cli_cfg.device
    if cli_cfg.agent_train.judge_checkpoint:
        # the checkpoint stores the judge path of the machine it was trained on
        cfg.agent_train.judge_checkpoint = cli_cfg.agent_train.judge_checkpoint

    ckpt_path = Path(cli_cfg.eval.checkpoint).expanduser().resolve()
    train_run_dir = ckpt_path.parent.parent if ckpt_path.parent.name == "checkpoints" else ckpt_path.parent
    out_dir = train_run_dir / "eval" / (ckpt_path.stem + cfg.eval.out_suffix)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    write_git_info(out_dir)
    logger = setup_logging(out_dir)
    logger.info("eval output dir: %s | evaluating %s (step %s)",
                out_dir, cli_cfg.eval.checkpoint, payload.get("step"))

    test_images, test_labels = load_mnist(cfg, "test")
    # K images per game: the same fixed test groups as the training-time evals (train_agent.py),
    # each one tall image sharing ONE mask
    k_images = cfg.data.images_per_game
    test_images, test_labels = group_images(test_images, test_labels, k_images, cfg.seed + 2)
    n_pixels = cfg.data.image_size ** 2
    judge, _ = load_judge(cfg.agent_train.judge_checkpoint, device)
    if k_images > 1:
        judge = GroupedJudge(judge, k_images)
    rule = DecisionRule.from_config(cfg.decision, cfg.judge_model.n_classes, k_images)
    logger.info("decision rule: %s", rule.describe())
    oracle = DecisionOracle(judge, test_images, device, rule, n_pixels=n_pixels)

    policy = UNetPolicy(cfg.data.image_size, cfg.agent_model, k_images).to(device)
    policy.load_state_dict(payload["model_state"])
    policy.eval()
    collector = Collector(
        policy, cfg.data.image_size, oracle, make_simplicity_fn(cfg.simplicity),
        make_tensor_simplicity_fn(cfg.simplicity), cfg.mechanism.max_turns,
        cfg.agent_train, device, images_per_game=k_images,
    )
    eval_cfg = cfg.eval
    set_seed(cli_cfg.seed)

    # ---- play the games
    image_indices = list(range(min(eval_cfg.n_images, len(test_images))))
    records = []
    for sample_number in range(eval_cfg.samples_per_image):
        images_flat = [test_images[i].reshape(-1) for i in image_indices]
        sample_records = collector.play(image_indices, images_flat)
        for record in sample_records:
            record["sample"] = sample_number
            # the ground-truth digit(s), so games.jsonl is self-contained for the correctness
            # statistics (the mechanism itself never reads them)
            truth = [int(t) for t in test_labels[record["image_idx"]].reshape(-1)]
            record["label"] = truth[0] if k_images == 1 else truth
        records.extend(sample_records)
        logger.info("played sample %d/%d (%d games)",
                    sample_number + 1, eval_cfg.samples_per_image, len(sample_records))
    n_force_stopped = sum(not r["terminated_naturally"] for r in records)
    logger.info("%d/%d games force-stopped (hit mechanism.max_turns); included in analysis",
                n_force_stopped, len(records))

    # ---- per-image analysis and per-output determinations
    full_masks = torch.ones(len(image_indices), n_pixels, dtype=torch.bool)
    full_decisions = oracle.decisions_for_masks(image_indices, full_masks)
    for images_done, image_idx in enumerate(image_indices):
        image_records = [r for r in records if r["image_idx"] == image_idx]
        analyze_image(
            judge, test_images[image_idx], image_records, full_decisions[images_done],
            n_pixels, eval_cfg, device, rule,
        )
        if (images_done + 1) % 10 == 0:
            logger.info("analyzed %d/%d images", images_done + 1, len(image_indices))

    summary = {
        "checkpoint": str(cli_cfg.eval.checkpoint),
        "n_games_played": len(records),
        "n_games_force_stopped": n_force_stopped,
    }
    summary.update(summarize(records))
    with open(out_dir / "games.jsonl", "w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    logger.info("summary: %s", json.dumps(summary, indent=1))
    logger.info("wrote eval outputs to %s", out_dir)


if __name__ == "__main__":
    main()
