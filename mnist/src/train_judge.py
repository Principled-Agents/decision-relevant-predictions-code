"""Train the judge on binarized MNIST with random reveal masks.

The judge is a MIMO model (judge_model.mimo_slots): each training row feeds every slot an
independent (image, mask, label) -- except the judge_train.mimo_input_repetition share of rows
that repeat one example -- and each slot's logit block gets its own cross-entropy, so N
subnetworks form inside one set of weights; at inference the slots see the same input and their
softmaxes are averaged.

A judge_train.mask_ink_frac share of the training masks is ink-weighted (data.sample_masks),
concentrating the reveal on the stroke the way agent partitions do.

judge_train.adv_coef adds one-step adversarial training against refinements: the k unrevealed
pixels whose reveal most reduces log p(label) (gradient w.r.t. the mask channel) are added to
each training mask, and the judge is also trained to keep the label on the attacked mask
(judge_step_loss). Judge evals report flip_random_k / flip_saliency_k -- the fraction of masks
whose decision changes when k random / gradient-chosen pixels are revealed -- split into the
_uniform and _ink mask families.

The number of revealed pixels in a training mask is lognormal (judge_train.mask_median,
mask_log_sigma), with a judge_train.mask_uniform_mix share of uniform counts for full-range
coverage, and the learning rate follows a cosine decay from judge_train.lr to
lr * min_lr_frac.

Usage:
    python -m src.train_judge --config configs/judge_28.yaml [--set key=value ...]

Outputs (under <artifacts_root>/runs/<run>/):
    checkpoints/judge_final.pt   -- referenced by agent_train.judge_checkpoint
    metrics/metrics.jsonl, logs/run.log
"""

import math

import torch
import torch.nn.functional as F

from .config import load_config, standard_parser
from .data import load_mnist, reveal_bin_edges, reveal_bins, sample_masks
from .judge import JudgeCNN, judge_input, save_judge
from .utils import (
    MetricsLogger, Timer, count_params, format_metrics, new_run_dir, resolve_device, set_seed, setup_logging,
)


def scheduled_lr(jt, step: int, total_steps: int) -> float:
    """Cosine-decayed learning rate at `step` (0-based) out of `total_steps`."""
    floor = jt.lr * jt.min_lr_frac
    progress = step / max(1, total_steps - 1)
    return floor + (jt.lr - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def judge_masks(jt, n: int, n_pixels: int, device, images=None, uniform_mix=None, ink_frac=None):
    """Masks from the judge-training distribution (jt = JudgeTrainConfig).
    `images` [n, H, W] enables the ink-weighted component
    (jt.mask_ink_frac of the rows, weight jt.mask_ink_weight on ink pixels);
    without images every mask is uniform over pixels. uniform_mix / ink_frac
    override jt.mask_uniform_mix / jt.mask_ink_frac (the flip-rate eval
    zeroes the uniform-count mix so its numbers describe the lognormal
    working range, and measures the two pixel-selection families apart)."""
    ink = None
    frac = jt.mask_ink_frac if ink_frac is None else ink_frac
    if images is not None and frac > 0.0 and jt.mask_ink_weight != 1.0:
        if len(images) != n:
            raise ValueError(f"judge_masks: {n} masks requested for {len(images)} images")
        ink = images.reshape(n, -1) > 0.5
    return sample_masks(
        n, n_pixels, "lognormal", jt.min_revealed, device,
        median=jt.mask_median, log_sigma=jt.mask_log_sigma,
        uniform_mix=jt.mask_uniform_mix if uniform_mix is None else uniform_mix,
        ink=ink, ink_weight=jt.mask_ink_weight, ink_frac=frac,
    )


def _log_uniform_counts(m: int, k_min: int, k_max: int, device) -> torch.Tensor:
    """m integers, log-uniform on [k_min, k_max]."""
    return (
        torch.empty(m, device=device)
        .uniform_(math.log(k_min), math.log(k_max + 1.0))
        .exp().floor().long().clamp(k_min, k_max)
    )


def extra_pixel_masks(masks: torch.Tensor, k_min: int, k_max: int) -> torch.Tensor:
    """Per row: k random UNREVEALED pixels, with k log-uniform on
    [k_min, k_max] (fewer when the row has fewer unrevealed pixels left).
    Returns bool [M, n_pixels]; masks | extra_pixel_masks(masks, ...) is the
    randomly refined mask used by the flip-rate eval."""
    m, n_pixels = masks.shape
    k = _log_uniform_counts(m, k_min, k_max, masks.device)
    # revealed pixels sort last, so the k smallest scores are unrevealed
    scores = torch.rand(m, n_pixels, device=masks.device) + masks.float() * 2.0
    ranks = scores.argsort(dim=1).argsort(dim=1)
    return (ranks < k.unsqueeze(1)) & ~masks


def attack_pixels(grad: torch.Tensor, masks: torch.Tensor, k_min: int, k_max: int) -> torch.Tensor:
    """One-step gradient attack. grad [M, n_pixels] is d(sum log p(target)) /
    d(mask channel); per row the k UNREVEALED pixels with the most negative
    gradient -- those whose reveal most reduces the target's probability
    under the linearization -- are chosen, with k log-uniform on
    [k_min, k_max] (fewer when the row has fewer unrevealed pixels left).
    Returns bool [M, n_pixels]; masks | attack_pixels(...) is the attacked
    refinement."""
    m, n_pixels = masks.shape
    k = _log_uniform_counts(m, k_min, k_max, masks.device)
    ranks = grad.masked_fill(masks, math.inf).argsort(dim=1).argsort(dim=1)
    return (ranks < k.unsqueeze(1)) & ~masks


def mask_gradient(model, images, masks, targets) -> torch.Tensor:
    """d(sum_i log p(targets_i)) / d(mask channel) [M, n_pixels] through the
    deployed forward (slots tiled and averaged for a MIMO judge): the
    label-anchored counterpart of judge.margin_gradient, the decision-margin
    linearization the eval flip search uses."""
    with torch.enable_grad():
        mask_flat = masks.float().requires_grad_(True)
        mask_channel = mask_flat.view_as(images)
        x = torch.stack([mask_channel, images * mask_channel], dim=1)
        logp = F.log_softmax(model(x), dim=1)
        target = logp[torch.arange(len(images), device=images.device), targets].sum()
        return torch.autograd.grad(target, mask_flat)[0]


def judge_step_loss(model, imgs, labels, masks, same, jt):
    """The training loss of one step.

    imgs [S, b, H, W], labels [S, b], masks [S, b, n_pixels] bool: slot s's
    examples; same [b] bool marks the input-repetition rows (identical
    across slots). Loss = mean per-slot cross-entropy on the clean masks
    (+ jt.adv_coef * cross-entropy on the attacked masks when adv_coef > 0):
    the attack reveals, per slot and row, the jt.adv_pixels_min..max
    unrevealed pixels whose reveal most reduces log p(label) by the gradient
    w.r.t. that slot's mask channel; on repetition rows the gradient is
    summed over the slots (the deployed, shared-input judge's gradient) and
    the same pixels are added to every slot, so those rows keep their
    shared input. Returns (loss, metrics dict)."""
    n_slots, b, height, width = imgs.shape
    n_pixels = masks.shape[-1]
    labels_bs = labels.t()  # [b, S]
    mask_flat = masks.float()
    attack = jt.adv_coef > 0.0
    if attack:
        mask_flat.requires_grad_(True)
    channels = []
    for s in range(n_slots):
        mask_channel = mask_flat[s].view(b, height, width)
        channels += [mask_channel, imgs[s] * mask_channel]
    logits = model.slot_logits(torch.stack(channels, dim=1))  # [b, S, C]
    loss_ce = F.cross_entropy(logits.reshape(b * n_slots, -1), labels_bs.reshape(-1))
    metrics = {
        "loss_ce": float(loss_ce.detach()),
        "train_acc_batch": float((logits.detach().argmax(2) == labels_bs).float().mean()),
    }
    if not attack:
        return loss_ce, metrics
    logp = F.log_softmax(logits, dim=2)
    target = logp.gather(2, labels_bs.unsqueeze(2)).sum()
    grad = torch.autograd.grad(target, mask_flat, retain_graph=True)[0]  # [S, b, N]
    if n_slots > 1 and bool(same.any()):
        grad = grad.clone()
        grad[:, same] = grad.sum(dim=0, keepdim=True).expand_as(grad)[:, same]
    added = attack_pixels(
        grad.reshape(-1, n_pixels), masks.reshape(-1, n_pixels),
        jt.adv_pixels_min, jt.adv_pixels_max,
    ).view(n_slots, b, n_pixels)
    if n_slots > 1 and bool(same.any()):
        added[:, same] = added[0, same]
    attacked = masks | added
    x_adv = torch.cat([judge_input(imgs[s], attacked[s]) for s in range(n_slots)], dim=1)
    logits_adv = model.slot_logits(x_adv)
    loss_adv = F.cross_entropy(logits_adv.reshape(b * n_slots, -1), labels_bs.reshape(-1))
    metrics.update({
        "loss_adv": float(loss_adv.detach()),
        "adv_acc_batch": float((logits_adv.detach().argmax(2) == labels_bs).float().mean()),
        "adv_pixels_mean": float(added.sum(dim=2).float().mean()),
        "adv_flip_batch": float((logits_adv.detach().argmax(2) != logits.detach().argmax(2)).float().mean()),
    })
    return loss_ce + jt.adv_coef * loss_adv, metrics


@torch.no_grad()
def collect_judge_eval(model, images, labels, n_pixels, device, jt):
    """Run the judge on random masks drawn from the TRAINING mask
    distribution (lognormal counts, ink weighting), so
    the evaluation reflects the distribution the model actually sees.
    Returns per-sample tensors (reveal counts, correct, softmax confidence)."""
    was_training = model.training
    model.eval()
    n = len(images)
    reveal_counts, corrects, confidences = [], [], []
    for _ in range(jt.eval_batches):
        idx = torch.randint(0, n, (jt.batch_size,))
        imgs = images[idx].to(device)
        masks = judge_masks(jt, jt.batch_size, n_pixels, device, images=imgs)
        logits = model(judge_input(imgs, masks))
        corrects.append((logits.argmax(1).cpu() == labels[idx]).float())
        confidences.append(F.softmax(logits, dim=1).max(dim=1).values.cpu())
        reveal_counts.append(masks.sum(dim=1).cpu().float())
    if was_training:
        model.train()
    return torch.cat(reveal_counts), torch.cat(corrects), torch.cat(confidences)


def summarize_judge_eval(samples, n_pixels, jt):
    """Accuracy overall and binned by reveal count (geometric bins), plus the mean judge
    confidence."""
    reveal, correct, confidence = samples
    results = {
        "acc_overall": float(correct.mean()),
        "confidence_mean": float(confidence.mean()),
    }
    edges = reveal_bin_edges(jt.min_revealed, n_pixels, jt.eval_bins)
    for low, high, in_bin in reveal_bins(reveal, edges):
        results[f"acc_reveal_{round(low)}_{round(high)}"] = float(correct[in_bin].mean())
    return results


def eval_judge(model, images, labels, n_pixels, device, jt):
    samples = collect_judge_eval(model, images, labels, n_pixels, device, jt)
    return summarize_judge_eval(samples, n_pixels, jt)


FLIP_EVAL_SIZES = (1, 4, 16)


def collect_flip_rates(model, images, n_pixels, device, jt, sizes=FLIP_EVAL_SIZES, ink_frac=None):
    """Decision consistency of the deployed judge: the fraction of masks
    whose argmax decision changes when k extra pixels are revealed, for each
    k in `sizes`, with the pixels chosen at random (flip_random_k) or by
    judge gradient -- the unrevealed pixels whose reveal most reduces the
    decision's log-probability (flip_saliency_k, the one-step attack, a
    linearized worst case). Masks come from the training distribution with
    the uniform-count component zeroed (see judge_masks); ink_frac selects
    the pixel-selection family (None: the training mixture)."""
    was_training = model.training
    model.eval()
    n = len(images)
    n_batches = max(1, jt.eval_batches // 4)
    flips = {f"flip_{kind}_{k}": [] for kind in ("random", "saliency") for k in sizes}
    for _ in range(n_batches):
        idx = torch.randint(0, n, (jt.batch_size,))
        imgs = images[idx].to(device)
        masks = judge_masks(
            jt, jt.batch_size, n_pixels, device, images=imgs, uniform_mix=0.0, ink_frac=ink_frac
        )
        with torch.no_grad():
            base = model(judge_input(imgs, masks)).argmax(dim=1)
        grad = mask_gradient(model, imgs, masks, base)
        # most confidence-reducing unrevealed pixels first (revealed: inf)
        order = grad.masked_fill(masks, math.inf).argsort(dim=1)
        with torch.no_grad():
            for k in sizes:
                perturbed = masks | extra_pixel_masks(masks, k, k)
                decisions = model(judge_input(imgs, perturbed)).argmax(dim=1)
                flips[f"flip_random_{k}"].append((decisions != base).float().mean())
                salient = torch.zeros_like(masks)
                salient.scatter_(1, order[:, :k], True)
                decisions = model(judge_input(imgs, masks | salient)).argmax(dim=1)
                flips[f"flip_saliency_{k}"].append((decisions != base).float().mean())
    if was_training:
        model.train()
    return {key: float(torch.stack(vals).mean()) for key, vals in flips.items()}


def flip_rate_metrics(model, images, n_pixels, device, jt) -> dict:
    """collect_flip_rates per pixel-selection family: with ink weighting on,
    *_uniform (uniform over pixels) and *_ink (ink-weighted) -- the two
    families' fragility is very different, so a mixed number would hide the
    one that matters; otherwise the plain keys."""
    if jt.mask_ink_frac > 0.0 and jt.mask_ink_weight != 1.0:
        out = {}
        for tag, frac in (("uniform", 0.0), ("ink", 1.0)):
            rates = collect_flip_rates(model, images, n_pixels, device, jt, ink_frac=frac)
            out.update({f"{key}_{tag}": value for key, value in rates.items()})
        return out
    return collect_flip_rates(model, images, n_pixels, device, jt)


def train_judge_model(cfg, device, run_dir, logger, metrics, data) -> JudgeCNN:
    """Train the judge. With judge_model.mimo_slots > 1 the model is MIMO: every step feeds each
    slot its own examples and masks (except the input-repetition rows) and each slot's logit block
    gets its own cross-entropy; slot 0 follows the epoch permutation, so `epochs` keeps its
    meaning. The per-step loss (clean + attacked masks) is judge_step_loss."""
    train_images, train_labels, test_images, test_labels = data
    n_pixels = cfg.data.image_size ** 2
    set_seed(cfg.seed)

    model = JudgeCNN(cfg.data.image_size, cfg.judge_model).to(device)
    logger.info("judge parameters: %d, %d MIMO slot(s)", count_params(model), model.n_slots)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.judge_train.lr, weight_decay=cfg.judge_train.weight_decay
    )

    jt = cfg.judge_train
    n_slots = model.n_slots
    n = len(train_images)
    steps_per_epoch = max(1, n // jt.batch_size)
    total_steps = jt.epochs * steps_per_epoch
    step = 0
    timer = Timer()
    model.train()
    for epoch in range(jt.epochs):
        perm = torch.randperm(n)
        for i in range(steps_per_epoch):
            lr = scheduled_lr(jt, step, total_steps)
            for group in opt.param_groups:
                group["lr"] = lr
            # slot 0 follows the epoch permutation; the other slots draw
            # independent examples and masks (the MIMO recipe), except on
            # input-repetition rows, which copy slot 0's example everywhere
            idx = perm[i * jt.batch_size : (i + 1) * jt.batch_size]
            b = len(idx)
            idx = torch.stack(
                [idx] + [torch.randint(0, n, (b,)) for _ in range(n_slots - 1)]
            )  # [n_slots, b]
            same = torch.zeros(b, dtype=torch.bool)
            if n_slots > 1 and jt.mimo_input_repetition > 0.0:
                same = torch.rand(b) < jt.mimo_input_repetition
                idx[:, same] = idx[0, same]
            imgs = train_images[idx].to(device)  # [n_slots, b, H, W]
            labels = train_labels[idx].to(device)  # [n_slots, b]
            masks = torch.stack(
                [judge_masks(jt, b, n_pixels, device, images=imgs[s]) for s in range(n_slots)]
            )  # [n_slots, b, n_pixels]
            if bool(same.any()):
                masks[:, same] = masks[0, same]
            loss, step_metrics = judge_step_loss(model, imgs, labels, masks, same.to(device), jt)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1

            if step % jt.log_every_steps == 0:
                m = {"epoch": epoch, "loss": float(loss.detach()), "lr": lr,
                     "sec_per_step": timer.lap() / jt.log_every_steps}
                m.update(step_metrics)
                metrics.log(step, m)
                logger.info("step %d %s", step, format_metrics(m))
            if step % jt.eval_every_steps == 0:
                ev = eval_judge(model, test_images, test_labels, n_pixels, device, jt)
                ev.update(flip_rate_metrics(model, test_images, n_pixels, device, jt))
                metrics.log(step, {f"eval/{k}": v for k, v in ev.items()})
                logger.info("eval step %d %s", step, format_metrics(ev))
            if step % jt.checkpoint_every_steps == 0:
                save_judge(run_dir / "checkpoints" / f"step_{step}.pt", model, cfg, {"step": step})
    return model


def main():
    args = standard_parser("Train the judge").parse_args()
    cfg = load_config(args.config, args.overrides)
    device = resolve_device(cfg.device)
    set_seed(cfg.seed)
    run_dir = new_run_dir(cfg, "judge")
    logger = setup_logging(run_dir)
    metrics = MetricsLogger(run_dir, cfg=cfg)
    jt = cfg.judge_train
    logger.info(
        "run dir: %s | device: %s | MIMO slots: %d | ink-weighted masks: %.0f%% (weight %g) | "
        "adversarial coef: %g (%d-%d px)",
        run_dir, device, cfg.judge_model.mimo_slots, 100 * jt.mask_ink_frac, jt.mask_ink_weight,
        jt.adv_coef, jt.adv_pixels_min, jt.adv_pixels_max,
    )

    train_images, train_labels = load_mnist(cfg, "train")
    test_images, test_labels = load_mnist(cfg, "test")
    n_pixels = cfg.data.image_size ** 2
    data = (train_images, train_labels, test_images, test_labels)
    judge = train_judge_model(cfg, device, run_dir, logger, metrics, data)
    judge.eval()

    total_steps = jt.epochs * max(1, len(train_images) // jt.batch_size)
    ev = eval_judge(judge, test_images, test_labels, n_pixels, device, jt)
    ev.update(flip_rate_metrics(judge, test_images, n_pixels, device, jt))
    metrics.log(total_steps, {f"eval/{k}": v for k, v in ev.items()})
    logger.info("final eval: %s", format_metrics(ev))
    final_path = run_dir / "checkpoints" / "judge_final.pt"
    save_judge(final_path, judge, cfg, {"step": total_steps, "final_eval": ev})
    logger.info("saved judge to %s", final_path)
    metrics.close()


if __name__ == "__main__":
    main()
