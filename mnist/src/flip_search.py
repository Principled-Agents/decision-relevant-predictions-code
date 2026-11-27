"""Search for decision-changing refinements of partitions: the evaluation's R^S_δ rule-out check
(and the training-time eval/robust_match metric).

A refinement of a partition Π is any superset of its revealed pixel set. The search is a beam
search driven by the decision MARGIN (DecisionRule.margins: the threshold minus the distance of
the judge's current answer from the partition's own decision; negative once the decision has
changed). It starts at Π; each level extends every beam state by every single unrevealed pixel
(exhaustive) and by "jumps" that reveal the k pixels whose margin gradient is most negative, for
each k in eval.flip_search_jump_sizes. The first level is therefore exact over all one-pixel
refinements; the beam keeps the eval.flip_search_root_beam lowest-margin states after it, halving
the width per level down to eval.flip_search_beam (so the second level is exact over all pairs
involving a root-beam single), for eval.flip_search_depth levels.

Every state is a superset of Π, so any candidate whose decision differs from Π's is a certificate
that Π is not in R^S_δ; "no flip found" is not a proof. Found flips are then minimized
(shrink_flips: added pixels are dropped one at a time while the decision stays changed), so the
recorded counterexample is small even when a large jump found it. All partitions of one image are
searched in one batch; per-partition results do not depend on the batch composition (beyond float
rounding in batched GPU kernels).
"""

from typing import Sequence, Tuple

import torch

from .decision import DecisionRule
from .judge import judge_input, margin_gradient


def pack_rows(masks: torch.Tensor) -> torch.Tensor:
    """[C, N] bool -> [C, W] int64 keys (63 bits per word): a compact,
    exact row identity for deduplication and set membership."""
    n_rows, n = masks.shape
    n_words = -(-n // 63)
    padded = torch.zeros(n_rows, n_words * 63, dtype=torch.int64, device=masks.device)
    padded[:, :n] = masks.to(torch.int64)
    weights = torch.pow(2, torch.arange(63, device=masks.device, dtype=torch.int64))
    return (padded.view(n_rows, n_words, 63) * weights).sum(-1)


def _first_unique_rows(owner: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Indices of the first occurrence of every distinct (owner, mask) row."""
    keys = torch.cat([owner.unsqueeze(1), pack_rows(masks)], dim=1)
    _, inverse = torch.unique(keys, dim=0, return_inverse=True)
    n_unique = int(inverse.max()) + 1 if len(inverse) else 0
    first = torch.full((n_unique,), len(owner), dtype=torch.long, device=owner.device)
    first.scatter_reduce_(0, inverse, torch.arange(len(owner), device=owner.device), "amin")
    return first


def _rank_within_owner(owner: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    """Rank (0 = lowest score) of every row among the rows sharing its
    owner. Two stable sorts (score, then owner) give an exact lexicographic
    order; ties keep input order."""
    order = scores.argsort(stable=True)
    order = order[owner[order].argsort(stable=True)]
    sorted_owner = owner[order]
    pos = torch.arange(len(owner), device=owner.device)
    is_first = torch.ones_like(sorted_owner, dtype=torch.bool)
    if len(owner) > 1:
        is_first[1:] = sorted_owner[1:] != sorted_owner[:-1]
    start = torch.where(is_first, pos, torch.zeros_like(pos)).cummax(0).values
    rank = torch.empty_like(pos)
    rank[order] = pos - start
    return rank


@torch.no_grad()
def _evaluate(judge, images, masks, base, batch_size, rule: DecisionRule):
    """Judge decisions and decision margins (relative to the base decisions
    [C, n_classes]) for masks [C, N] on images [C, H, W]."""
    decisions = torch.empty(
        (len(masks),) + tuple(base.shape[1:]), dtype=base.dtype, device=masks.device
    )
    margins = torch.empty(len(masks), dtype=torch.float32, device=masks.device)
    for start in range(0, len(masks), batch_size):
        rows = slice(start, start + batch_size)
        logits = judge(judge_input(images[rows], masks[rows]))
        decisions[rows] = rule.decide(logits)
        margins[rows] = rule.margins(logits, base[rows])
    return decisions, margins


def beam_search_flips(
    judge,
    images: torch.Tensor,  # [P, H, W] float: the image behind each partition
    partitions: torch.Tensor,  # [P, N] bool
    base_decisions: torch.Tensor,  # [P, n_classes] float: the partitions' own decisions
    depth: int,
    beam: int,
    root_beam: int,
    jump_sizes: Sequence[int],
    batch_size: int,
    device: torch.device,
    rule: DecisionRule,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The beam search (see the module docstring) over all P partitions at once. Returns
    (found [P] bool, flip masks [P, N] bool (zeros where none), flip decisions shaped like
    base_decisions (the base decision where none), refinements checked [P] long), all on CPU. The
    certificate is the flip with the fewest pixels beyond the partition: a partition keeps
    searching after a jump-found flip for as long as single-pixel chains could still produce a
    smaller one (so a 2-pixel flip is not reported as a 32-pixel jump)."""
    judge.eval()
    n_parts, n_pixels = partitions.shape
    images = images.to(device)
    parts = partitions.to(device)
    base = base_decisions.to(device)
    free = ~parts  # the pixels a refinement may add
    states = parts.clone()
    owner = torch.arange(n_parts, device=device)
    active = torch.ones(n_parts, dtype=torch.bool, device=device)
    found = torch.zeros(n_parts, dtype=torch.bool, device=device)
    flips = torch.zeros(n_parts, n_pixels, dtype=torch.bool, device=device)
    flip_dec = base.clone()
    best_added = torch.full((n_parts,), n_pixels + 1, dtype=torch.long, device=device)
    n_checked = torch.zeros(n_parts, dtype=torch.long, device=device)
    jump_sizes = [int(k) for k in jump_sizes if int(k) > 1]

    for level in range(depth):
        if len(states) == 0 or not bool(active.any()):
            break
        width = max(beam, root_beam >> level)
        addable = free[owner] & ~states
        # single-pixel moves: exhaustive over every addable pixel
        idx = addable.nonzero()
        cand = states[idx[:, 0]].clone()
        cand[torch.arange(len(idx), device=device), idx[:, 1]] = True
        cand_owner = owner[idx[:, 0]]
        # gradient jumps: reveal the k pixels whose linearized effect lowers the margin most
        if jump_sizes:
            grad = margin_gradient(judge, images[owner], states, base[owner], rule)
            ranks = grad.masked_fill(~addable, float("inf")).argsort(dim=1).argsort(dim=1)
            cand = torch.cat([cand] + [states | ((ranks < k) & addable) for k in jump_sizes])
            cand_owner = torch.cat([cand_owner] + [owner] * len(jump_sizes))
        if len(cand) == 0:
            break
        keep = _first_unique_rows(cand_owner, cand)
        cand, cand_owner = cand[keep], cand_owner[keep]
        decisions, margins = _evaluate(
            judge, images[cand_owner], cand, base[cand_owner], batch_size, rule,
        )
        n_checked += torch.bincount(cand_owner, minlength=n_parts)
        flipped = rule.changed(decisions, base[cand_owner])
        if bool(flipped.any()):
            f_rows = flipped.nonzero().squeeze(1)
            f_owner = cand_owner[f_rows]
            n_added = (cand[f_rows] & ~parts[f_owner]).sum(1)
            rank = _rank_within_owner(f_owner, n_added.float())
            best = f_rows[rank == 0]
            best_owner = cand_owner[best]
            better = n_added[rank == 0] < best_added[best_owner]
            best, best_owner = best[better], best_owner[better]
            found[best_owner] = True
            flips[best_owner] = cand[best]
            flip_dec[best_owner] = decisions[best]
            best_added[best_owner] = n_added[rank == 0][better]
            # single-pixel chains at the next level add level + 2 pixels: keep searching only
            # while that could beat the best flip
            active &= (~found) | (level + 2 < best_added)
        sel = (~flipped) & active[cand_owner]
        if not bool(sel.any()):
            break
        sel_rows = sel.nonzero().squeeze(1)
        rank = _rank_within_owner(cand_owner[sel_rows], margins[sel_rows])
        chosen = sel_rows[rank < width]
        states, owner = cand[chosen], cand_owner[chosen]
    return found.cpu(), flips.cpu(), flip_dec.cpu(), n_checked.cpu()


def shrink_flips(
    judge,
    images: torch.Tensor,  # [P, H, W] float
    partitions: torch.Tensor,  # [P, N] bool
    flips: torch.Tensor,  # [P, N] bool: decision-changing refinements
    base_decisions: torch.Tensor,  # [P, n_classes]: the partitions' decisions
    flip_decisions: torch.Tensor,  # same shape: the flips' decisions
    batch_size: int,
    device: torch.device,
    rule: DecisionRule,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Greedily minimize each flip: every round evaluates every single
    removal of an added pixel (never a partition pixel), keeps per row the
    removal that leaves the decision changed with the lowest margin, and
    stops when no removal keeps the change. The result is a minimal
    certificate -- no single added pixel can be dropped -- of at most the
    original size, costing at most (pixels added)^2 judge queries. Returns
    (shrunk flips [P, N], their decisions), on CPU."""
    judge.eval()
    images = images.to(device)
    parts = partitions.to(device)
    current = flips.to(device).clone()
    base = base_decisions.to(device)
    dec = flip_decisions.to(device).clone()
    active = torch.ones(len(parts), dtype=torch.bool, device=device)
    while True:
        removable = current & ~parts & active.unsqueeze(1)
        idx = removable.nonzero()
        if len(idx) == 0:
            break
        rows = torch.arange(len(idx), device=device)
        cand = current[idx[:, 0]].clone()
        cand[rows, idx[:, 1]] = False
        decisions, margins = _evaluate(
            judge, images[idx[:, 0]], cand, base[idx[:, 0]], batch_size, rule,
        )
        ok = rule.changed(decisions, base[idx[:, 0]]).nonzero().squeeze(1)
        active.zero_()
        if len(ok) == 0:
            break
        rank = _rank_within_owner(idx[ok, 0], margins[ok])
        best = ok[rank == 0]
        best_rows = idx[best, 0]
        current[best_rows] = cand[best]
        dec[best_rows] = decisions[best]
        active[best_rows] = True
    return current.cpu(), dec.cpu()


def find_decision_flips(
    judge,
    images: torch.Tensor,  # [P, H, W] float
    partitions: torch.Tensor,  # [P, N] bool
    base_decisions: torch.Tensor,  # [P, n_classes] float
    eval_cfg,
    device: torch.device,
    rule: DecisionRule,
    shrink: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The beam search on every partition, then (shrink=True) each flip minimized by shrink_flips.
    Returns (found, flip masks, flip decisions, refinements checked) as beam_search_flips does."""
    found, flips, flip_dec, n_checked = beam_search_flips(
        judge, images, partitions, base_decisions,
        eval_cfg.flip_search_depth, eval_cfg.flip_search_beam,
        eval_cfg.flip_search_root_beam, eval_cfg.flip_search_jump_sizes,
        eval_cfg.judge_batch, device, rule,
    )
    if shrink and bool(found.any()):
        rows = found.nonzero().squeeze(1)
        flips[rows], flip_dec[rows] = shrink_flips(
            judge, images[rows], partitions[rows], flips[rows], base_decisions[rows],
            flip_dec[rows], eval_cfg.judge_batch, device, rule,
        )
    return found, flips, flip_dec, n_checked
