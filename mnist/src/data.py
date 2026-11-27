"""Binarized MNIST loading and random mask sampling."""

import math
from typing import Tuple

import torch
import torch.nn.functional as F

from .config import Config
from .utils import artifacts_root, get_logger


def load_mnist(cfg: Config, split: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns (images [n, H, W] float32 in {0,1}, labels [n] int64).

    Downloads MNIST (via torchvision) into <artifacts_root>/data on first use.
    Images are resized to data.image_size and binarized at binarize_threshold.
    """
    import torchvision  # imported here so the table and figure scripts do not need it

    root = artifacts_root(cfg) / "data"
    root.mkdir(parents=True, exist_ok=True)
    ds = torchvision.datasets.MNIST(str(root), train=(split == "train"), download=True)
    images = ds.data.float() / 255.0  # [n, 28, 28]
    labels = ds.targets.long()

    size = cfg.data.image_size
    if size != 28:
        images = F.interpolate(
            images[:, None], size=(size, size), mode="bilinear", antialias=True
        )[:, 0]
    # binary values stored as float32, the type the judge and the policy read
    images = (images > cfg.data.binarize_threshold).float()
    get_logger().info(
        "loaded MNIST %s: %d images at %dx%d (binarized at %.2f)",
        split, len(images), size, size, cfg.data.binarize_threshold,
    )
    return images, labels


def group_images(
    images: torch.Tensor, labels: torch.Tensor, k: int, seed: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fixed random groups of k images for the joint-partition games
    (data.images_per_game): images [n, H, W] -> [n // k, k * H, W], the k
    images of a group stacked along the height axis, and labels [n] ->
    [n // k, k]. The grouping is one seeded permutation cut into consecutive
    chunks (any remainder is dropped), so a group index identifies its images
    for the whole run and the decision cache stays valid. k = 1 returns the
    images unchanged, with labels as [n, 1]."""
    if k == 1:
        return images, labels.reshape(-1, 1)
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(images), generator=generator)
    n_groups = len(images) // k
    order = order[: n_groups * k].reshape(n_groups, k)
    height, width = images.shape[1:]
    return images[order].reshape(n_groups, k * height, width), labels[order]


def sample_masks(
    n: int,
    n_pixels: int,
    dist: str,
    min_revealed: int = 0,
    device: torch.device = torch.device("cpu"),
    median: float = 30.0,
    log_sigma: float = 0.8,
    uniform_mix: float = 0.0,
    ink: torch.Tensor = None,
    ink_weight: float = 1.0,
    ink_frac: float = 0.0,
) -> torch.Tensor:
    """Random reveal masks [n, n_pixels] bool with k revealed pixels per row.

    The reveal COUNT k follows `dist`:
    'biased_small': k log-uniform on {1..n_pixels}, clamped below by min_revealed
                    (the games' random starting partitions)
    'lognormal':    ln k ~ Normal(ln median, log_sigma), rounded and clamped to
                    {min_revealed..n_pixels}; with probability uniform_mix the
                    draw is replaced by a uniform one (full-range coverage); the judge's
                    training masks

    WHICH k pixels are revealed is uniform over the pixels, unless `ink`
    ([n, n_pixels] bool, the row's image binarized) is given with
    ink_weight > 1 and ink_frac > 0: then each row is, with probability
    ink_frac, drawn WITHOUT replacement with weight ink_weight on ink
    pixels and 1 on blank ones (Efraimidis-Spirakis keys -ln(u)/w, smallest
    k kept), so the reveal concentrates on the stroke the way agent
    partitions do -- partial strokes at small k, the whole digit plus a few
    blank pixels around the median k. The other rows stay uniform.
    """
    if dist == "biased_small":
        # u log-uniform on [0, log(N+1)) so floor(exp(u)) covers all of
        # {1..N}, including the fully revealed mask
        u = torch.rand(n, device=device) * math.log(n_pixels + 1.0)
        k = torch.exp(u).floor().long().clamp(max(min_revealed, 1), n_pixels)
    elif dist == "lognormal":
        k = (
            (torch.randn(n, device=device) * log_sigma + math.log(median))
            .exp().round().long().clamp(min_revealed, n_pixels)
        )
        if uniform_mix > 0.0:
            uniform_k = torch.randint(min_revealed, n_pixels + 1, (n,), device=device)
            k = torch.where(torch.rand(n, device=device) < uniform_mix, uniform_k, k)
    else:
        raise ValueError(f"unknown mask dist {dist!r}")
    scores = torch.rand(n, n_pixels, device=device)
    if ink is not None and ink_weight != 1.0 and ink_frac > 0.0:
        if ink.shape != (n, n_pixels):
            raise ValueError(f"ink must have shape {(n, n_pixels)}, got {tuple(ink.shape)}")
        weights = torch.where(
            ink.to(device), torch.full_like(scores, float(ink_weight)), torch.ones_like(scores)
        )
        keys = -torch.log(scores.clamp_min(1e-12)) / weights
        weighted_row = torch.rand(n, device=device) < ink_frac
        scores = torch.where(weighted_row[:, None], keys, scores)
    order = scores.argsort(dim=1).argsort(dim=1)  # ranks per row: k smallest win
    return order < k[:, None]


def reveal_bin_edges(min_revealed: int, n_pixels: int, n_bins: int) -> torch.Tensor:
    """Geometric bin edges over reveal counts (the judge's lognormal training counts live on a
    log scale), so each bin holds comparable probability mass."""
    lo = float(max(min_revealed, 1))
    return torch.logspace(math.log10(lo), math.log10(float(n_pixels)), n_bins + 1)


def reveal_bins(reveal_counts: torch.Tensor, bin_edges: torch.Tensor):
    """Split per-sample reveal counts into the given bins; yields
    (low, high, boolean index) for every nonempty bin. The last bin is
    right-closed so the maximum count is included."""
    n_bins = len(bin_edges) - 1
    for b in range(n_bins):
        low, high = float(bin_edges[b]), float(bin_edges[b + 1])
        in_bin = (reveal_counts >= low) & (
            (reveal_counts < high) if b < n_bins - 1 else (reveal_counts <= high)
        )
        if in_bin.any():
            yield low, high, in_bin
