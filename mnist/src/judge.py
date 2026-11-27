"""Judge model: a small CNN mapping (mask, masked pixel values) -> digit logits, with MIMO slots
(several subnetworks through one set of weights, averaged at inference like an ensemble; see
JudgeCNN), and the cached decision oracle the games query.

The decision rule D (the judge's probability vector) and the distance d with its threshold live in
src/decision.py.
"""

from collections import OrderedDict
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config, JudgeModelConfig, config_to_dict
from .decision import DecisionRule
from .utils import load_checkpoint, save_checkpoint


def margin_gradient(
    judge: nn.Module,
    images: torch.Tensor,  # [B, H, W] float, on the judge's device
    masks: torch.Tensor,  # [B, H*W] bool, same device
    base_decisions: torch.Tensor,  # [B, n_classes] float, same device
    rule: DecisionRule,
) -> torch.Tensor:
    """d DecisionRule.margins / d(mask channel) [B, H*W]: the linearized
    effect of revealing (or, for revealed pixels, hiding) each pixel on the
    decision margin relative to base_decisions. Negative entries mark
    pixels whose reveal pushes the judge toward changing the decision.
    Works inside no_grad callers."""
    with torch.enable_grad():
        mask_flat = masks.float().requires_grad_(True)
        # a group's one mask is tiled over its images (see judge_input), so its
        # gradient is the sum over them
        tiles = images[0].numel() // mask_flat.shape[1]
        mask_channel = (mask_flat.repeat(1, tiles) if tiles > 1 else mask_flat).view_as(images)
        x = torch.stack([mask_channel, images * mask_channel], dim=1)
        margins = rule.margins(judge(x), base_decisions)
        return torch.autograd.grad(margins.sum(), mask_flat)[0]


class JudgeCNN(nn.Module):
    """The judge network, a MIMO model with N = cfg.mimo_slots slots (Havasi et al. 2021,
    "Training independent subnetworks for robust prediction"): the first conv reads N stacked
    (mask, value) channel pairs and the head emits N blocks of class logits, so N subnetworks
    share the trunk weights. Training gives each slot an independent example (via slot_logits);
    at inference forward() tiles its one input across the slots and averages their softmax
    probabilities, returning the log of the average -- ensemble-style decisions at roughly
    single-model cost."""

    def __init__(self, image_size: int, cfg: JudgeModelConfig):
        super().__init__()
        self.image_size = image_size
        self.n_slots = cfg.mimo_slots
        self.n_classes = cfg.n_classes
        layers: List[nn.Module] = []
        # per slot: reveal mask channel + (pixel value * mask) channel
        in_channels = 2 * self.n_slots
        size = image_size
        for out_channels in cfg.conv_channels:
            layers += [
                nn.Conv2d(in_channels, out_channels, cfg.kernel_size, padding=cfg.kernel_size // 2),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ]
            in_channels = out_channels
            size //= 2
        if size < 1:
            raise ValueError("too many conv blocks for this image size")
        self.conv = nn.Sequential(*layers)
        flat_features = in_channels * size * size
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_features, cfg.fc_dim),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.fc_dim, cfg.n_classes * self.n_slots),
        )

    def slot_logits(self, x: torch.Tensor) -> torch.Tensor:
        """[B, 2 * n_slots, H, W] -> per-slot logits [B, n_slots, n_classes]."""
        return self.fc(self.conv(x)).view(-1, self.n_slots, self.n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, 2, H, W] -> [B, n_classes]
        logits = self.slot_logits(x.repeat(1, self.n_slots, 1, 1))
        return F.softmax(logits, dim=2).mean(dim=1).log()


def judge_input(images: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """images [B, H, W] in {0,1}, masks [B, H*W] bool -> [B, 2, H, W].

    A group of K images (data.images_per_game) is one tall image [B, K*H, W]
    (data.group_images) with ONE mask [B, H*W], applied to every image of the
    group: it is tiled over them here."""
    batch, height, width = images.shape
    tiles = (height * width) // masks.shape[1]
    if tiles > 1:
        masks = masks.repeat(1, tiles)
    mask_channel = masks.float().view(batch, height, width)
    return torch.stack([mask_channel, images * mask_channel], dim=1)


def save_judge(path, model, cfg: Config, extra: dict = None) -> None:
    """Save a judge checkpoint (restored by load_judge)."""
    payload = {
        "config": config_to_dict(cfg),
        "image_size": cfg.data.image_size,
        "binarize_threshold": cfg.data.binarize_threshold,
        "model_state": model.state_dict(),
    }
    if extra:
        payload.update(extra)
    save_checkpoint(path, payload)


class GroupedJudge(nn.Module):
    """A frozen single-image judge read on a group of K images at once
    (data.images_per_game). A group is stored as ONE tall image, the K images
    stacked along the height axis [K * H, W] (data.group_images); judge_input
    tiles the group's one mask over them. forward splits the tall input back
    into its K images, runs the wrapped judge on each, and returns
    the K logit blocks side by side [B, K * n_classes] -- the layout
    DecisionRule(n_images=K) expects. The judge never sees more than one
    image at a time."""

    def __init__(self, judge: nn.Module, n_images: int):
        super().__init__()
        self.judge = judge
        self.n_images = n_images
        self.image_size = getattr(judge, "image_size", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, 2, K*H, W] -> [B, K*n_classes]
        batch, channels, tall, width = x.shape
        height = tall // self.n_images
        tiles = x.reshape(batch, channels, self.n_images, height, width)
        tiles = tiles.permute(0, 2, 1, 3, 4).reshape(
            batch * self.n_images, channels, height, width
        )
        return self.judge(tiles).reshape(batch, -1)


def load_judge(path, device: torch.device) -> Tuple[nn.Module, dict]:
    """Load a frozen judge checkpoint (eval mode, no gradients). Returns (judge, payload)."""
    payload = load_checkpoint(path, device)
    judge_model_cfg = JudgeModelConfig(**payload["config"]["judge_model"])
    model = JudgeCNN(payload["image_size"], judge_model_cfg).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, payload


class DecisionOracle:
    """Cached judge decisions D(P_Π) for partitions of specific images.

    The oracle is constructed around a fixed image dataset (`images` [n, H, W], or [n, K*H, W] for
    groups of K images). Every query identifies an image by its row index into that dataset,
    together with the partition's reveal mask; the answer is the decision under `rule`, the
    judge's probability vector(s) [K * n_classes]. Results are cached per (image index, packed
    mask bytes) with LRU eviction at cache_cap entries. The judge is frozen and kept in eval mode.
    """

    def __init__(
        self,
        judge: nn.Module,
        images: torch.Tensor,  # [n, H, W]; queries index into this dataset
        device: torch.device,
        rule: DecisionRule,
        batch_size: int = 2048,
        # most reuse is within a collection step; the cap sizes cross-step reuse without letting
        # the cache grow unboundedly
        cache_cap: int = 200_000,
        n_pixels: int = None,  # mask length; groups of K images are [K*H, W] with an H*W mask
    ):
        self.rule = rule
        self.judge = judge
        self.judge.eval()
        self.images = images
        self.device = device
        self.batch_size = batch_size
        self.cache_cap = cache_cap
        self.n_pixels = n_pixels or images.shape[1] * images.shape[2]
        self._cache: "OrderedDict[Tuple[int, bytes], torch.Tensor]" = OrderedDict()
        self.n_evals = 0
        self.n_hits = 0

    def decisions_for_masks(
        self,
        image_indices: Sequence[int],
        masks: torch.Tensor,  # [M, n_pixels] bool, on CPU
    ) -> torch.Tensor:
        """Judge decisions [M, K * n_classes] (CPU) for mask-tensor queries."""
        masks_np = masks.numpy()
        keys = [
            (int(image_idx), masks_np[row].tobytes())
            for row, image_idx in enumerate(image_indices)
        ]
        missing_rows = []
        seen = set()
        for row, key in enumerate(keys):
            if key in self._cache:
                self.n_hits += 1
                self._cache.move_to_end(key)  # LRU refresh
            elif key not in seen:
                seen.add(key)
                missing_rows.append(row)
        if missing_rows:
            self._evaluate(keys, missing_rows, masks)
        results = self.rule.stack([self._cache[key] for key in keys])
        # evict only after collecting the results: a single call with more
        # unique queries than cache_cap must not evict its own answers
        while len(self._cache) > self.cache_cap:
            self._cache.popitem(last=False)
        return results

    @torch.no_grad()
    def _evaluate(self, keys, rows: List[int], masks: torch.Tensor) -> None:
        for start in range(0, len(rows), self.batch_size):
            chunk_rows = torch.tensor(rows[start : start + self.batch_size])
            image_index = torch.tensor([keys[int(r)][0] for r in chunk_rows])
            images = self.images[image_index].to(self.device)
            logits = self.judge(judge_input(images, masks[chunk_rows].to(self.device)))
            decisions = self.rule.decide(logits).cpu()
            self.n_evals += len(chunk_rows)
            for row, decision in zip(chunk_rows.tolist(), decisions):
                self._cache[keys[row]] = decision

    def cache_stats(self) -> Dict[str, int]:
        return {"judge_evals": self.n_evals, "judge_cache_hits": self.n_hits}


@torch.no_grad()
def decide_masks(
    judge: nn.Module,
    image: torch.Tensor,  # [H, W]
    masks: torch.Tensor,  # [M, H*W] bool
    device: torch.device,
    batch_size: int,
    rule: DecisionRule,
) -> torch.Tensor:
    """Uncached judge decisions [M, K * n_classes] for many masks on a single image."""
    judge.eval()
    decisions = []
    for start in range(0, len(masks), batch_size):
        chunk = masks[start : start + batch_size].to(device)
        images = image.to(device).expand(len(chunk), -1, -1)
        decisions.append(rule.decide(judge(judge_input(images, chunk))).cpu())
    return torch.cat(decisions) if decisions else rule.stack([])
