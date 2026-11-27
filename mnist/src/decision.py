"""The principal's decision rule D and the distance d with threshold δ.

The mechanism only ever reads the judge through the predicate d(D(P_Π), D(P_Π')) ≥ δ, "the
decision changed". This module owns that predicate.

D is the judge's probability vector over the digits (a softmax over the judge's output), and d is
the total variation distance TV(p, q) = ½ Σ_a |p_a - q_a|. For a game over a group of K images
sharing one mask (data.images_per_game = K), a decision is the K probability vectors side by side
[..., K * n_classes], d is the SUM of the per-image TV distances, and the decision changed iff
d ≥ δ √K.

The decision MARGIN (DecisionRule.margins) is the differentiable objective of the evaluation's flip
search: threshold - d(p, p_base), positive while the decision is unchanged and negative once it
has changed.
"""

import math
from typing import List, Sequence

import torch
import torch.nn.functional as F


class DecisionRule:
    """How logits become decisions (decide), when two decisions count as different (changed), and
    the differentiable margin behind that predicate (margins). n_classes is the judge's class
    count; n_images is K."""

    def __init__(self, delta: float = 0.25, n_classes: int = 10, n_images: int = 1):
        if not 0.0 < delta <= 1.0:
            raise ValueError("decision.delta must be in (0, 1]")
        if n_images < 1:
            raise ValueError("n_images must be >= 1")
        self.delta = float(delta)
        self.n_classes = int(n_classes)
        self.n_images = int(n_images)
        self.threshold = self.delta * math.sqrt(self.n_images)

    @classmethod
    def from_config(cls, decision_cfg, n_classes: int = 10, n_images: int = 1) -> "DecisionRule":
        return cls(decision_cfg.delta, n_classes, n_images)

    def describe(self) -> str:
        if self.n_images > 1:
            return (
                f"total variation distance between judge probability vectors, summed over "
                f"{self.n_images} images, threshold={self.threshold:g} "
                f"(delta={self.delta:g} * sqrt({self.n_images}))"
            )
        return f"total variation distance between judge probability vectors, delta={self.delta:g}"

    # ---- decisions -----------------------------------------------------

    def decide(self, logits: torch.Tensor) -> torch.Tensor:
        """Judge logits [B, K * n_classes] -> probabilities of the same shape: one softmax per
        image."""
        if self.n_images == 1:
            return F.softmax(logits, dim=1)
        per_image = logits.view(len(logits), self.n_images, -1)
        return F.softmax(per_image, dim=2).reshape(len(logits), -1)

    def per_image(self, decision) -> torch.Tensor:
        """A decision [..., K * n_classes] as [..., K, n_classes]."""
        decision = torch.as_tensor(decision)
        return decision.reshape(*decision.shape[:-1], self.n_images, -1)

    def image_distances(self, a, b) -> torch.Tensor:
        """Per-image TV distance [..., K]."""
        return 0.5 * (self.per_image(a) - self.per_image(b)).abs().sum(dim=-1)

    def distance(self, a, b) -> torch.Tensor:
        """d(a, b): the per-image TV distances summed over the group, broadcasting over leading
        dimensions."""
        return self.image_distances(a, b).sum(dim=-1)

    def changed(self, a, b) -> torch.Tensor:
        """d(a, b) >= threshold as a bool tensor, broadcasting over leading dimensions."""
        return self.distance(torch.as_tensor(a), torch.as_tensor(b)) >= self.threshold

    def margins(self, logits: torch.Tensor, base) -> torch.Tensor:
        """Signed margin [B] to the 'decision changed vs base' boundary: positive while unchanged,
        negative once changed. Differentiable in the logits."""
        return self.threshold - self.distance(self.decide(logits), base)

    # ---- conversions -----------------------------------------------------

    def label(self, decision):
        """The decision's argmax digit (one per image for a group), for records."""
        if self.n_images > 1:
            return self.labels(decision)
        return int(torch.as_tensor(decision).argmax())

    def labels(self, decision) -> List[int]:
        """The decision as one digit per image (a 1-element list for a single image)."""
        return [int(d) for d in self.per_image(decision).argmax(dim=-1)]

    def to_json(self, decision):
        return [float(p) for p in torch.as_tensor(decision)]

    def from_json(self, value):
        return torch.as_tensor(value, dtype=torch.float32)

    def stack(self, rows: Sequence) -> torch.Tensor:
        """Individual decisions -> one batched tensor [M, K * n_classes]."""
        if not len(rows):
            return torch.empty(0, self.n_images * self.n_classes)
        return torch.stack([torch.as_tensor(r, dtype=torch.float32) for r in rows])
