"""Simplicity function S over partitions.

A partition is identified with its set of revealed pixels, and simplicity depends only on the
number n of revealed pixels:

    S(n) = scale * sigmoid(-(n - offset) / temperature)

The experiments use offset 84, temperature 48 and scale 1 on 28x28 images. Every strictly
decreasing S with range in [0, 1] elicits the same objects (the minimum-size decision-preserving
partitions); the choice of S only sets the size of the score gaps.
"""

import math
from typing import Callable

import torch

from .config import SimplicityConfig


def _sigmoid(x: float) -> float:
    # numerically stable: only ever exponentiate a non-positive number
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def make_simplicity_fn(cfg: SimplicityConfig) -> Callable[[int], float]:
    """S(n) for a single revealed-pixel count."""
    scale, offset, temperature = cfg.scale, cfg.offset, cfg.temperature

    def simplicity(n_revealed: int) -> float:
        return scale * _sigmoid(-(float(n_revealed) - offset) / temperature)

    return simplicity


def make_tensor_simplicity_fn(cfg: SimplicityConfig) -> Callable[[torch.Tensor], torch.Tensor]:
    """S applied elementwise to a tensor of revealed-pixel counts."""
    scale, offset, temperature = cfg.scale, cfg.offset, cfg.temperature
    return lambda sizes: scale * torch.sigmoid(-(sizes.float() - offset) / temperature)
