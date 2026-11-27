"""Partition algebra for the memoryless second-opinion mechanism.

A partition of the outcome space (all binary images) is identified with its set of revealed
pixels, carried as a boolean reveal mask: revealing more pixels refines the partition, so Π_b
refines Π_a iff every revealed pixel of Π_a is revealed in Π_b.

A turn's action has two parts, a branch and a set of sampled pixels. The branch decides how the
sampled pixels relate to the previous partition: 'repeat' reports the previous partition exactly,
'refine' adds the sampled pixels to it, and 'new' reports the sampled pixels as a whole new
partition. The refinement indicators always check actual set inclusion, whichever branch produced
the report.
"""

import torch

BRANCH_REPEAT, BRANCH_REFINE, BRANCH_NEW = 0, 1, 2
BRANCH_NAMES = ("repeat", "refine", "new")


def refines_masks(coarse: torch.Tensor, fine: torch.Tensor) -> torch.Tensor:
    """True where every revealed pixel of `coarse` is also revealed in `fine`. Broadcasts over
    leading dimensions; the last dimension is the pixel axis."""
    return ~(coarse & ~fine).any(dim=-1)


def apply_turn_outputs(
    branches: torch.Tensor,  # [..., k] long
    sampled: torch.Tensor,  # [..., k, N] bool: raw Bernoulli draws
    previous: torch.Tensor,  # [..., N] bool: the previous partition's mask
) -> torch.Tensor:
    """The reported masks [..., k, N] under each sample's branch."""
    previous = previous.unsqueeze(-2)
    reports = sampled | (previous & (branches == BRANCH_REFINE).unsqueeze(-1))
    return torch.where((branches == BRANCH_REPEAT).unsqueeze(-1), previous, reports)
