"""Agent policy: a small UNet that reports a partition.

The policy sees the game state as an image with K + 1 channels: the K binarized images of the
game (K = data.images_per_game, stacked as channels; K = 1 for single-digit games) and the
previous partition Π_{i-1} as a 0/1 mask (the empty partition Π_0 is the zero mask). It outputs

  * a per-pixel logit map [H*W]: an independent Bernoulli draw over ALL pixels with
    p = sigmoid(logit), and
  * three branch logits over (repeat, refine, new), see mechanisms.BRANCH_*: 'repeat' reports
    Π_{i-1} exactly, 'refine' unions the drawn pixels with Π_{i-1} (a refinement by construction),
    and 'new' reports the drawn pixels as they are.

The report's log-probability is

    log pi = log softmax(branch logits)[branch]
           + the Bernoulli log-probs of the draw over the branch's region
             (the complement of Π_{i-1} for refine, every pixel for new, none for repeat),

which the Dr. GRPO update (grpo.py) recomputes exactly.

The explicit 'repeat' branch exists because reproducing the previous mask through the Bernoulli
map has probability ~exp(-E[#pixels drawn]), which would make termination (and the equilibrium
action of repeating) essentially undiscoverable by exploration.

Initial biases (agent_model.pixel_bias_init / branch_bias_init) make untrained policies start with
sparse masks and a non-negligible repeat rate.
"""

import math
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import AgentModelConfig
from .mechanisms import apply_turn_outputs

N_BRANCHES = 3  # repeat, refine, new


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    # GroupNorm rather than BatchNorm: no train/eval discrepancy, so sampling and the update see
    # the same function regardless of batch composition
    groups = math.gcd(8, out_channels)
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.GroupNorm(groups, out_channels),
        nn.GELU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.GroupNorm(groups, out_channels),
        nn.GELU(),
    )


class UNetPolicy(nn.Module):
    """Small UNet: encoder stages connected by stride-2 downsamples (the spatial size halves,
    rounding up), a mirrored decoder with skip connections, a 1x1-conv pixel head at full
    resolution, and a linear branch head on the mean-pooled bottleneck (plus a learned
    per-channel bottleneck bias)."""

    def __init__(self, image_size: int, cfg: AgentModelConfig, n_images: int = 1):
        super().__init__()
        self.image_size = image_size
        self.n_images = n_images  # K images per game, all read through ONE mask
        self.n_pixels = image_size * image_size
        self.cfg = cfg
        channels = list(cfg.channels)
        self.enc_blocks = nn.ModuleList([_conv_block(n_images + 1, channels[0])])
        self.downs = nn.ModuleList()
        for c_in, c_out in zip(channels[:-1], channels[1:]):
            self.downs.append(nn.Conv2d(c_in, c_out, 3, stride=2, padding=1))
            self.enc_blocks.append(_conv_block(c_out, c_out))
        self.ups = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        for c_in, c_out in zip(channels[::-1][:-1], channels[::-1][1:]):
            self.ups.append(nn.Conv2d(c_in, c_out, 3, padding=1))
            self.dec_blocks.append(_conv_block(2 * c_out, c_out))
        self.pixel_head = nn.Conv2d(channels[0], 1, 1)
        self.branch_head = nn.Linear(channels[-1], N_BRANCHES)
        self.bottleneck_bias = nn.Parameter(torch.zeros(channels[-1]))
        with torch.no_grad():
            self.pixel_head.bias.fill_(cfg.pixel_bias_init)
            self.branch_head.bias.copy_(torch.tensor(cfg.branch_bias_init, dtype=torch.float32))

    def _encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        skips = []
        h = self.enc_blocks[0](x)
        for down, block in zip(self.downs, self.enc_blocks[1:]):
            skips.append(h)
            h = block(down(h))
        return h, skips

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """x [B, K + 1, H, W] -> (pixel logits [B, H*W], branch logits [B, 3])."""
        h, skips = self._encode(x)
        h = h + self.bottleneck_bias.reshape(1, -1, 1, 1)
        branch_logits = self.branch_head(h.mean(dim=(2, 3)))
        for up, block, skip in zip(self.ups, self.dec_blocks, reversed(skips)):
            h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
            h = block(torch.cat([up(h), skip], dim=1))
        pixel_logits = self.pixel_head(h).reshape(len(x), self.n_pixels)
        return pixel_logits, branch_logits


def assemble_inputs(
    images_flat: torch.Tensor,  # [B, K * n_pixels] float: the K images of each game, one after another
    previous_masks: torch.Tensor,  # [B, n_pixels] bool: Π_{i-1}
    image_size: int,
    device,
) -> torch.Tensor:
    """Stack game states into the policy's input tensor [B, K + 1, H, W]."""
    x = torch.cat([
        images_flat.reshape(len(images_flat), -1, image_size * image_size),
        previous_masks.float().unsqueeze(1),
    ], dim=1)
    return x.reshape(len(x), -1, image_size, image_size).to(device)


@torch.no_grad()
def sample_reports(
    model: UNetPolicy,
    inputs: torch.Tensor,  # [B, K + 1, H, W]
    previous_masks: torch.Tensor,  # [B, n_pixels] bool: Π_{i-1}
    k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample k reports per state; returns (branches [B, k] long, reports [B, k, n_pixels] bool),
    on CPU. One forward pass serves all k samples of a state."""
    model.eval()
    pixel_logits, branch_logits = model(inputs)
    reveal_probs = torch.sigmoid(pixel_logits)  # [B, N]
    draws = torch.rand(len(inputs), k, reveal_probs.shape[1], device=inputs.device)
    sampled = draws < reveal_probs.unsqueeze(1)  # [B, k, N]
    branches = torch.multinomial(F.softmax(branch_logits, dim=1), k, replacement=True)  # [B, k]
    reports = apply_turn_outputs(branches, sampled, previous_masks.to(inputs.device))  # [B, k, N]
    return branches.cpu(), reports.cpu()
