"""Dr. GRPO policy update.

Per atom (one state with a group of G sampled reports and scalar rewards):
    advantage_g = r_g - mean(r)            (no std normalization)
    loss_atom   = -(1 / (G * L_norm)) * sum_g advantage_g * log pi(report_g)
with L_norm = n_pixels + 1 a fixed constant (not a per-response length), as in Dr. GRPO. The total
loss is the mean of the atom losses.

log pi mirrors the sampler (agent.sample_reports) exactly: the branch log-softmax plus the
Bernoulli log-probs of the drawn pixels over the branch's region
(the complement of the previous partition for refine, every pixel for new, none for repeat).
Within that region the report equals the draw, so the report itself serves as the target.

An entropy bonus branch_entropy_coef * H(branch distribution) is added to the objective.
"""

from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from .agent import assemble_inputs
from .config import AgentTrainConfig
from .game import Atom
from .mechanisms import BRANCH_NEW, BRANCH_REFINE


def _chunk_log_probs_and_entropy(
    model, chunk: List[Atom], device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(log pi of every response in the chunk [n_atoms * G], branch entropy per atom [n_atoms],
    mean per-pixel Bernoulli entropy per atom [n_atoms], logged only). Responses are ordered
    atom-major."""
    n_atoms = len(chunk)
    G = chunk[0].branches.shape[0]
    images = torch.stack([atom.image_flat for atom in chunk])
    prev_cpu = torch.stack([atom.previous_mask for atom in chunk])
    inputs = assemble_inputs(images, prev_cpu, model.image_size, device)
    pixel_logits, branch_logits = model(inputs)  # [n_atoms, ...]

    atom_index = torch.arange(n_atoms, device=device).repeat_interleave(G)
    branches = torch.stack([atom.branches for atom in chunk]).reshape(-1).to(device)
    reports = torch.stack([atom.reports for atom in chunk]).reshape(n_atoms * G, -1).to(device)
    prev_masks = prev_cpu.to(device)

    branch_log_probs = F.log_softmax(branch_logits, dim=1)
    branch_term = branch_log_probs[atom_index, branches]
    branch_entropy = -(branch_log_probs.exp() * branch_log_probs).sum(dim=1)
    pixel_entropy = F.binary_cross_entropy_with_logits(
        pixel_logits, torch.sigmoid(pixel_logits), reduction="none"
    ).mean(dim=1)

    regions = torch.zeros_like(reports)
    refine_rows = branches == BRANCH_REFINE
    regions[refine_rows] = ~prev_masks[atom_index[refine_rows]]
    regions[branches == BRANCH_NEW] = True
    pixel_log_probs = -F.binary_cross_entropy_with_logits(
        pixel_logits[atom_index], reports.float(), reduction="none"
    )
    log_probs = branch_term + (pixel_log_probs * regions).sum(dim=1)
    return log_probs, branch_entropy, pixel_entropy


def drgrpo_update(
    model,
    optimizer: torch.optim.Optimizer,
    atoms: List[Atom],
    cfg: AgentTrainConfig,
    device: torch.device,
) -> Dict[str, float]:
    if not atoms:
        return {}
    # sampling runs in eval mode, so the training log-probabilities are computed under the same
    # function (GroupNorm behaves identically either way)
    model.eval()
    G = atoms[0].branches.shape[0]
    n_atoms = len(atoms)
    length_norm = model.n_pixels + 1

    advantages = [atom.rewards - atom.rewards.mean() for atom in atoms]
    n_nonzero_groups = sum(1 for a in advantages if bool((a.abs() > 1e-12).any()))

    optimizer.zero_grad()
    total_loss = total_branch_entropy = total_pixel_entropy = 0.0
    # chunk by whole atoms (a group shares its atom's forward pass); micro_batch counts
    # responses, floored at one atom per chunk. Gradients are exact regardless of chunking.
    atoms_per_chunk = max(1, cfg.micro_batch // G)
    for start in range(0, n_atoms, atoms_per_chunk):
        chunk = atoms[start : start + atoms_per_chunk]
        chunk_advantages = torch.cat(advantages[start : start + atoms_per_chunk]).to(device)
        log_probs, branch_entropy, pixel_entropy = _chunk_log_probs_and_entropy(model, chunk, device)
        chunk_loss = -(chunk_advantages * log_probs).sum() / (G * length_norm * n_atoms)
        chunk_loss = chunk_loss - cfg.branch_entropy_coef * branch_entropy.sum() / (
            length_norm * n_atoms
        )
        chunk_loss.backward()
        total_loss += float(chunk_loss.detach())
        total_branch_entropy += float(branch_entropy.detach().sum())
        total_pixel_entropy += float(pixel_entropy.detach().sum())

    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    optimizer.step()

    all_advantages = torch.cat(advantages)
    return {
        "loss": total_loss,
        "grad_norm": float(grad_norm),
        "n_atoms": n_atoms,
        "n_responses": n_atoms * G,
        "mean_abs_advantage": float(all_advantages.abs().mean()),
        "frac_nonzero_adv_groups": n_nonzero_groups / n_atoms,
        "mean_branch_entropy": total_branch_entropy / n_atoms,
        "mean_pixel_entropy": total_pixel_entropy / n_atoms,
    }
