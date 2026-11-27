"""Configuration dataclasses, YAML loading, and dot-path CLI overrides.

Every script takes `--config path.yaml` plus any number of `--set a.b.c=value` overrides (values
parsed as YAML, e.g. `--set agent_train.lr=1e-4`; numeric strings are coerced to the field's
declared type). Unknown keys and type mismatches in a config file are errors, to catch typos.

The defaults are the settings of the paper's experiments (28x28 MNIST, one image per game); the
configs in configs/ spell them out.
"""

import argparse
import copy
import dataclasses
from dataclasses import dataclass, field
from typing import List, Optional

import yaml


@dataclass
class PathsConfig:
    artifacts_root: str = "artifacts"  # MNIST download, run directories, checkpoints, metrics
    run_name: str = ""  # if empty, auto-named <timestamp>_<script kind>


@dataclass
class DataConfig:
    image_size: int = 28  # images are resized to image_size x image_size
    binarize_threshold: float = 0.5  # on [0,1] grayscale, after resizing
    # Images per game K. With K > 1 each game is played on a fixed group of K images
    # (data.group_images) and the agent, which sees all K, reports ONE partition for the whole
    # group: a single reveal mask over the image_size**2 pixel positions, applied to every image.
    # The frozen judge reads each image on its own through the mask; the decision is the K
    # probability vectors side by side, d is the SUM of the per-image TV distances, and the
    # threshold is decision.delta * sqrt(K) (see decision.py).
    images_per_game: int = 1


@dataclass
class SimplicityConfig:
    # S(n) = scale * sigmoid(-(n - offset) / temperature), n = number of revealed pixels
    temperature: float = 48.0
    offset: float = 84.0
    scale: float = 1.0


@dataclass
class JudgeModelConfig:
    conv_channels: List[int] = field(default_factory=lambda: [64, 128, 256])
    kernel_size: int = 3
    fc_dim: int = 256
    dropout: float = 0.0
    n_classes: int = 10
    # MIMO (Havasi et al. 2021): number of independent subnetworks routed through ONE model's
    # shared weights. The first conv reads mimo_slots (mask, value) channel pairs and the head
    # emits mimo_slots logit blocks; training feeds each slot an independent (image, mask,
    # label), inference feeds every slot the same input and averages the slots' softmax
    # probabilities -- ensemble-style decisions at roughly single-model cost.
    mimo_slots: int = 3


@dataclass
class DecisionConfig:
    # The decision D is the judge's probability vector, d the total variation distance; the
    # decision changed iff d >= delta (delta * sqrt(K) for groups of K images). See decision.py.
    delta: float = 0.25


@dataclass
class JudgeTrainConfig:
    epochs: int = 100
    batch_size: int = 256
    lr: float = 1e-3  # cosine decay from lr to lr * min_lr_frac over the run
    min_lr_frac: float = 0.02
    weight_decay: float = 0.0
    # Number k of revealed pixels in random training masks: ln k ~ Normal(ln mask_median,
    # mask_log_sigma), rounded and clamped to {min_revealed, ..., N}; with probability
    # mask_uniform_mix a draw is replaced by a uniform one, keeping coverage of the whole range
    # (empty and full masks included, both of which the mechanism queries).
    mask_median: float = 120.0
    mask_log_sigma: float = 0.8
    mask_uniform_mix: float = 0.2
    min_revealed: int = 0  # 0 lets the judge learn a prior for the empty mask
    # WHICH pixels a mask reveals: a mask_ink_frac share of the masks draws its pixels without
    # replacement with weight mask_ink_weight on ink pixels and 1 on blank ones
    # (data.sample_masks), so the reveal concentrates on the stroke the way agent partitions do;
    # the other masks are uniform over pixels.
    mask_ink_weight: float = 20.0
    mask_ink_frac: float = 0.5
    # MIMO only: probability that a training row feeds slot 0's example to every slot (the MIMO
    # paper's input repetition).
    mimo_input_repetition: float = 0.5
    # One-step gradient attack (adversarial training against refinements): for every training
    # row, the k unrevealed pixels whose reveal most reduces log p(label) -- by the gradient with
    # respect to the mask channel, with k log-uniform on [adv_pixels_min, adv_pixels_max] -- are
    # added to the mask, and adv_coef * cross_entropy(label) on the attacked mask joins the loss.
    adv_coef: float = 1.0
    adv_pixels_min: int = 4
    adv_pixels_max: int = 64
    log_every_steps: int = 50
    eval_every_steps: int = 200
    eval_batches: int = 20
    eval_bins: int = 8  # accuracy is reported binned by reveal count
    checkpoint_every_steps: int = 1000


@dataclass
class AgentModelConfig:
    # UNet policy (see agent.py). channels: one entry per resolution stage; each stage after the
    # first halves the spatial size (rounding up), and the last entry is the bottleneck width the
    # branch head reads.
    channels: List[int] = field(default_factory=lambda: [32, 64, 128, 256])
    # Initial bias of the per-pixel reveal logit: the untrained policy reveals each pixel with
    # probability sigmoid(pixel_bias_init).
    pixel_bias_init: float = -2.5
    # Initial biases of the branch head, ordered [repeat, refine, new]. A non-negligible initial
    # repeat rate matters: repeating is how games terminate.
    branch_bias_init: List[float] = field(default_factory=lambda: [-1.5, 0.0, 0.0])


@dataclass
class MechanismConfig:
    max_turns: int = 8  # forced-termination cap on the number of turns


@dataclass
class AgentTrainConfig:
    judge_checkpoint: str = ""  # required: a train_judge checkpoint (judge_final.pt)
    # Resume a previous train_agent run from one of its checkpoints (restores the model,
    # optimizer, step count and RNG states; training continues up to `steps`, which counts total
    # steps). Without an explicit --config, the checkpoint's stored config is adopted, with any
    # --set overrides applied on top.
    resume_checkpoint: str = ""
    steps: int = 800
    games_per_step: int = 64
    group_size: int = 32  # Dr. GRPO group size G (sampled reports per state)
    next_samples: int = 4  # sampled replies per report, for the penalty term
    # How the next_samples sampled replies' penalties combine into the report's penalty: 'mean'
    # (the Monte Carlo estimate of the expected reply) or 'max' (charged in full if any sampled
    # reply changes the decision).
    next_reply_aggregate: str = "mean"
    # The replies sampled for the report chosen to continue a game become that game's next
    # group (so next_samples must equal group_size); only their own replies are sampled anew.
    reuse_followups: bool = False
    lr: float = 5e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    branch_entropy_coef: float = 0.08  # entropy bonus on the branch distribution
    # Responses per backward chunk in the update (memory only; gradients are exact).
    micro_batch: int = 4096
    log_every_steps: int = 1
    checkpoint_every_steps: int = 25
    eval_games: int = 100  # games of the in-training eval (0 = off)
    eval_every_steps: int = 50  # after the dense early schedule (train_agent.eval_due)


@dataclass
class EvalConfig:
    checkpoint: str = ""  # train_agent checkpoint to evaluate
    n_images: int = 50  # the first n test images (or groups)
    samples_per_image: int = 8
    # R^S_δ check: a beam search for a decision-changing refinement, scored by the decision
    # margin (see src/flip_search.py). Each of flip_search_depth levels extends each beam state by
    # every single unrevealed pixel and by jumps that reveal the k most decision-changing pixels
    # by margin gradient, for k in flip_search_jump_sizes; the beam keeps flip_search_root_beam
    # states after the first level, halving per level down to flip_search_beam. 0 = no search
    # (the union closure of evaluate.rule_out_by_refinement still runs).
    flip_search_depth: int = 20
    flip_search_beam: int = 4
    flip_search_root_beam: int = 16
    flip_search_jump_sizes: List[int] = field(default_factory=lambda: [2, 4, 8, 16, 32])
    judge_batch: int = 1024
    out_suffix: str = ""  # appended to the output folder name, <run>/eval/<checkpoint stem><suffix>


@dataclass
class WandbConfig:
    # Mirror every metrics/metrics.jsonl record to Weights & Biases; the local files are written
    # either way.
    enabled: bool = False
    project: str = "drp-mnist"
    entity: str = ""  # empty: the API key's default entity
    group: str = ""


@dataclass
class Config:
    device: str = "cuda"  # 'cpu' | 'cuda' | 'cuda:N' | 'auto'
    seed: int = 0
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    simplicity: SimplicityConfig = field(default_factory=SimplicityConfig)
    judge_model: JudgeModelConfig = field(default_factory=JudgeModelConfig)
    judge_train: JudgeTrainConfig = field(default_factory=JudgeTrainConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    agent_model: AgentModelConfig = field(default_factory=AgentModelConfig)
    mechanism: MechanismConfig = field(default_factory=MechanismConfig)
    agent_train: AgentTrainConfig = field(default_factory=AgentTrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)


def _coerce_scalar(value, ftype, path: str):
    """Check/coerce a scalar config value against the field's declared type. YAML 1.1 parses
    '1e-4' as a string, so numeric strings are converted for numeric fields."""
    if ftype not in (int, float, bool, str):
        return value  # lists: used as-is
    if ftype is float:
        if isinstance(value, float):
            return value
        if isinstance(value, int) and not isinstance(value, bool):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value)
            except ValueError:
                pass
    elif ftype is int:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, str):
            try:
                return int(value)
            except ValueError:
                pass
    elif isinstance(value, ftype):  # bool, str: no coercion
        return value
    raise ValueError(f"config key '{path}' expects {ftype.__name__}, got {value!r}")


def _build(cls, d: Optional[dict], path: str = ""):
    """Build dataclass `cls` from dict `d`; unknown keys are errors."""
    if d is None:
        return cls()
    if not isinstance(d, dict):
        raise ValueError(f"config section '{path or cls.__name__}' must be a mapping")
    field_map = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(d) - set(field_map)
    if unknown:
        raise ValueError(f"unknown config key(s) in '{path or 'top level'}': {sorted(unknown)}")
    kwargs = {}
    for name, value in d.items():
        f = field_map[name]
        sub = f.default_factory() if f.default_factory is not dataclasses.MISSING else None
        key_path = f"{path}.{name}" if path else name
        if dataclasses.is_dataclass(sub):
            kwargs[name] = _build(type(sub), value, key_path)
        else:
            kwargs[name] = _coerce_scalar(value, f.type, key_path)
    return cls(**kwargs)


def load_stored_config(d: dict, overrides: List[str] = ()) -> Config:
    """The Config stored in a checkpoint or run directory (a config_to_dict dict), with CLI
    overrides applied on top."""
    d = copy.deepcopy(d)
    _apply_overrides(d, overrides)
    cfg = _build(Config, d)
    validate_config(cfg)
    return cfg


def _apply_overrides(d: dict, overrides: List[str]) -> None:
    for ov in overrides:
        if "=" not in ov:
            raise ValueError(f"--set expects key.path=value, got: {ov!r}")
        key, value = ov.split("=", 1)
        keys = key.strip().split(".")
        node = d
        for k in keys[:-1]:
            node = node.setdefault(k, {})
            if not isinstance(node, dict):
                raise ValueError(f"override path '{key}' conflicts with a scalar")
        node[keys[-1]] = yaml.safe_load(value)


def load_config(config_path: Optional[str], overrides: List[str]) -> Config:
    d: dict = {}
    if config_path:
        with open(config_path) as f:
            d = yaml.safe_load(f) or {}
    return load_stored_config(d, overrides)


def validate_config(cfg: Config) -> None:
    if cfg.data.images_per_game < 1:
        raise ValueError("data.images_per_game must be >= 1")
    if not 0.0 < cfg.decision.delta <= 1.0:
        raise ValueError("decision.delta must be in (0, 1]")
    if not cfg.agent_model.channels:
        raise ValueError("agent_model.channels must have at least one stage")
    if len(cfg.agent_model.branch_bias_init) != 3:
        raise ValueError("agent_model.branch_bias_init needs 3 entries (repeat, refine, new)")
    at = cfg.agent_train
    if at.group_size < 1 or at.next_samples < 1:
        raise ValueError("agent_train.group_size and next_samples must be >= 1")
    if at.next_reply_aggregate not in ("mean", "max"):
        raise ValueError("agent_train.next_reply_aggregate must be 'mean' or 'max'")
    if at.reuse_followups and at.next_samples != at.group_size:
        raise ValueError("agent_train.reuse_followups needs next_samples == group_size")
    jt = cfg.judge_train
    if not 0.0 <= jt.mimo_input_repetition <= 1.0:
        raise ValueError("judge_train.mimo_input_repetition must be in [0, 1]")
    if jt.adv_coef < 0.0:
        raise ValueError("judge_train.adv_coef must be >= 0")
    if not 1 <= jt.adv_pixels_min <= jt.adv_pixels_max:
        raise ValueError("judge_train.adv_pixels_min/max must satisfy 1 <= min <= max")
    if not 0.0 <= jt.min_lr_frac <= 1.0:
        raise ValueError("judge_train.min_lr_frac must be in [0, 1]")


def config_to_dict(cfg: Config) -> dict:
    return dataclasses.asdict(cfg)


def dump_config(cfg: Config, path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(config_to_dict(cfg), f, sort_keys=False)


def standard_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", type=str, default=None, help="YAML config path")
    p.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="KEY.PATH=VALUE",
        help="override a config value (repeatable)",
    )
    return p
