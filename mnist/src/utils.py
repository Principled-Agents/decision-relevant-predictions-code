"""Run directories, logging, metrics, seeding, checkpoints."""

import json
import logging
import random
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .config import Config, config_to_dict, dump_config

LOGGER_NAME = "src"


def resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def artifacts_root(cfg: Config) -> Path:
    return Path(cfg.paths.artifacts_root).expanduser()


def git_info() -> dict:
    """Branch, commit, and dirty status of the source tree this process runs
    from (best effort: fields are None when git or the repo is unavailable)."""
    import subprocess

    source_dir = Path(__file__).resolve().parent

    def run_git(*args):
        try:
            result = subprocess.run(
                ["git", "-C", str(source_dir), *args],
                capture_output=True, text=True, timeout=10,
            )
            return result.stdout.strip() if result.returncode == 0 else None
        except Exception:
            return None

    status = run_git("status", "--porcelain")
    return {
        "branch": run_git("rev-parse", "--abbrev-ref", "HEAD"),
        "commit": run_git("rev-parse", "HEAD"),
        "dirty": bool(status) if status is not None else None,
    }


def write_git_info(out_dir: Path) -> dict:
    """Record the code version in <out_dir>/git_info.json; returns the info. Called for every
    experiment output directory (training runs via new_run_dir, eval directories by evaluate)."""
    info = git_info()
    with open(Path(out_dir) / "git_info.json", "w") as f:
        json.dump(info, f, indent=1)
    return info


def new_run_dir(cfg: Config, kind: str) -> Path:
    """Create runs/<name>/ under the artifacts root with standard subdirs."""
    root = artifacts_root(cfg) / "runs"
    name = cfg.paths.run_name or f"{time.strftime('%Y%m%d_%H%M%S')}_{kind}"
    run_dir = root / name
    suffix = 1
    while run_dir.exists():
        suffix += 1
        run_dir = root / f"{name}_{suffix}"
    for sub in ("checkpoints", "metrics", "logs"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    dump_config(cfg, run_dir / "config.yaml")
    write_git_info(run_dir)
    return run_dir


def setup_logging(run_dir: Path) -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    fh = logging.FileHandler(run_dir / "logs" / "run.log")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(fh)
    logger.propagate = False
    info = git_info()
    logger.info(
        "code version: branch=%s commit=%s dirty=%s",
        info["branch"], info["commit"], info["dirty"],
    )
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger(LOGGER_NAME)


def init_wandb(cfg: Config, run_dir: Path):
    """Start the W&B run mirroring a training run's metrics (cfg.wandb). The API key comes from
    the usual W&B sources (WANDB_API_KEY or `wandb login`). Records are plotted against their own
    `step` field."""
    import wandb  # only needed with wandb.enabled

    run = wandb.init(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity or None,
        group=cfg.wandb.group or None,
        name=run_dir.name,
        dir=str(run_dir),
        config={**config_to_dict(cfg), "git": git_info()},
    )
    run.define_metric("step")
    run.define_metric("*", step_metric="step")
    return run


class MetricsLogger:
    """Appends one JSON object per call to metrics/<name>.jsonl, and mirrors
    the numeric fields to Weights & Biases when cfg.wandb.enabled."""

    def __init__(self, run_dir: Path, name: str = "metrics", cfg: Optional[Config] = None):
        self.path = Path(run_dir) / "metrics" / f"{name}.jsonl"
        self._fh = open(self.path, "a", buffering=1)
        self._wandb_run = None
        if cfg is not None and cfg.wandb.enabled:
            self._wandb_run = init_wandb(cfg, Path(run_dir))

    def log(self, step: int, metrics: dict) -> None:
        rec = {"step": step, "time": time.time()}
        for k, v in metrics.items():
            if isinstance(v, (np.floating, np.integer)):
                v = v.item()
            elif isinstance(v, torch.Tensor):
                v = v.item()
            rec[k] = v
        self._fh.write(json.dumps(rec) + "\n")
        if self._wandb_run is not None:
            self._wandb_run.log({
                k: v for k, v in rec.items()
                if k != "time" and isinstance(v, (int, float))
            })

    def close(self) -> None:
        self._fh.close()
        if self._wandb_run is not None:
            self._wandb_run.finish()
            self._wandb_run = None


def format_metrics(metrics: dict, max_items: int = 12) -> str:
    parts = []
    for k, v in list(metrics.items())[:max_items]:
        if isinstance(v, float):
            parts.append(f"{k}={v:.4g}")
        else:
            parts.append(f"{k}={v}")
    return " ".join(parts)


def save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)  # replace, not rename: rename refuses an existing target on Windows


def load_checkpoint(path, device) -> dict:
    return torch.load(Path(path).expanduser(), map_location=device, weights_only=False)


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def lap(self) -> float:
        now = time.time()
        dt = now - self.t0
        self.t0 = now
        return dt
