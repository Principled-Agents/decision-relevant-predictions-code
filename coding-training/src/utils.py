"""Run directories, logging, seeding, git info, jsonl records."""

import json
import logging
import random
import subprocess
import time
from pathlib import Path
from typing import Optional

from .config import PROJECT_ROOT, Config, dump_config, resolve_path

LOGGER_NAME = "drp"


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed % (2**32))
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def artifacts_root(cfg: Config) -> Path:
    return resolve_path(cfg.paths.artifacts_root)


def _git(root: Path, *args) -> Optional[str]:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, timeout=10
        )
    except Exception:
        return None
    return result.stdout if result.returncode == 0 else None


def git_info(root: Optional[Path] = None) -> dict:
    """What code a run used: branch, commit, dirty flag, and untracked files of the source tree; branch, commit
    and dirty flag None when it is not a git checkout."""
    root = root or PROJECT_ROOT
    commit = _git(root, "rev-parse", "HEAD")
    if commit is None:
        return {"branch": None, "commit": None, "dirty": None}
    status = _git(root, "status", "--porcelain") or ""
    branch = (_git(root, "rev-parse", "--abbrev-ref", "HEAD") or "").strip()
    return {
        "branch": branch or None,
        "commit": commit.strip(),
        "dirty": bool(status.strip()),
        "untracked": [line[3:] for line in status.splitlines() if line.startswith("??")],
    }


def git_patch(root: Optional[Path] = None) -> Optional[str]:
    """Uncommitted changes to tracked files (`git diff HEAD`); None when clean or not a git checkout."""
    return _git(root or PROJECT_ROOT, "diff", "HEAD") or None


def make_run_dir(cfg: Config, kind: str) -> Path:
    name = cfg.paths.run_name or f"{time.strftime('%Y%m%d_%H%M%S')}_{kind}"
    run_dir = artifacts_root(cfg) / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, run_dir / "config.yaml")
    with open(run_dir / "git_info.json", "w") as f:
        json.dump(git_info(), f, indent=2)
    patch = git_patch()
    if patch:  # commit + patch reproduces a dirty tree exactly (untracked files aside)
        (run_dir / "git_diff.patch").write_text(patch)
    return run_dir


def setup_logging(run_dir: Optional[Path] = None, level=logging.INFO) -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    logger.addHandler(console)
    if run_dir is not None:
        (run_dir / "logs").mkdir(exist_ok=True)
        fh = logging.FileHandler(run_dir / "logs" / "run.log")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.info("git %s", json.dumps(git_info()))
    logger.propagate = False
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger(LOGGER_NAME)


class JsonlWriter:
    """Appends records to a jsonl file, opened on the first write (so a writer
    that writes nothing leaves no empty file behind)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._f = None

    def write(self, record: dict) -> None:
        if self._f is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._f = open(self.path, "a")
        self._f.write(json.dumps(record, default=str) + "\n")
        self._f.flush()

    def close(self) -> None:
        if self._f is not None:
            self._f.close()
            self._f = None


def read_jsonl(path: Path):
    """The records of a jsonl file (gzipped when its name ends in .gz)."""
    import gzip

    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)
