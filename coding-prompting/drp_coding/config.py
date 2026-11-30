"""An experiment's configuration (configs/*.yaml): the agent's model, the judge's model and
whether it sees the code, and how many games each split plays."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import yaml

from .llm import ModelConfig


@dataclass(frozen=True)
class Config:
    name: str  # the file's stem: runs go to runs/<name>/
    agent: ModelConfig
    judge: ModelConfig
    judge_sees_code: bool = False
    games: Dict[str, int] = field(default_factory=dict)  # split -> games per run
    only: Optional[str] = None  # play only the pairs on this list of data/run_order.json


def load_config(path) -> Config:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    judge = dict(raw["judge"])
    sees_code = bool(judge.pop("sees_code", False))
    return Config(path.stem, ModelConfig(**raw["agent"]), ModelConfig(**judge), sees_code, dict(raw.get("games") or {}),
                  raw.get("only"))
