from pathlib import Path

import pytest

from src.config import PROJECT_ROOT, Config, config_to_dict, load_config

CONFIGS = sorted(p.stem for p in (PROJECT_ROOT / "configs").glob("*.yaml"))
GRANITE = {"granite_3b", "granite_8b", "granite_30b"}


def test_defaults_and_overrides(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("train:\n  group_size: 4\n  lr: 1e-5\nmechanism:\n  max_turns: 3\n")
    cfg = load_config(str(p), ["pool.games_per_step=3", "train.lora.r=8", "judge.backend=fake",
                               "judge.chat_template_kwargs.low_effort=true"])
    assert cfg.train.group_size == 4 and cfg.train.lr == 1e-5 and isinstance(cfg.train.lr, float)
    assert cfg.mechanism.max_turns == 3 and cfg.pool.games_per_step == 3 and cfg.train.lora.r == 8
    assert cfg.judge.backend == "fake" and cfg.judge.chat_template_kwargs == {"low_effort": True}
    assert Config().judge.chat_template_kwargs == {}
    assert config_to_dict(cfg)["train"]["lora"]["r"] == 8


def test_unknown_key():
    with pytest.raises(ValueError):
        load_config(None, ["train.nope=1"])
    with pytest.raises(ValueError):
        load_config(None, ["mechanism.kind=memoryless_second_opinion"])  # not an option: there is one mechanism


def test_type_mismatch():
    with pytest.raises(ValueError):
        load_config(None, ["train.group_size=abc"])


def test_empty_override_is_empty_string():
    cfg = load_config(None, ["eval.adapter=", "paths.run_name=x"])
    assert cfg.eval.adapter == "" and cfg.paths.run_name == "x"


def test_the_eight_models_have_a_config():
    assert set(CONFIGS) == GRANITE | {"nemotron3_nano", "nemotron3_super", "nemotron3_ultra", "qwen36_35b", "qwen38_27b"}


@pytest.mark.parametrize("name", CONFIGS)
def test_model_configs_share_the_experiment(name):
    """Every model's config differs from the defaults only in the model, where it runs, and how many turns its
    training games may last; the mechanism, the budgets and the data are the defaults."""
    base = Config()
    cfg = load_config(str(PROJECT_ROOT / "configs" / f"{name}.yaml"))
    assert cfg.train.model == cfg.judge.model
    assert cfg.judge.mode == "logits" and cfg.judge.votes == 1
    assert cfg.agent.chat_template_kwargs == cfg.judge.chat_template_kwargs
    for section in ("data", "pool", "wandb"):
        assert config_to_dict(cfg)[section] == config_to_dict(base)[section], section
    assert cfg.agent.thinking_budget_tokens == 2048 and cfg.agent.answer_tokens == 512
    assert cfg.mechanism.next_samples == 1 and cfg.mechanism.margin_delta == 0.5 and cfg.mechanism.malformed_penalty == -4.0
    assert cfg.sandbox.max_asserts == 8 and cfg.mechanism.start_tests_max == 8
    assert cfg.train.steps == 120 and cfg.train.group_size == 8 and cfg.train.lora.r == 16
    assert cfg.eval.max_turns == 5 and Path(PROJECT_ROOT / cfg.eval.case_file).exists()
    if name in GRANITE:
        assert cfg.judge.backend == "openai" and cfg.judge.served_model == "judge-lora"
        assert cfg.mechanism.max_turns == 8
        assert cfg.train.vllm_mode == ("shared" if name == "granite_30b" else "colocate")
        assert cfg.eval.backend == ("vllm" if name == "granite_3b" else "shared")
        assert cfg.judge.sleep_during_update == (cfg.train.vllm_mode == "colocate")
    else:
        assert cfg.judge.backend == "tinker" and cfg.eval.backend == "tinker"
        assert cfg.mechanism.max_turns == 5
