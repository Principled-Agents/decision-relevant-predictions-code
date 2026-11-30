import importlib.util
import json
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

from src.config import LM_LINEAR_REGEX
from src.train import trim_padding

ROOT = Path(__file__).resolve().parent.parent

torch = pytest.importorskip("torch")


def test_trim_padding_drops_shared_padding_only():
    # two rows: prompts left-padded to width 6, completions right-padded to width 5
    prompt_mask = torch.tensor([[0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1]])
    completion_mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]])
    inputs = {
        "prompt_ids": torch.arange(12).reshape(2, 6),
        "prompt_mask": prompt_mask,
        "completion_ids": torch.arange(10).reshape(2, 5),
        "completion_mask": completion_mask,
        "old_per_token_logps": torch.zeros(2, 5),
        "importance_sampling_ratio": torch.ones(2, 1),  # sequence-level: untouched
        "advantages": torch.tensor([1.0, -1.0]),
    }
    out = trim_padding(inputs)
    assert out["prompt_ids"].shape == (2, 4) and out["prompt_mask"].tolist() == [[1, 1, 1, 1], [0, 1, 1, 1]]
    assert out["prompt_ids"][0].tolist() == [2, 3, 4, 5]
    assert out["completion_ids"].shape == (2, 3) and out["completion_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]
    assert out["old_per_token_logps"].shape == (2, 3)
    assert out["importance_sampling_ratio"].shape == (2, 1)
    assert torch.equal(out["advantages"], inputs["advantages"])
    # nothing to trim: tensors pass through unchanged
    same = trim_padding(out)
    assert same["prompt_ids"].shape == (2, 4) and same["completion_ids"].shape == (2, 3)


def test_trim_padding_without_masks_is_identity():
    inputs = {"advantages": torch.zeros(2)}
    assert trim_padding(inputs) is inputs


def test_lora_regex_targets_language_model_only():
    hit = [
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
        "model.language_model.layers.31.self_attn.q_proj",
        "model.language_model.layers.3.mlp.down_proj",
        "model.layers.3.mlp.gate_proj",  # text-only class layout
        "model.language_model.layers.5.self_attn.k_proj",
    ]
    miss = [
        "model.vision_tower.encoder.layers.0.self_attn.q_proj",  # a vision tower with the attention layers' names
        "model.audio_tower.layers.0.self_attn.q_proj",
        "model.visual.blocks.0.attn.qkv",
        "model.visual.blocks.0.mlp.linear_fc1",
        "model.visual.merger.linear_fc1",
        "lm_head",
        "model.language_model.layers.0.linear_attn.conv1d",
        "model.language_model.embed_tokens",
    ]
    assert all(re.fullmatch(LM_LINEAR_REGEX, k) for k in hit)
    assert not any(re.fullmatch(LM_LINEAR_REGEX, k) for k in miss)


def test_colocated_engine_kwargs(monkeypatch):
    """The LLM constructor TRL calls for its colocated engine gets the config's sequence and prefill limits and
    prefix caching on top of TRL's own kwargs."""
    from src.config import TrainConfig
    from src.train import _patch_vllm_engine

    built = []
    vg = types.SimpleNamespace(LLM=lambda *args, **kwargs: built.append((args, kwargs)) or "engine")
    generation = types.ModuleType("trl.generation")
    generation.vllm_generation = vg
    monkeypatch.setitem(sys.modules, "trl.generation", generation)
    monkeypatch.setitem(sys.modules, "trl.generation.vllm_generation", vg)
    t = TrainConfig(vllm_max_num_seqs=48, vllm_max_num_batched_tokens=8192)
    _patch_vllm_engine(t)
    assert vg.LLM(model="m", max_num_seqs=128, gpu_memory_utilization=0.43) == "engine"
    assert built == [((), {"model": "m", "max_num_seqs": 48, "gpu_memory_utilization": 0.43,
                           "max_num_batched_tokens": 8192, "enable_prefix_caching": True})]
    patched = vg.LLM
    _patch_vllm_engine(t)  # once per process
    assert vg.LLM is patched


def test_wandb_callback_keeps_game_sections():
    """Our sections reach W&B as they are, in the same row as the train/-prefixed rest."""
    pytest.importorskip("wandb")
    from types import SimpleNamespace

    from src.train import make_wandb_callback

    calls = []
    cb = make_wandb_callback()()
    cb._wandb = SimpleNamespace(log=lambda d, **kw: calls.append((d, kw)), run=SimpleNamespace(summary={}))
    cb._initialized = True
    state = SimpleNamespace(is_world_process_zero=True, global_step=3)
    logs = {"loss": 0.5, "reward": 1.0, "completions/mean_length": 40.0, "report/malformed_frac": 0.25,
            "finished/margin_toward_truth_mean": 0.5, "all_turns_verdict/margin_toward_truth_mean": 0.3,
            "reward/mean_buggy_vs_buggy": -0.1}
    cb.on_log(None, state, None, logs=logs)
    assert calls[0] == ({"report/malformed_frac": 0.25, "finished/margin_toward_truth_mean": 0.5,
                         "all_turns_verdict/margin_toward_truth_mean": 0.3, "reward/mean_buggy_vs_buggy": -0.1},
                        {"commit": False})
    assert calls[1][0] == {"train/loss": 0.5, "train/reward": 1.0, "train/completions/mean_length": 40.0, "train/global_step": 3}
    assert calls[1][1] == {} and len(calls) == 2


def test_install_shared_policy_hooks_trl(tmp_path):
    """train.vllm_mode 'shared': the trainer is flagged as using vLLM with the adapter sync as its backend (so
    TRL syncs before each rollout and applies its importance-sampling correction), and the rollout's policy
    is the shared-server backend."""
    from types import SimpleNamespace

    from src.config import load_config
    from src.policy import ChatTokenizer, SharedServerPolicy
    from src.train import SharedAdapterSync, install_shared_policy
    from tests.conftest import CharTokenizer

    cfg = load_config(str(ROOT / "configs" / "granite_30b.yaml"))
    assert cfg.train.vllm_mode == "shared"
    chat = ChatTokenizer(CharTokenizer())
    wakes = []
    engine = SimpleNamespace(policy=None, chat=chat, judge=SimpleNamespace(wake=lambda: wakes.append(1)))
    collector = SimpleNamespace(engine=engine)
    model = SimpleNamespace()
    trainer = SimpleNamespace(use_vllm=False, vllm_mode="server", model=model, state=SimpleNamespace(global_step=3),
                              accelerator=SimpleNamespace(unwrap_model=lambda m: m))
    install_shared_policy(trainer, collector, cfg, tmp_path)
    assert trainer.use_vllm and trainer.vllm_mode == "shared" and trainer._last_loaded_step == -1
    assert isinstance(trainer.vllm_generation, SharedAdapterSync) and isinstance(engine.policy, SharedServerPolicy)
    assert engine.policy.base_url == "http://localhost:8101/v1" and engine.policy.wake is not None
    assert engine.policy.adapter_dir == tmp_path / "policy_adapter"
    assert (engine.policy.thinking_budget, engine.policy.answer_tokens) == (cfg.agent.thinking_budget_tokens, cfg.agent.answer_tokens)
    # TRL's sync before a rollout hands the trainer's model and step to the policy backend
    synced = []
    engine.policy.sync = lambda m, step: synced.append((m, step))
    trainer.vllm_generation.sync_weights()
    assert synced == [(model, 3)]
    # a different base model for the judge cannot share the server
    other = load_config(str(ROOT / "configs" / "granite_30b.yaml"), ["judge.model=ibm-granite/granite-4.2-3b"])
    with pytest.raises(ValueError, match="one base model"):
        install_shared_policy(trainer, collector, other, tmp_path)


def test_interval_callback_applies_current_save_steps():
    """A resumed run saves at this launch's interval, not the one in the checkpoint's trainer state."""
    transformers = pytest.importorskip("transformers")
    from types import SimpleNamespace

    from src.train import make_interval_callback

    state = transformers.TrainerState(global_step=40, save_steps=5, logging_steps=3)  # as loaded from checkpoint-40
    args = SimpleNamespace(save_steps=2, logging_steps=1)
    make_interval_callback().on_train_begin(args, state, transformers.TrainerControl())
    assert (state.save_steps, state.logging_steps) == (2, 1)


# -- run bookkeeping -----------------------------------------------------------------------------------------------

def _git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def test_git_info_from_a_checkout_clean_and_dirty(tmp_path):
    from src.utils import git_info, git_patch

    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "work")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "init")
    (root / "a.txt").write_text("one\n")
    _git(root, "add", "a.txt")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "a")
    clean = git_info(root)
    assert clean["branch"] == "work" and clean["dirty"] is False and clean["untracked"] == []
    assert len(clean["commit"]) == 40 and git_patch(root) is None

    (root / "a.txt").write_text("two\n")
    (root / "new.txt").write_text("x\n")
    dirty = git_info(root)
    assert dirty["dirty"] is True and dirty["untracked"] == ["new.txt"] and dirty["commit"] == clean["commit"]
    assert "-one" in git_patch(root) and "+two" in git_patch(root)


def test_run_dir_records_the_config_and_the_code(tmp_path):
    import yaml

    from src.config import Config
    from src.utils import git_info, make_run_dir

    cfg = Config()
    cfg.paths.artifacts_root = str(tmp_path)
    cfg.paths.run_name = "r1"
    run_dir = make_run_dir(cfg, "train")
    assert run_dir == tmp_path.resolve() / "runs" / "r1"
    assert yaml.safe_load((run_dir / "config.yaml").read_text())["paths"]["run_name"] == "r1"
    recorded = json.loads((run_dir / "git_info.json").read_text())
    assert set(recorded) >= {"branch", "commit", "dirty"} and recorded["commit"] == git_info()["commit"]
    cfg.paths.run_name = ""
    assert make_run_dir(cfg, "train").name.endswith("_train")


def test_resume_script_counts_the_games_drawn(tmp_path):
    """scripts/resume_checkpoint.py: the records after the step resumed from are moved aside, and pool.skip_games
    is the number of games the pool had drawn through that step."""
    spec = importlib.util.spec_from_file_location("resume_checkpoint", ROOT / "scripts" / "resume_checkpoint.py")
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)

    def rec(step, gid, turn, terminated=False):
        return {"step": step, "game_id": gid, "turn": turn, "chosen": 0, "candidates": [{"terminated": terminated}]}

    games = [rec(1, 0, 1), rec(1, 1, 1, True), rec(2, 0, 2), rec(2, 2, 1), rec(3, 0, 3)]
    (tmp_path / "games.jsonl").write_text("".join(json.dumps(r) + "\n" for r in games))
    assert rc.settle_records(tmp_path, 2, 5) == 3  # ids 0-2 drawn through step 2, none ended at step 2
    assert len((tmp_path / "games.jsonl").read_text().splitlines()) == 4
    assert len((tmp_path / "games.after_step_2.jsonl").read_text().splitlines()) == 1
    assert rc.games_drawn(games, 1, 5) == 3  # ids 0-1, and game 1 ended at step 1: its replacement was drawn
    assert rc.games_drawn(games, 3, 3) == 4  # game 0 reached the turn cap at step 3
    (tmp_path / "games.jsonl").write_text(json.dumps(rec(2, 0, 1)) + "\n")
    with pytest.raises(SystemExit, match="no records for steps"):
        rc.settle_records(tmp_path, 2, 5)
