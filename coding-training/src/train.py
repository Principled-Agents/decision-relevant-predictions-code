"""Train the agent LoRA with TRL's GRPOTrainer on the memoryless second
opinion game.

    python -m src.train --config configs/granite_3b.yaml

TRL owns the model, the optimizer, generation (vLLM), weight sync,
checkpoints, and logging. The game lives in `rollout_func`
(rollout.TurnCollector.rollout): every training step it advances every game
in the pool by one turn, scores the candidates with the mechanism reward, and
returns them as GRPO groups. The dataset TRL iterates over is a placeholder
(one row per game slot per step); the real prompts are built in the rollout.

The judge is a separate server (see scripts/serve_judge.sh) reached through
an OpenAI-compatible endpoint, so it stays frozen while the policy trains.
With train.vllm_mode 'colocate' the policy is sampled from TRL's vLLM engine
inside the trainer process. With train.vllm_mode 'shared' the judge's server
also serves the policy, as a LoRA adapter the trainer reloads into it before
every rollout (SharedAdapterSync): two copies of the base model in all (the
trainer's and the server's) instead of three.

Resuming: --set train.resume_from=<run>/checkpoints/checkpoint-<n> and
--set pool.skip_games=<N> (scripts/resume_checkpoint.py prints both).
"""

import os
from pathlib import Path

from .config import Config, TrainConfig, parse_args
from .data import load_dataset
from .judge import make_judge
from .policy import ChatTokenizer
from .pool import GamePool
from .quality import ensure_quality
from .rollout import SECTIONS, TurnCollector, TurnEngine, make_reward_func
from .sandbox import Sandbox
from .simplicity import Simplicity
from .utils import JsonlWriter, get_logger, make_run_dir, set_seed, setup_logging


def make_judge_for(cfg: Config, run_dir: Path):
    """The judge with its own chat tokenizer when it renders prompts itself."""
    chat = None
    if cfg.judge.backend in ("openai", "tinker"):
        from transformers import AutoTokenizer

        chat = ChatTokenizer(AutoTokenizer.from_pretrained(cfg.judge.model),
                             chat_template_kwargs=cfg.judge.chat_template_kwargs)
    return make_judge(cfg.judge, run_dir / "judge_cache.jsonl", chat=chat, timeout_s=cfg.sandbox.timeout_s,
                      tinker_cfg=cfg.tinker)


def build_collector(cfg: Config, run_dir: Path, tokenizer, split: str = "train") -> TurnCollector:
    dataset = load_dataset(cfg.data)
    sandbox = Sandbox(cfg.sandbox)
    ensure_quality(cfg, dataset, sandbox)
    chat = ChatTokenizer(tokenizer, chat_template_kwargs=cfg.agent.chat_template_kwargs)
    judge = make_judge_for(cfg, run_dir)
    simplicity = Simplicity(cfg.sandbox.max_asserts)
    engine = TurnEngine(cfg, dataset, chat, sandbox, judge, simplicity, policy=None)
    pool = GamePool(dataset, split, cfg, seed=cfg.seed, skip_games=cfg.pool.skip_games,
                    candidate_pool=engine.candidate_pool)
    records = JsonlWriter(run_dir / "games.jsonl")
    get_logger().info("pool: %d cases in split %s%s", pool.n_cases, split,
                      f" ({pool.skipped_games} draws skipped for the resumed run)" if pool.skipped_games else "")
    return TurnCollector(cfg, engine, pool, records, seed=cfg.seed)


def judge_healthcheck(collector: TurnCollector) -> None:
    """One cheap judge call before the model loads, to fail fast if the
    judge server is down; also records D for the starting set of game 0."""
    state = collector.pool.games[0]
    outcomes = collector.engine.run_partitions([(state, state.previous)])[0]
    d = collector.engine.judge.decide(collector.engine.judge_request(state, state.previous, outcomes))
    get_logger().info("judge healthcheck on %s (%d assertions): %s", state.case.case_id, len(state.previous), d.to_record())


def _patch_vllm_engine(t: TrainConfig) -> None:
    """TRL builds its colocated vLLM engine with a fixed set of kwargs. Wrap the
    LLM constructor it calls to set max_num_seqs (TRL passes the rows per step)
    and the prefill chunk from the config, and to enable prefix caching, so the
    answer stage of the two-stage generation reuses the prompt + reasoning
    prefix instead of prefilling it again."""
    from trl.generation import vllm_generation as vg

    if getattr(vg, "_drp_patched", False):
        return
    original = vg.LLM

    def make_llm(*args, **kwargs):
        kwargs["max_num_seqs"] = t.vllm_max_num_seqs
        kwargs["max_num_batched_tokens"] = t.vllm_max_num_batched_tokens
        kwargs["enable_prefix_caching"] = True
        get_logger().info("policy engine kwargs: %s", {k: v for k, v in kwargs.items() if k != "model"})
        return original(*args, **kwargs)

    vg.LLM = make_llm
    vg._drp_patched = True


# Tensors of a TRL micro-batch that are aligned with the completion tokens (B x T).
_COMPLETION_ALIGNED = (
    "completion_ids", "completion_mask", "tool_mask", "old_per_token_logps", "ref_per_token_logps",
    "sampling_per_token_logps", "importance_sampling_ratio",
)


def trim_padding(inputs: dict) -> dict:
    """Drop the columns that are padding in every row of a micro-batch: TRL
    left-pads prompts to the longest prompt and right-pads completions to the
    longest completion of the whole generation batch, and slices rows without
    trimming, so each forward otherwise runs over the batch-wide maximum."""
    pm, cm = inputs.get("prompt_mask"), inputs.get("completion_mask")
    if pm is None or cm is None:
        return inputs
    out = dict(inputs)
    cols = pm.any(dim=0)
    if bool(cols.any()):
        left = int(cols.int().argmax())  # first column with a real token in some row
        if left:
            out["prompt_ids"] = inputs["prompt_ids"][:, left:]
            out["prompt_mask"] = pm[:, left:]
    cols = cm.any(dim=0)
    right = int(cols.nonzero().max()) + 1 if bool(cols.any()) else 1
    if right < cm.size(1):
        for k in _COMPLETION_ALIGNED:
            v = inputs.get(k)
            if v is not None and v.dim() == 2 and v.size(1) == cm.size(1):
                out[k] = v[:, :right]
    return out


def make_trainer_class():
    from trl import GRPOTrainer

    class DRPTrainer(GRPOTrainer):
        """GRPOTrainer that trims padding per micro-batch."""

        def _prepare_inputs(self, generation_batch):
            inputs = super()._prepare_inputs(generation_batch)
            if self.model.training:
                inputs = trim_padding(inputs)
            return inputs

    return DRPTrainer


class SharedAdapterSync:
    """Stands in for TRL's VLLMGeneration in train.vllm_mode 'shared'. The
    trainer is built without vLLM (TRL creates no engine), then flagged as
    using vLLM with this object as its generation backend, so that TRL (1)
    calls `sync_weights` once per optimizer step before the rollout, which
    saves the adapter and loads it into the shared server
    (policy.SharedServerPolicy.sync), and (2) applies its importance-sampling
    correction with the log-probs the server returned, as it does for the
    colocated engine."""

    mode = "shared"

    def __init__(self, trainer, policy):
        self.trainer = trainer
        self.policy = policy

    def sync_weights(self) -> None:
        import gc

        import torch

        t = self.trainer
        # hand the update's cached blocks back to the driver before the server wakes on this card (the sync wakes
        # it): PyTorch's allocator keeps freed memory reserved, and the server's wake-up can then run out of
        # memory. TRL does the same before waking its colocated engine.
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.policy.sync(t.accelerator.unwrap_model(t.model), t.state.global_step)


def install_shared_policy(trainer, collector: TurnCollector, cfg: Config, run_dir: Path) -> None:
    """train.vllm_mode 'shared': sample the policy from the judge's server as a LoRA adapter."""
    from .policy import SharedServerPolicy

    judge = collector.engine.judge
    if cfg.judge.backend != "openai":
        raise ValueError("train.vllm_mode 'shared' serves the policy from the judge's vLLM server (judge.backend openai)")
    if cfg.judge.model != cfg.train.model:
        raise ValueError(f"train.vllm_mode 'shared' needs the judge and the policy on one base model, got judge.model "
                         f"{cfg.judge.model!r} and train.model {cfg.train.model!r}")
    policy = SharedServerPolicy(cfg.judge.base_url, collector.engine.chat, cfg.agent,
                                run_dir / "policy_adapter", wake=getattr(judge, "wake", None),
                                api_key=os.environ.get(cfg.judge.api_key_env, "EMPTY"))
    collector.engine.policy = policy
    trainer.use_vllm = True  # TRL: sync before each rollout, importance-sampling correction with the server's log-probs
    trainer.vllm_mode = "shared"
    trainer.vllm_generation = SharedAdapterSync(trainer, policy)
    trainer._last_loaded_step = -1
    get_logger().info("policy engine: LoRA adapter on the judge's server at %s (train.vllm_mode shared)", cfg.judge.base_url)


def make_wandb_callback():
    from transformers.integrations import WandbCallback

    class DRPWandbCallback(WandbCallback):
        """transformers' W&B callback, except that the game metrics keep their
        own sections (rollout.SECTIONS): the stock callback files every key
        under train/, which put the optimizer's metrics and the per-step game
        metrics in one section."""

        def on_log(self, args, state, control, model=None, logs=None, **kwargs):
            if self._wandb is None or logs is None:
                return super().on_log(args, state, control, model=model, logs=logs, **kwargs)
            if not self._initialized:
                self.setup(args, state, model)
            ours = {k: v for k, v in logs.items() if "/" in k and k.split("/", 1)[0] in SECTIONS}  # TRL logs a bare "reward"
            if ours and state.is_world_process_zero:
                self._wandb.log(ours, commit=False)  # joins the row the stock on_log commits below
            rest = {k: v for k, v in logs.items() if k not in ours}
            super().on_log(args, state, control, model=model, logs=rest, **kwargs)

    return DRPWandbCallback


def make_interval_callback():
    """transformers restores the save and logging intervals from the resumed checkpoint's trainer state, so a
    resumed run kept saving at the interval it was started with. This callback applies the current arguments'
    intervals once the state is loaded (on_train_begin runs after the checkpoint's state replaces the fresh one)."""
    from transformers import TrainerCallback

    class CurrentIntervals(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            state.save_steps, state.logging_steps = args.save_steps, args.logging_steps

    return CurrentIntervals()


def build_trainer(cfg: Config, run_dir: Path, collector: TurnCollector, tokenizer):
    import torch
    from datasets import Dataset as HFDataset
    from peft import LoraConfig
    from trl import GRPOConfig

    B, G = cfg.pool.games_per_step, cfg.train.group_size
    rows = B * G
    per_device = min(cfg.train.per_device_batch, rows)
    if rows % per_device:
        raise ValueError(f"games_per_step*group_size={rows} must be divisible by per_device_batch={per_device}")
    grad_accum = rows // per_device
    placeholder = HFDataset.from_dict({"prompt": [str(i % B) for i in range(cfg.train.steps * B)]})

    if cfg.wandb.enabled:
        os.environ.setdefault("WANDB_PROJECT", cfg.wandb.project)
        if cfg.wandb.entity:
            os.environ.setdefault("WANDB_ENTITY", cfg.wandb.entity)

    t = cfg.train
    if t.vllm_mode not in ("colocate", "shared"):
        raise ValueError(f"unknown train.vllm_mode {t.vllm_mode!r}; expected colocate or shared")
    shared = t.vllm_mode == "shared"
    # Dr. GRPO: one update per batch, no KL term, rewards not scaled; the vLLM sampler's log-probs correct each
    # token's loss by the truncated importance-sampling ratio.
    args = GRPOConfig(
        output_dir=str(run_dir / "checkpoints"),
        run_name=run_dir.name,
        seed=cfg.seed,
        per_device_train_batch_size=per_device,
        gradient_accumulation_steps=grad_accum,
        num_generations=G,
        max_steps=t.steps,
        learning_rate=t.lr,
        lr_scheduler_type="constant",
        warmup_steps=0,
        max_grad_norm=t.max_grad_norm,
        bf16=True,
        gradient_checkpointing=True,
        model_init_kwargs={"dtype": torch.bfloat16},
        use_vllm=not shared,  # shared: TRL builds no engine (install_shared_policy)
        vllm_mode="server" if shared else "colocate",  # not read without use_vllm
        vllm_gpu_memory_utilization=t.vllm_gpu_memory_utilization,
        vllm_max_model_length=t.vllm_max_model_len,
        # colocate: the engine's weights and KV cache are offloaded during the optimizer step, so the trainer, the
        # policy engine, and the judge server share one GPU
        vllm_enable_sleep_mode=not shared,
        vllm_importance_sampling_correction=True,
        # per-token truncation keeps every row (TRL's default drops the sequences whose ratio exceeds the clip)
        vllm_importance_sampling_mode="token_truncate",
        max_completion_length=cfg.agent.max_completion_tokens,
        temperature=cfg.agent.temperature,
        top_p=cfg.agent.top_p,
        chat_template_kwargs={"enable_thinking": True, **cfg.agent.chat_template_kwargs},
        loss_type="dr_grpo",
        scale_rewards="none",
        # Liger's fused linear GRPO loss never materializes the (rows x tokens x vocabulary) logits
        use_liger_kernel=True,
        beta=0.0,
        epsilon=0.2,
        num_iterations=1,
        shuffle_dataset=False,
        remove_unused_columns=False,
        logging_steps=1,
        save_strategy="steps",
        save_steps=t.save_every_steps,
        report_to=["wandb"] if cfg.wandb.enabled else [],
        # TRL's completion table goes to W&B; without W&B it floods the console
        log_completions=cfg.wandb.enabled,
        disable_tqdm=False,
    )
    peft_config = LoraConfig(
        r=t.lora.r, lora_alpha=t.lora.alpha, lora_dropout=t.lora.dropout,
        target_modules=t.lora.target_modules, task_type="CAUSAL_LM",
    )
    if not shared:
        _patch_vllm_engine(t)
    trainer = make_trainer_class()(
        model=t.model,
        reward_funcs=[make_reward_func(collector)],
        args=args,
        train_dataset=placeholder,
        processing_class=tokenizer,
        peft_config=peft_config,
        rollout_func=collector.rollout,
    )
    if shared:
        install_shared_policy(trainer, collector, cfg, run_dir)
    liger_loss = getattr(trainer, "liger_loss", None)
    if liger_loss is not None and hasattr(liger_loss, "compiled"):
        # Liger's chunked GRPO loss torch.compiles its per-chunk loss math by default; recompiling it for each new
        # chunk shape can crash in dynamo's guard code, so that small function runs eagerly: the same arithmetic
        liger_loss.compiled = False  # read at every forward (liger_kernel.chunked_loss.grpo_loss)
    if cfg.wandb.enabled:
        from transformers.integrations import WandbCallback

        trainer.remove_callback(WandbCallback)
        trainer.add_callback(make_wandb_callback())
    return trainer


def main(cfg: Config = None):
    cfg = cfg or parse_args("Train the DRP coding agent")
    set_seed(cfg.seed)
    run_dir = make_run_dir(cfg, "train_memoryless_second_opinion_pair")
    log = setup_logging(run_dir)
    log.info("run dir %s", run_dir)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.train.model)
    collector = build_collector(cfg, run_dir, tokenizer)
    judge_healthcheck(collector)
    trainer = build_trainer(cfg, run_dir, collector, tokenizer)
    resume = cfg.train.resume_from or None
    if resume:
        # the collector numbers the steps of the game records itself: continue at the checkpoint's
        import json

        collector.step = int(json.loads((Path(resume) / "trainer_state.json").read_text())["global_step"])
        log.info("resuming from %s after step %d (pool skipped %d draws)", resume, collector.step, cfg.pool.skip_games)
        trainer.add_callback(make_interval_callback())
    trainer.train(resume_from_checkpoint=resume)
    final = run_dir / "adapter_final"
    trainer.save_model(str(final))
    log.info("saved adapter to %s; pool: %d games started, %d finished, %d turns; judge stats %s",
             final, collector.pool.games_started, collector.pool.games_finished, collector.pool.turns_played,
             collector.engine.judge.snapshot())
    return run_dir


if __name__ == "__main__":
    main()
