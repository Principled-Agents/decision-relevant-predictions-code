"""Train the agent LoRA through Tinker (thinkingmachines.ai/tinker) on the memoryless second opinion game.

    python -m src.train_tinker --config configs/qwen38_27b.yaml --set judge.tinker_path=tinker://...

The games are played exactly as src/train.py plays them (train.build_collector: the pool, the sandbox, the judge
(judge.backend tinker: the distilled judge's LoRA on Tinker), the mechanism reward, the game records); Tinker holds
the policy's LoRA, its optimizer and its sampler. Every step: sample the candidates and the continuations, score
them, send every row with a non-zero advantage to one forward-backward, take one Adam step, and make a sampler on
the new weights. With tinker.off_policy_steps 1 (the default) the next step's games are played while an update
runs, from the weights before it, so each update trains on samples one update old; the importance-sampling ratio
(the trainer's probability over the sampler's, per token) corrects for it. 0 alternates strictly (on-policy).
Checkpoint records' games_started then counts the next step's draws too.

The update is Dr. GRPO as src/train.py has it: a row's advantage is its reward minus its group's mean, and every
token's loss is divided by rows x agent.max_completion_tokens (TRL's normalization; Tinker sums token losses). Rows
whose advantage is zero add nothing to the gradient and are not sent. Each token is weighted by the ratio r of the
trainer's probability to the sampler's, min(r, 3), detached (Tinker's 'cispo' loss), which is the loss of
src/train.py (its PPO ratio is 1 with one update per batch, and the vLLM sampler's ratio is truncated at 3.0).
Tokens the policy did not sample (a forced reasoning cutoff) carry no loss. The LoRA has rank train.lora.r on the
attention and MLP layers; the learning rate is train.lr, Adam with transformers' AdamW defaults, gradients clipped
at train.max_grad_norm. Tinker fixes its own LoRA scaling, so train.lora.alpha does not apply.

Checkpoints: every train.save_every_steps steps the state (weights and optimizer) and the sampler weights are
saved on Tinker, their paths appended to <run>/checkpoints.jsonl; the final ones go to <run>/adapter_final.json,
whose sampler_path is what eval.adapter takes with eval.backend tinker. Metrics go to W&B (wandb.enabled) and to
<run>/metrics.jsonl.
"""

import json
import math
import statistics
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .config import Config, config_to_dict, parse_args
from .rollout import flatten
from .tinker_backend import TinkerPolicy, load_api_key, service_client
from .train import build_collector, judge_healthcheck
from .utils import make_run_dir, set_seed, setup_logging

# The policy loss (forward_backward's loss_fn and loss_fn_config): -min(r, 3) * A * log p per token, with r the
# ratio of the trainer's probability to the sampler's, clipped and detached; no lower bound.
LOSS_FN = "cispo"
LOSS_CONFIG = {"clip_low_threshold": 0.0, "clip_high_threshold": 3.0}


def group_advantages(rewards: Sequence[float], G: int) -> List[float]:
    """Each reward minus its group's mean (consecutive groups of G, as the collector returns the rows)."""
    if len(rewards) % G:
        raise ValueError(f"{len(rewards)} rewards are not whole groups of {G}")
    out: List[float] = []
    for lo in range(0, len(rewards), G):
        g = [float(r) for r in rewards[lo:lo + G]]
        m = sum(g) / G
        out.extend(r - m for r in g)
    return out


def rl_datum(prompt_ids: Sequence[int], completion_ids: Sequence[int], logprobs: Sequence[Optional[float]],
             mask: Sequence[int], advantage: float):
    """One row as a Tinker datum: the prompt and completion as input (all but the last token) with next-token
    targets; the sampler's log-probs and the advantage on the completion tokens the policy sampled (mask 1 and a
    log-prob), zero elsewhere, which keeps the prompt, the forced cutoff and unscored tokens out of the loss.
    None when the completion is empty."""
    import tinker

    tokens = [int(t) for t in prompt_ids] + [int(t) for t in completion_ids]
    P = len(prompt_ids)
    n = len(tokens) - 1
    if not completion_ids or n <= 0:
        return None
    lp = [0.0] * n
    adv = [0.0] * n
    for k, (x, m) in enumerate(zip(logprobs, mask)):
        if m and x is not None and not math.isnan(x):
            lp[P - 1 + k] = float(x)  # position P-1+k predicts completion token k
            adv[P - 1 + k] = float(advantage)
    return tinker.Datum(model_input=tinker.ModelInput.from_ints(tokens[:-1]),
                        loss_fn_inputs={"target_tokens": tokens[1:], "logprobs": lp, "advantages": adv})


def build_datums(scored, G: int, norm: float) -> Tuple[list, List[list], Dict[str, float]]:
    """The step's datums (rows with a non-zero advantage, its value divided by `norm`), each datum's sampler
    log-probs at the positions it trains (for the ratio diagnostics), and statistics."""
    prompt_ids, completion_ids, logprobs, env_mask, extras = flatten(scored)
    if logprobs is None:
        raise RuntimeError("the sampler returned no log-probs; the policy loss needs them")
    rewards = extras["reward"]
    advs = group_advantages(rewards, G)
    datums, sampled = [], []
    zero_groups = sum(1 for lo in range(0, len(advs), G) if all(a == 0.0 for a in advs[lo:lo + G]))
    tokens = 0
    for p, c, lp, m, a in zip(prompt_ids, completion_ids, logprobs, env_mask, advs):
        if a == 0.0 or lp is None:
            continue
        d = rl_datum(p, c, lp, m, a / norm)
        if d is None:
            continue
        datums.append(d)
        sampled.append([(len(p) - 1 + k, x) for k, (x, mk) in enumerate(zip(lp, m)) if mk and x is not None and not math.isnan(x)])
        tokens += len(p) + len(c)
    stats = {
        "train/rows": float(len(rewards)),
        "train/rows_trained": float(len(datums)),
        "train/groups_zero_advantage": float(zero_groups),
        "train/tokens_trained": float(tokens),
        "train/reward_mean": sum(rewards) / len(rewards) if rewards else 0.0,
        "train/reward_std": statistics.pstdev(rewards) if len(rewards) > 1 else 0.0,
        "train/advantage_abs_mean": sum(abs(a) for a in advs) / len(advs) if advs else 0.0,
    }
    return datums, sampled, stats


def ratio_stats(fb_out, sampled: List[list]) -> Dict[str, float]:
    """How far the trainer's log-probs are from the sampler's on the trained tokens (loss_fn_outputs' logprobs):
    the mean absolute gap, and the mean and max of the ratio exp(trainer - sampler)."""
    gaps = []
    for out, positions in zip(getattr(fb_out, "loss_fn_outputs", None) or [], sampled):
        lp = out.get("logprobs") if isinstance(out, dict) else None
        if lp is None:
            return {}
        arr = lp.to_numpy() if hasattr(lp, "to_numpy") else lp
        vals = arr.tolist() if hasattr(arr, "tolist") else list(arr)
        gaps.extend(float(vals[pos]) - x for pos, x in positions if pos < len(vals))
    if not gaps:
        return {}
    ratios = [math.exp(max(min(g, 50.0), -50.0)) for g in gaps]
    return {"train/logprob_gap_abs_mean": sum(abs(g) for g in gaps) / len(gaps),
            "train/ratio_mean": sum(ratios) / len(ratios), "train/ratio_max": max(ratios)}


def save_checkpoint(training_client, run_dir: Path, step: int, collector, name: Optional[str] = None) -> dict:
    """State (weights + optimizer) and sampler weights on Tinker; their paths appended to checkpoints.jsonl."""
    name = name or f"step_{step:05d}"
    state = training_client.save_state(name)
    sampler = training_client.save_weights_for_sampler(name)
    rec = {"step": step, "name": name, "state_path": state.result().path, "sampler_path": sampler.result().path,
           "games_started": collector.pool.games_started, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(run_dir / "checkpoints.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def init_wandb(cfg: Config, run_dir: Path):
    if not cfg.wandb.enabled:
        return None
    import wandb

    return wandb.init(project=cfg.wandb.project, entity=cfg.wandb.entity or None, name=run_dir.name,
                      config=config_to_dict(cfg), dir=str(run_dir))


def check_config(cfg: Config) -> None:
    if cfg.train.resume_from:
        raise ValueError("src.train_tinker does not resume runs: train.resume_from is for src.train")
    j = cfg.judge
    if j.backend == "tinker" and j.mode == "logits" and not j.tinker_path:
        raise ValueError("judge.tinker_path is empty: the logits judge would be the base model, not the distilled "
                         "judge (scripts/train_judge_tinker.py's final.json has the path)")


def main(cfg: Config = None):
    cfg = cfg or parse_args("Train the DRP coding agent on Tinker")
    check_config(cfg)
    set_seed(cfg.seed)
    run_dir = make_run_dir(cfg, "train_tinker_memoryless_second_opinion_pair")
    log = setup_logging(run_dir)
    log.info("run dir %s", run_dir)
    load_api_key(cfg.tinker)
    t, tc = cfg.train, cfg.tinker
    B, G = cfg.pool.games_per_step, t.group_size
    svc = service_client(tc)

    # LoRA placement: attention and MLP, as src/train.py's target modules (Tinker's default also adapts the unembedding)
    training_client = svc.create_lora_training_client(base_model=t.model, rank=t.lora.r, seed=cfg.seed,
                                                      train_mlp=True, train_attn=True, train_unembed=False)
    log.info("tinker LoRA: %s, rank %d", t.model, t.lora.r)
    tokenizer = training_client.get_tokenizer()
    collector = build_collector(cfg, run_dir, tokenizer)
    judge_healthcheck(collector)
    policy = TinkerPolicy(collector.engine.chat, cfg.agent, training_client.save_weights_and_get_sampling_client(), tc)
    collector.engine.policy = policy
    log.info("sampler stops at end-of-turn ids %s", policy.end_ids)
    wb = init_wandb(cfg, run_dir)
    metrics_file = open(run_dir / "metrics.jsonl", "a")
    norm = float(B * G * cfg.agent.max_completion_tokens)
    log.info("loss %s %s", LOSS_FN, LOSS_CONFIG)
    import tinker

    def update(datums, step, save):
        """Step `step`'s forward-backward and Adam step on Tinker (none when no row has a signal), its checkpoint
        when due, then a sampler on the new weights. Runs in the one updater thread, so updates apply in order."""
        t0 = time.perf_counter()
        fb_out, client, rec = None, None, None
        if datums:
            fb = training_client.forward_backward(datums, LOSS_FN, LOSS_CONFIG)
            # Adam as src/train.py has it (transformers' AdamW defaults)
            opt = training_client.optim_step(tinker.AdamParams(learning_rate=t.lr, beta1=0.9, beta2=0.999, eps=1e-8,
                                                               weight_decay=0.0, grad_clip_norm=t.max_grad_norm))
            fb_out = fb.result()
            opt.result()
        if save:
            rec = save_checkpoint(training_client, run_dir, step, collector)
        if datums:
            client = training_client.save_weights_and_get_sampling_client()
        return fb_out, client, rec, time.perf_counter() - t0

    updater = ThreadPoolExecutor(max_workers=1)
    pending = deque()  # (step, update future, the step's metrics, its sampled log-probs), oldest first
    state = {"applied": 0, "last": time.perf_counter()}  # updates applied; when the last one was

    def apply_next() -> None:
        """Wait for the oldest pending update: swap in its sampler, log its step."""
        step, fut, m, sampled = pending.popleft()
        fb_out, client, rec, m["time/update"] = fut.result()
        if fb_out is not None:
            for k, v in (getattr(fb_out, "metrics", None) or {}).items():
                m[f"train/tinker_{k}"] = float(v)
            m.update(ratio_stats(fb_out, sampled))
        if client is not None:
            policy.set_client(client)
        now = time.perf_counter()
        m["train/learning_rate"] = t.lr
        m["time/step"] = now - state["last"]
        state["applied"], state["last"] = step, now
        log.info("step %d update: %d of %d rows (%d groups with no signal), lr %.2e, ratio mean %s, %.0fs",
                 step, int(m["train/rows_trained"]), int(m["train/rows"]), int(m["train/groups_zero_advantage"]), t.lr,
                 f"{m['train/ratio_mean']:.3f}" if "train/ratio_mean" in m else "-", m["time/step"])
        if rec is not None:
            log.info("checkpoint at step %d: %s", step, rec["state_path"])
        metrics_file.write(json.dumps({"step": step, **m}) + "\n")
        metrics_file.flush()
        if wb is not None:
            wb.log(m, step=step)

    def settle(until: int, wait: bool = True) -> None:
        """Apply updates in order until `until` are applied (without waiting: those already finished)."""
        while pending and state["applied"] < until and (wait or pending[0][1].done()):
            apply_next()

    def begin():
        states = collector.pool.states()[:B]
        if len(states) < B:
            raise ValueError(f"pool has {len(states)} games but a step needs {B}")
        return collector.begin_step(states, G)

    # Steps are streamed (rollout.TurnCollector.begin_step: each candidate its own request, continued as soon as it
    # is in) and overlapped: step s + 1's candidates start as soon as step s's are in, while step s's continuations
    # and judging finish and its update runs. tinker.off_policy_steps k bounds the staleness: step s + 1 is sampled
    # only once updates through s - k have been applied, so it trains (at update s + 1) on samples at most k updates
    # old; 0 alternates strictly.
    k = max(0, tc.off_policy_steps)
    work = begin() if t.steps > 0 else None
    for s in range(1, t.steps + 1):
        collector.advance_step(work)  # step s's candidates are in; the pool has advanced
        nxt = None
        if k > 0 and s < t.steps:
            settle(s - k)
            nxt = begin()
        scored, chosen = collector.complete_step(work)
        collector._write_records(work.states, scored, chosen, step=work.step)
        datums, sampled, m = build_datums(scored, G, norm)
        m.update(collector.last_metrics)
        save = bool(t.save_every_steps) and s % t.save_every_steps == 0 and s < t.steps
        pending.append((s, updater.submit(update, datums, s, save), m, sampled))
        if k == 0 and s < t.steps:
            settle(s)
            nxt = begin()
        settle(s, wait=False)
        work = nxt
    settle(t.steps)
    updater.shutdown()
    final = save_checkpoint(training_client, run_dir, t.steps, collector, name="final")
    (run_dir / "adapter_final.json").write_text(json.dumps(final, indent=2))
    log.info("saved adapter to %s; pool: %d games started, %d finished, %d turns; judge stats %s",
             final["sampler_path"], collector.pool.games_started, collector.pool.games_finished,
             collector.pool.turns_played, collector.engine.judge.snapshot())
    metrics_file.close()
    if wb is not None:
        wb.finish()
    return run_dir


if __name__ == "__main__":
    main()
