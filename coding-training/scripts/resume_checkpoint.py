"""Make a crashed training run (src/train.py) resumable, and print the flags that resume it.

For runs/<name>/ at step n (default: the latest step a case covers):
  - checkpoints/checkpoint-<n> has the adapter and optimizer but no trainer_state.json (the run died while
    saving it): writes the trainer state, so the run resumes with its optimizer, scheduler and RNG state.
  - no such checkpoint, but policy_adapter/step_<n> (train.vllm_mode shared syncs one every step): writes a
    weights-only checkpoints/checkpoint-<n> from it. transformers then starts the optimizer, scheduler and RNG
    afresh: AdamW's moments restart from zero, as at step 1 (with lr_scheduler_type constant and no warmup the
    learning rate is unchanged).
The trainer state records global step n and the TrainerControl callback state, which transformers' checkpoint
save looks up (an empty stateful_callbacks raised KeyError 'TrainerControl' at the first save after a resume).
pool.skip_games is the number of games the pool has drawn through step n, counted from games.jsonl: game ids
are assigned in draw order and continue across resumes, so it is the largest id recorded through step n, plus
one, plus the games that ended at step n (their replacements were drawn but never played).
Game records after step n (a step the crash cut short) are moved to games.after_step_<n>.jsonl.

    python scripts/resume_checkpoint.py <artifacts>/runs/<run> [--step 20]
"""
import argparse
import json
import shutil
from pathlib import Path

import yaml

ADAPTER = "adapter_model.safetensors"


def games_drawn(records, step: int, max_turns: int) -> int:
    """Pool draws through `step`."""
    upto = [r for r in records if r["step"] <= step]
    last_id = max(r["game_id"] for r in upto)
    ended = sum(1 for r in upto if r["step"] == step
                and (r["candidates"][r["chosen"]].get("terminated") or r["turn"] >= max_turns))
    return last_id + 1 + ended


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--step", type=int, default=None, help="step to resume after (default: the latest available)")
    args = ap.parse_args()
    run = args.run_dir.resolve()
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    ckpts = {int(p.name.split("-")[1]): p for p in (run / "checkpoints").glob("checkpoint-*") if (p / ADAPTER).is_file()}
    adapters = {int(p.name.split("_")[1]): p for p in (run / "policy_adapter").glob("step_*") if (p / ADAPTER).is_file()}
    available = sorted(set(ckpts) | set(adapters))
    if not available:
        raise SystemExit(f"no checkpoint or policy adapter in {run}")
    step = args.step if args.step is not None else available[-1]
    ckpt = run / "checkpoints" / f"checkpoint-{step}"
    state_file = ckpt / "trainer_state.json"
    if step in ckpts and (ckpt / "optimizer.pt").is_file():
        kind = "checkpoint with optimizer state" + ("" if state_file.is_file() else " (trainer state written now)")
    elif step in ckpts and state_file.is_file():
        kind = "existing weights-only checkpoint"
    elif step in adapters:
        ckpt.mkdir(parents=True, exist_ok=True)
        for name in ("adapter_config.json", ADAPTER):
            shutil.copy2(adapters[step] / name, ckpt / name)
        (ckpt / "README.md").write_text(
            f"Weights-only checkpoint made by scripts/resume_checkpoint.py from policy_adapter/step_{step} (the policy "
            f"after {step} updates). No optimizer, scheduler, or RNG state.\n")
        kind = "weights-only checkpoint from policy_adapter"
    else:
        raise SystemExit(f"nothing to resume from at step {step}")

    complete = (ckpt / "optimizer.pt").is_file() and state_file.is_file() and "written now" not in kind
    if not complete:  # a complete transformers checkpoint keeps its own trainer state
        from transformers import TrainerControl, TrainerState

        t = cfg["train"]
        rows = cfg["pool"]["games_per_step"] * t["group_size"]
        # train_batch_size: transformers divides it by the GPU count when comparing with the arguments (one GPU)
        state = TrainerState(global_step=step, max_steps=t["steps"], logging_steps=1, save_steps=t["save_every_steps"],
                             epoch=step / t["steps"], train_batch_size=min(t["per_device_batch"], rows),
                             stateful_callbacks=[TrainerControl()])
        state.save_to_json(str(state_file))

    n = settle_records(run, step, cfg["mechanism"]["max_turns"])
    print(f"{kind}: {ckpt}")
    print(f"resume flags: --set train.resume_from='{ckpt}' --set pool.skip_games={n}")


def settle_records(run: Path, step: int, max_turns: int) -> int:
    """Move the game records after `step` aside (games.after_step_<step>.jsonl) and return pool.skip_games."""
    games = run / "games.jsonl"
    lines = [line for line in games.read_text().splitlines() if line.strip()]
    records = [json.loads(line) for line in lines]
    later = [line for line, r in zip(lines, records) if r["step"] > step]
    if later:
        aside = run / f"games.after_step_{step}.jsonl"
        with open(aside, "a") as f:
            f.write("".join(line + "\n" for line in later))
        games.write_text("".join(line + "\n" for line, r in zip(lines, records) if r["step"] <= step))
        print(f"moved {len(later)} records after step {step} to {aside.name}")
    steps_seen = {r["step"] for r in records}
    missing = [s for s in range(1, step + 1) if s not in steps_seen]
    if missing:
        raise SystemExit(f"games.jsonl has no records for steps {missing}")
    return games_drawn(records, step, max_turns)


if __name__ == "__main__":
    main()
