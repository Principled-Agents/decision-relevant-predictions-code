# MNIST experiments

Code for the MNIST experiments of the paper (see the [repository README](../README.md)). An agent
(a UNet policy) reveals a subset of the pixels of a binarized 28×28 MNIST digit to a frozen judge
(a CNN classifier). It is trained with Dr. GRPO under the memoryless second-opinion mechanism, so
that its final mask is small and the judge's decision on it is stable: revealing more pixels does
not change the decision. In the two-digit version, two digits share one mask and the decision
distance is summed over the digits.

## Layout

```
configs/            the judge and agent configurations of the paper's runs
src/
  config.py         configuration dataclasses (defaults = the paper's values), --set overrides
  data.py           MNIST loading, digit groups, random masks
  simplicity.py     S(n), sigmoid in the number of revealed pixels
  decision.py       decision rule: TV distance between judge probability vectors, threshold δ√K
  judge.py          MIMO judge CNN, cached decision oracle
  train_judge.py    judge training (random masks + adversarial pixels)
  agent.py          UNet policy (branches: repeat / refine / new report)
  mechanisms.py     turn bookkeeping
  game.py           game collection under the second-opinion mechanism
  grpo.py           Dr. GRPO update
  train_agent.py    agent training loop
  flip_search.py    beam search for refinements that change the decision
  evaluate.py       evaluation of a checkpoint (paper's evaluation tables)
scripts/
  stability_eval.py           single-pass greedy stability check (stability-breakdown tables)
  tables/eval_table.py        evaluation tables (steps 400 and 1000)
  tables/stability_tables.py  stability-breakdown tables (one and two digits)
  figures/mask_data.py        mask statistics for the figure
  figures/paper_figure.py     the MNIST figure
```

All commands run from this directory (`mnist/`), and all paths below are relative to it. Every
run writes into `artifacts/runs/<run name>/` (`config.yaml`, `logs/`, `metrics/metrics.jsonl`,
`checkpoints/`, and `eval/` after evaluation). MNIST is downloaded to `artifacts/` on first use.

## Setup

Python ≥ 3.10 and a CUDA GPU. With pip:

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision numpy matplotlib pyyaml
```

or with uv: `uv sync`. The code runs in place (`python -m src.<module>`), so nothing is
installed. Logging to Weights & Biases is optional (`pip install wandb`, then add
`--set wandb.enabled=true`); the local metrics files are written either way.

Any configuration value can be changed with `--set section.key=value` (repeatable); the defaults
in `src/config.py` and the files in `configs/` are the values used in the paper.

## 1. Judges

```bash
python -m src.train_judge --config configs/judge_28.yaml --set paths.run_name=judge_28
python -m src.train_judge --config configs/judge_28_agentsize.yaml --set paths.run_name=judge_28_agentsize
```

`judge_28` is the judge of the main runs. `judge_28_agentsize` is trained on masks around the
size the agents end at (row 1 of the stability breakdown onwards). Each writes
`checkpoints/judge_final.pt`.

## 2. Main runs (evaluation tables and figure)

Four seeds each of one digit (`k1`) and two digits (`k2`), 1000 steps:

```bash
J=artifacts/runs/judge_28/checkpoints/judge_final.pt
for s in 0 1 2 3; do
  python -m src.train_agent --config configs/agent_28.yaml --set seed=$s \
    --set agent_train.judge_checkpoint=$J --set paths.run_name=k1_seed$s
  python -m src.train_agent --config configs/agent_28.yaml --set seed=$s --set data.images_per_game=2 \
    --set agent_train.judge_checkpoint=$J --set paths.run_name=k2_seed$s
done
```

Evaluate at steps 400 and 1000 (8 games on each of the first 50 test images or pairs, with the
refinement search):

```bash
for r in k1 k2; do for s in 0 1 2 3; do for step in 400 1000; do
  python -m src.evaluate --set eval.checkpoint=artifacts/runs/${r}_seed$s/checkpoints/step_$step.pt
done; done; done
python scripts/tables/eval_table.py 400
python scripts/tables/eval_table.py 1000
```

The tables are written to `tables/`.

Figure (mask frequencies of the two-digit runs at step 800, and per-seed training curves):

```bash
python scripts/figures/mask_data.py --runs artifacts/runs/k2_seed{0,1,2,3} \
  --judge artifacts/runs/judge_28/checkpoints/judge_final.pt
python scripts/figures/paper_figure.py
```

This writes `figures/fig_mnist_combined.pdf` and `.png`.

## 3. Stability breakdown

Each row adds one change to the row above it. Every arm trains 4 seeds for 600 steps and is
evaluated at step 600. The base row is step 600 of the main runs. The arms differ from
`configs/agent_28.yaml` only by these overrides:

| Row | Run name stem | Overrides |
|---|---|---|
| Base | `k{K}` | (the main runs) |
| 1 | `k{K}_agentjudge` | judge `judge_28_agentsize` |
| 2 | `k{K}_maxreply` | row 1 + `agent_train.next_reply_aggregate=max` |
| 3 | `k{K}_reuse8` | row 2 + `agent_train.games_per_step=256 agent_train.group_size=8 agent_train.next_samples=8 agent_train.reuse_followups=true` |
| 4a–4c | `k{K}_reuse8_d020`, `_d010`, `_d005` | row 3 + `decision.delta=0.2`, `0.1`, `0.05` |
| 4d (two digits) | `k2_reuse8_d003` | row 3 + `decision.delta=0.03` |

For example, row 3 with two digits, seed 0:

```bash
J2=artifacts/runs/judge_28_agentsize/checkpoints/judge_final.pt
python -m src.train_agent --config configs/agent_28.yaml --set seed=0 --set data.images_per_game=2 \
  --set agent_train.steps=600 --set agent_train.judge_checkpoint=$J2 \
  --set agent_train.next_reply_aggregate=max \
  --set agent_train.games_per_step=256 --set agent_train.group_size=8 \
  --set agent_train.next_samples=8 --set agent_train.reuse_followups=true \
  --set paths.run_name=k2_reuse8_seed0
```

For every run in the table, including the base runs, play the step-600 games without the
refinement search, then run the stability check on them:

```bash
R=artifacts/runs/k2_reuse8_seed0
python -m src.evaluate --set eval.checkpoint=$R/checkpoints/step_600.pt \
  --set eval.flip_search_depth=0 --set eval.out_suffix=_gs
python scripts/stability_eval.py --run $R --step 600
```

Then build both tables:

```bash
python scripts/tables/stability_tables.py
```

Stability is always measured at δ = 0.25 (0.25·√2 on the summed distance for two digits),
whatever δ the run was trained with. In the two-digit table, seed 1 of row 2 and seed 0 of row 3
are left out of the means (they did not compress, or compressed late) and marked; see
`EXCLUDED` in the script.

## Compute and reproducibility

Every run fits on one 24 GB GPU. A 600-step stability-breakdown run took 37–107 minutes on one
GPU, depending on the arm. The seeds are fixed, but GPU kernels are not deterministic, so
reruns reproduce the paper's numbers up to seed-level noise, not bit for bit.
