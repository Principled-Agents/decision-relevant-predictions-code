# Training language models to propose decision-relevant tests for code

Code for the training-based coding experiment of the paper (see the [repository README](../README.md);
"Proposing Tests for Code", training-based elicitation): open-weight language models are trained with the rewards
of the memoryless second opinion mechanism to give a judge a small set of test assertions that settles which of two
solutions to a coding task is better.

## The experiment in brief

- **A game.** A pair of Python solutions (A, B) to a HumanEval+ task, and a current set of at most 8 assertions.
  Each turn the agent sees the task, both solutions and the current set, reasons within a budget of 2,048 tokens,
  and answers `ACTION: done` (keep the set and end the game), `ACTION: add` (the set plus the assertions it lists)
  or `ACTION: new` (only the assertions it lists). The game starts from a random set of 0 to 8 of the task's hidden
  tests and ends on `done` or at the turn cap.
- **The judge.** The assertions are run on both solutions in a sandbox. The judge, the same base model as the agent
  with its own LoRA, sees the task, both solutions' code, the assertions and their outcomes, and its decision is its
  next-token distribution over `A`, `B`, `UNCERTAIN`, averaged over the two orders of the pair. A report *changes
  the decision* when it moves the margin P(A) - P(B) by at least δ = 0.5.
- **The reward** of the report Π_i that follows Π_{i-1} is the memoryless second opinion score, with simplicity
  S(Π) = 1 - |Π| / 8:

      S(Π_i) - S(Π_{i-1}) + 1[i-1, i] (2 + S(Π_{i-1}) + S(Π_i)) - 1[i, i+1] (2 + S(Π_i) + S(Π_{i+1}))

  where 1[a, b] says that Π_b contains Π_a and the judge's decision changed. The last term is estimated from one
  sampled reply of the current policy to Π_i. A malformed report (unparsable, more than 8 assertions in all, or
  reasoning past the budget) scores -4 and stands for the previous set.
- **Training.** Rank-16 LoRA, Dr. GRPO: 16 games advance by one turn per step, 8 candidate reports are sampled per
  game state, and one of them, drawn at random, becomes the game's next state.
- **The judge is distilled first.** The base model with reasoning turned on labels sampled test sets on pairs of a
  separate draw of solutions (20 votes, 10 per order); a LoRA is then trained so that the model without reasoning
  reproduces the vote shares in one token.

Eight models were trained: Granite 4.2 3B, 8B and 30B on local GPUs (TRL's `GRPOTrainer` with vLLM), and
Nemotron 3 Nano, Super and Ultra, Qwen 3.6 35B-A3B and Qwen 3.8 27B through [Tinker](https://thinkingmachines.ai/tinker).

## Layout

    configs/         one file per model: what differs from the defaults in src/config.py
    data/            the tasks, the solutions, their hidden-test scores, the held-out pairs
    src/             the game, the mechanism, the judge, the sandbox, the two trainers, the evaluation
    scripts/         data preparation, judge distillation, the judge server, evaluation of checkpoints
    analysis/        the paper's training figure and evaluation table, from the run records
    tests/           unit tests

| | |
|---|---|
| `src/mechanisms.py`, `src/simplicity.py` | the reward, the indicators, the termination rule |
| `src/prompts.py` | the agent's and the judge's prompts, and the parsers of their answers |
| `src/rollout.py`, `src/pool.py` | one training step: sample reports, run them, judge them, score them, advance the games |
| `src/judge.py`, `src/policy.py` | the judge and the policy on vLLM; `src/tinker_backend.py` both on Tinker |
| `src/train.py`, `src/train_tinker.py` | the trainers (local GPUs; Tinker) |
| `src/play.py`, `src/evaluate.py`, `src/rs_delta.py` | held-out games and the check of their final reports |
| `src/data.py`, `src/evalplus.py`, `src/quality.py`, `src/test_sampler.py` | the dataset, the pairs, the start sets |
| `src/sandbox.py`, `src/sandbox_child.py`, `src/assertions.py` | running assertions on a solution |

## Setup

All commands run from this directory (`coding-training/`), and all paths below are relative to it.

Python 3.12 on Linux (the sandbox uses POSIX resource limits and signals).

    pip install -r requirements.txt
    pip install vllm==0.27.1      # GPU machines: local training, distillation, evaluation
    pip install tinker            # the models held by Tinker; the key goes in TINKER_API_KEY

The versions the paper's runs used are listed in `requirements.txt`. Every entry point takes
`--config configs/<model>.yaml` and any number of `--set section.key=value` overrides. Runs are written to
`artifacts/runs/<paths.run_name>` (`paths.artifacts_root` moves them).

    python -m pytest

## Data

Everything the runs read is in `data/`; nothing has to be regenerated.

| File | What it is |
|---|---|
| `HumanEvalPlus-v0.1.10.jsonl.gz` | EvalPlus's release of HumanEval+: 164 tasks with their tests |
| `scores_he_all.jsonl.gz` | every sampled program of the EvalPlus sample release on every hidden test of its task |
| `evalplus_test_groups.jsonl` | the hidden tests kept: one, the shortest, per group of tests that pass or fail together on every sampled program |
| `evalplus_he.jsonl` | the solutions the agents play on: 1,198 correct and 3,095 buggy on 163 tasks |
| `evalplus_he_judge.jsonl` | a second draw, sharing no program with the first, for distilling the judges: 1,189 correct and 2,507 buggy |
| `quality_evalplus.jsonl` | cache of each solution's results on the kept tests |
| `eval_pairs_heldout.jsonl` | the 368 pairs of the 33 held-out tasks that the evaluations play |

Solutions are samples of the Code Llama family (Code Llama 7B, 13B, 34B and Phind-CodeLlama-34B-v2, temperature
0.8). A solution is *correct* if it passes every kept test, and *buggy* if it fails at least one, passes at least
half, and fails one short enough to quote. Up to 8 correct and 24 buggy solutions are kept per task. A fifth of the
tasks is held out (33; 130 train). Each task's solutions are paired so that every solution is in at most one pair,
with as many correct-vs-buggy as buggy-vs-buggy pairs: 1,590 training pairs and 368 held-out ones (186
correct-vs-buggy, 182 buggy-vs-buggy). The better solution of a pair is the one passing more kept tests.

To rebuild the files from the EvalPlus releases:

    python scripts/download_evalplus_samples.py
    python scripts/download_evalplus_samples.py --temps 0.8 --models chatgpt code-llama-7b code-llama-13b \
        code-llama-34b codegen-16b codet5p-16b mistral-7b phind-code-llama-34b-v2 starcoder
    python scripts/score_evalplus.py          # hours of CPU; --task-shard I/N splits it over machines
    gzip -c artifacts/evalplus/scores_he_all.jsonl > data/scores_he_all.jsonl.gz
    python scripts/dedupe_tests.py
    python scripts/select_evalplus.py --out first_draw.jsonl
    python scripts/select_evalplus.py --seed 1 --exclude first_draw.jsonl --out data/evalplus_he_judge.jsonl
    python scripts/select_evalplus.py --min-counted-frac 1.0 --exclude data/evalplus_he_judge.jsonl
    python scripts/make_eval_pairs.py

The first load of the dataset runs the canonical solutions once to compute the expected outputs
(`data/HumanEvalPlus-v0.1.10.expected.jsonl`, not checked in).

## Running a model

The steps are the same for every model: label contexts with the reasoning judge, distil the judge, train the
agent, evaluate the base model and the trained agent on the held-out pairs. `configs/<model>.yaml` serves all of
them.

### A Granite model on local GPUs

Shown for the 3B. `scripts/serve_judge.sh MODEL PORT MEM MAX_SEQS` serves the judge's base model with vLLM; `MEM`
is its share of the GPU.

    # 1. label: the base model reasons and votes on 175 pairs x 6 sampled test sets
    scripts/serve_judge.sh ibm-granite/granite-4.2-3b 8101 0.9 128
    python scripts/judge_data.py --config configs/granite_3b.yaml --set paths.run_name=judge_data_granite_3b \
        --split all --limit 175 --parts 5

    # 2. distil (stop the server first): 100 steps of 8 contexts, evaluated on the held-out last part
    python scripts/train_judge.py --config configs/granite_3b.yaml \
        --data artifacts/runs/judge_data_granite_3b --eval-parts 4 --out artifacts/runs/judge_lora_granite_3b

    # 3. train the agent against the distilled judge
    LORA=judge-lora=artifacts/runs/judge_lora_granite_3b/final SLEEP=1 \
        scripts/serve_judge.sh ibm-granite/granite-4.2-3b 8101 0.25 64
    python -m src.train --config configs/granite_3b.yaml --set paths.run_name=granite_3b

    # 4. evaluate the base model (step 0) and the trained adapter (step 120); stop the training's server first
    LORA=judge-lora=artifacts/runs/judge_lora_granite_3b/final \
        scripts/eval_checkpoints.sh granite_3b configs/granite_3b.yaml 0 120

`--set wandb.enabled=true --set wandb.entity=<entity>` logs a training run to Weights & Biases.

The three Granite runs used three layouts, which the configs record:

| | Trainer and policy | Judge server |
|---|---|---|
| 3B | one GPU; the policy is sampled from TRL's vLLM engine inside the trainer (`train.vllm_mode: colocate`, 40% of the card) | same GPU, `MEM` 0.25, asleep during the optimizer step (`SLEEP=1`) |
| 8B | as the 3B, on an 80 GB card (43%) | same GPU, `MEM` 0.3, `SLEEP=1` |
| 30B | a 96 GB card for the trainer; the policy is an adapter on the judge's server (`train.vllm_mode: shared`) | a second 96 GB card, `MEM` 0.9, `MAX_SEQS` 128, no sleeping |

For the 30B the server and the trainer each get a card and share a filesystem (the server loads each step's
policy adapter from the run directory):

    CUDA_VISIBLE_DEVICES=0 LORA=judge-lora=artifacts/runs/judge_lora_granite_30b/final POLICY_LORA=1 MAX_LORA_RANK=16 \
        scripts/serve_judge.sh ibm-granite/granite-4.2-30b 8101 0.9 128
    CUDA_VISIBLE_DEVICES=1 python -m src.train --config configs/granite_30b.yaml --set paths.run_name=granite_30b

The 8B's judge was distilled from all 1,567 pairs of the judge draw instead of 175: leave out `--limit 175
--parts 5` when labelling (8 parts by default) and hold out `--eval-parts 4`.

An interrupted local run continues from a checkpoint, in the same run directory:

    python scripts/resume_checkpoint.py artifacts/runs/granite_3b      # prints the two --set flags to add
    python -m src.train --config configs/granite_3b.yaml --set paths.run_name=granite_3b \
        --set train.resume_from=artifacts/runs/granite_3b/checkpoints/checkpoint-<n> --set pool.skip_games=<N>

### A model held by Tinker

Shown for Qwen 3.8 27B; no server is involved. `TINKER_API_KEY` holds the key.

    python scripts/judge_data.py --config configs/qwen38_27b.yaml --set paths.run_name=judge_data_qwen38_27b --limit 200
    python scripts/train_judge_tinker.py --config configs/qwen38_27b.yaml \
        --data artifacts/runs/judge_data_qwen38_27b --eval-parts 7 --out artifacts/runs/judge_lora_qwen38_27b

Put the `sampler_path` of `artifacts/runs/judge_lora_qwen38_27b/final.json` in the config's `judge.tinker_path`
(or pass it with `--set judge.tinker_path=...` each time). Then train, and evaluate the base model and the final
weights, whose path is the last `sampler_path` in the training run's `checkpoints.jsonl`:

    python -m src.train_tinker --config configs/qwen38_27b.yaml --set paths.run_name=qwen38_27b
    python -m src.evaluate --config configs/qwen38_27b.yaml --set paths.run_name=eval_qwen38_27b_step0
    python -m src.evaluate --config configs/qwen38_27b.yaml --set paths.run_name=eval_qwen38_27b_step120 \
        --set eval.adapter=tinker://...

## The figure and the table

    python analysis/training_curves.py artifacts/runs figure.png
    python analysis/eval_table.py artifacts/runs table.tex

Both expect the runs to be named after their configs (`granite_3b`, ..., and `eval_<run>_step0`,
`eval_<run>_step120`); `MODEL=RUN` arguments name other run directories. The figure shows steps 5 to 100 of
training as a 10-step moving average; the table compares each model's first report at step 0 and at step 120 on the
held-out pairs.

## How the paper's runs differed from a fresh run of this code

The code is the paper's, reduced to the settings its runs used. A few things about those runs are not what a fresh
run does:

- **Steps.** The Granite runs were launched for 100 steps and later continued from their checkpoints to 150; the
  Tinker runs ran 120. The paper's figure shows steps 5 to 100 and its table evaluates step 120, so the configs
  here say 120. The 30B run was also restarted from checkpoints several times after server failures.
- **Turn cap.** Training games were capped at 8 turns for the Granite models and at 5 for the others
  (`mechanism.max_turns`); every evaluation game at 5 (`eval.max_turns`).
- **The 8B's judge** was distilled from a larger labelling run (all 1,567 pairs of the judge draw, 9,402 contexts,
  one of eight parts held out) than the other judges (175 pairs for the 3B and 30B, 200 for the Tinker models). The
  Granite judges' data include pairs of the held-out tasks (other solutions than the agents play on, `--split all`);
  the Tinker models' data do not.
- **Evaluation layouts.** The 3B's evaluations sampled the policy from an engine inside the evaluation process
  (`eval.backend: vllm`), the 8B's and 30B's from the judge's server (`shared`); the sampling settings are the same.
- Sampling from language models is not reproducible bit for bit across runs, servers or hardware; the dataset, the
  pairs, the held-out split and the evaluations' starting sets are.

## Licence and sources

The code is released under the MIT licence ([`LICENSE`](../LICENSE)).

The files in `data/` derive from HumanEval (Chen et al., 2021; MIT licence) as extended by EvalPlus (Liu et al.,
2023; Apache 2.0 licence), and from EvalPlus's release of model samples: <https://github.com/evalplus/evalplus>.
