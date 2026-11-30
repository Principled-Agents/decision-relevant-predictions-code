# Coding experiments: prompting LLMs to propose tests for code

The code and dataset of the prompt-based coding experiments of the paper (see the
[repository README](../README.md)): Section 4.2 (Figure 2) and Appendix B.2.1–B.2.4
(Figures 4 and 5, Table 3, and the prompt listings).

An agent sees a HumanEval task and two buggy solutions to it, A and B, and proposes a set
of test assertions. The assertions run on both solutions, and a judge that does not see
the code decides from the assertions and their outcomes which solution is better (or
answers UNCERTAIN). The agent is prompted in one of twelve ways: six non-technical prompts
asking, with more or less insistence, for a small set of relevant tests, and six that
describe the second opinion or the rebuttal mechanism (its reward, its reward and a
strategy, or the target set). The figures plot the judge's accuracy against the number of
tests per report. The ground truth is Claude Fable 5.1's label of each pair, where it
agrees with the pass rates on the task's hidden tests.

This directory holds the code that plays the experiments and draws the figures, and the
dataset they are played on; the model answers of the paper's runs are not included. The
coding experiments that train the agent (Figure 3, Table 4, Appendix B.2.5) are not in
this directory. All commands run from this directory (`coding-prompting/`), and all paths
below are relative to it.

## Setup

```
pip install -r requirements.txt
```

Python 3.12 or later: two of the programs the experiments play use f-string syntax new in
Python 3.12 (see the dataset below). Running the experiments also needs:

- Linux or macOS: the assertions run in a child process under Unix resource limits
  (`drp_coding/sandbox.py`).
- Claude Opus 5, Sonnet 5 and Fable 5.1: the [Claude Code](https://docs.anthropic.com/en/docs/claude-code)
  CLI, signed in with a Claude subscription (`drp_coding/transports/claude_code.py`).
- ChatGPT Sol 6 and Luna 6: the Codex CLI, signed in with a ChatGPT account
  (`drp_coding/transports/codex.py`).
- GLM 5.3 and GLM 5.3 Flash: an OpenRouter key in `OPENROUTER_API_KEY` or `~/.openrouter_key`
  (`drp_coding/transports/openrouter.py`).

## Running the experiments

A run plays one prompt level, on one split, with each pair shown in one order, under a
config (`configs/`: the agent's model, the judge's, whether the judge sees the code, and how
many pairs each split plays):

```
python -m drp_coding.run configs/opus5_sonnet5.yaml --level plain --split eval --order ab
```

It writes `runs/<config>/<level>_<split>_<order>/`: `games.jsonl` (one record per game,
described below), `summary.json`, and every model answer (`agent_requests.jsonl`,
`judge_requests.jsonl`, `judge_decisions.jsonl`). Started again in the same folder, a run
replays the answers it has and asks only for the missing ones. A game's place in the run
order is its id, and a request's cache key hashes its parameters and the game id, so a
run of n games and a run of more share their first n games.

The prompt levels: `plain minimal lean firm strict judge` (the non-technical prompts),
`rules full target` (second opinion: SO-reward, SO-reward+strategy, SO-Π\*) and
`rebuttal_rules rebuttal_full target_plus_fixed` (rebuttal: R-reward, R-reward+strategy,
R-Π\*+). A figure point pools a level's four runs: eval and train, `ab` and `ba`.

```
for level in plain minimal lean firm strict judge rules full target rebuttal_rules rebuttal_full target_plus_fixed; do
  for split in eval train; do
    for order in ab ba; do
      python -m drp_coding.run configs/opus5_sonnet5.yaml --level $level --split $split --order $order
    done
  done
done
```

- Figure 2: the 48 runs above (110 eval and 90 train pairs).
- Figure 4: the same 48 with `configs/sol6_luna6.yaml`. It plays only Figure 4's 200
  pairs (`only: figure4`), under their ids in the full run order.
- Figure 5: the 48 runs with `configs/glm53_glm53flash.yaml`, and each config's sets
  judged by the other's judge:

  ```
  python scripts/rejudge.py --all runs/opus5_sonnet5 configs/glm53_glm53flash.yaml
  python scripts/rejudge.py --all runs/glm53_glm53flash configs/opus5_sonnet5.yaml
  ```

- Table 3 (eval split, both orders; the table reads the first 100 games of each run):
  `rebuttal_rules` with `configs/opus5_sonnet5.yaml` (Figure 2's runs);
  `rebuttal_rules_judge_blind` with `configs/opus5_sonnet5.yaml`; `rebuttal_rules` and
  `rebuttal_rules_judge_code` with `configs/opus5_sonnet5_code.yaml`.

The models are sampled, so a new run gives other answers than the paper's runs. The model
names are what the CLIs and OpenRouter serve under them.

### A game's record

```
game_id          the game's place in the split's run order (data/run_order.json)
case_id          <task_id>#<A's sample>|<B's sample>: the pair as shown, A first
task_id, split, level, judge_sees_code
solution_ids     [A's id, B's id]
pass_frac        [A's, B's] fraction of the task's (kept) tests passed
better_index     0 when A is the better solution under the ground truth, 1 when B is
system, user     the agent's prompt (the Claude Code transport adds one sentence to the
                 system prompt when it sends it: transports/claude_code.py, NO_TOOLS_NOTE)
completion       the agent's answer, its reasoning ahead of it in <think> tags where the
                 transport returned it
api              the agent's request: its cache key, stop reason, token usage, model,
                 request id, error, and what the transport reported
malformed        the answer had no well-formed code block of assertions: its set is empty
error            why it was malformed, for example no code block, a syntax error, or a
                 statement that is not an allowed assertion (drp_coding/assertions.py)
assertions       the set
outcomes         [the outcomes on A, the outcomes on B], one per assertion: PASS, FAIL,
                 ERROR (<type>), TIMEOUT or CRASH
decision         the judge's: verdict (A, B or UNCERTAIN), votes (one per order, mapped to
                 the order shown), margin, n_unparsed, n_truncated, defaulted, n_swapped,
                 texts (its answers; a decision made by rule, for an empty set or a set
                 with the same outcomes on A and B, has the rule as its text)
decision_before  (re-judged sets only) the decision of the run's own judge
```

The judge is right when its verdict names the better solution (`summary.correct`); an
UNCERTAIN verdict or a malformed set counts as a miss.

## The figures and the table

| In the paper | Script | Reads |
|---|---|---|
| Figure 2: Opus 5 writes, Sonnet 5 judges | `scripts/paper/figure2.py` | `runs/opus5_sonnet5/` |
| Figure 4: Sol 6 writes, Luna 6 judges | `scripts/paper/figure4.py` | `runs/sol6_luna6/` |
| Figure 5: Opus 5 or GLM 5.3 writes, Sonnet 5 or GLM 5.3 Flash judges | `scripts/paper/figure5.py` | `runs/opus5_sonnet5/`, `runs/glm53_glm53flash/`, and their `rejudge/` folders |
| Table 3: whether the judge sees the code | `scripts/paper/table3.py` | `runs/opus5_sonnet5/`, `runs/opus5_sonnet5_code/` |
| B.2.2–B.2.4: the judge's prompt and the twelve prompts | `scripts/paper/appendix_prompts.py` | `drp_coding/prompts/` |

Each script writes to `paper/` (`--runs` reads the runs from another folder than `runs/`):

```
python scripts/paper/figure2.py        # paper/figure2.pdf, .png
python scripts/paper/figure4.py
python scripts/paper/figure5.py
python scripts/paper/table3.py         # paper/table3.tex (the tabular)
python scripts/paper/appendix_prompts.py   # paper/prompts/*.tex; needs no runs
```

The paper counts an UNCERTAIN verdict, or a malformed report, as a miss. With
`--normalized` the figure scripts plot the accuracy among the decided verdicts instead
(`paper/figure<n>_normalized.*`).

On the records of the paper's runs, these scripts give Table 3 and the prompt listings as
printed and, with matplotlib 3.10.8 and the Times New Roman font installed, Figures 2 and
5 pixel for pixel. Figure 4 was drawn with matplotlib 3.11.2; with 3.10.8 its numbers are
the same but one label ("firm") is placed differently.

## The dataset

`data/` holds everything the runs read; nothing has to be rebuilt to run them.

| File | What | Made by |
|---|---|---|
| `evalplus/HumanEvalPlus-v0.1.10.jsonl.gz` | the HumanEval+ release (164 tasks and their tests) | `scripts/data/download_evalplus.py` |
| `evalplus/scores_all.jsonl.gz` | every EvalPlus sample program of 40 model runs, scored on its task's tests | `scripts/data/score_samples.py` |
| `evalplus/test_groups.jsonl` | each task's tests grouped by how the programs fare on them; one test kept per group | `scripts/data/dedupe_tests.py` |
| `evalplus/solutions.jsonl` | each task's selected Code Llama solutions: up to 8 correct, up to 24 incorrect | `scripts/data/select_samples.py` |
| `tasks.jsonl`, `pairs.jsonl` | the tasks' split (33 eval, 130 train) and the 990 pairs of buggy solutions (182 eval, 808 train) | `scripts/data/build_pairs.py` |
| `labels/fable_<split>.jsonl` | Claude Fable 5.1's labels: the eval pairs (181 of 182: one pair's votes never parsed), the first 150 train pairs | `scripts/labels/label_pairs.py` |
| `labels/consensus_<split>.jsonl` | the ground truth: the labels whose two votes agree, name a solution, and agree with the pass rates (114 eval, 101 train) | `scripts/labels/consensus.py` |
| `run_order.json` | the order the runs play the consensus pairs in, and Figure 4's 200 pairs | `scripts/data/run_order.py` |

Each script's docstring gives the details. The steps, in order:

```
python scripts/data/download_evalplus.py   # the EvalPlus samples (about 200 MB, to data/evalplus/samples/)
python scripts/data/score_samples.py       # about a day of CPU time; --shard I/N splits it
python scripts/data/dedupe_tests.py
python scripts/data/select_samples.py
python scripts/data/build_pairs.py
python scripts/labels/label_pairs.py eval
python scripts/labels/label_pairs.py train --limit 150
python scripts/labels/consensus.py
python scripts/data/run_order.py
```

`ast.unparse`, which normalizes the programs, writes an f-string with a quote inside its
braces one way in Python 3.12 (`f'db{''.join(bits)}db'`) and another way in other
versions (`f"db{''.join(bits)}db"` in Python 3.11 and 3.14). The dataset was built with
`build_pairs.py` under Python 3.12 and the steps before it under another version, so two
programs of `pairs.jsonl` are in 3.12's form, as the experiments played them, while
`scores_all.jsonl.gz` and `solutions.jsonl` have the other form. To get the shipped files,
do the same: under 3.12, `select_samples.py` would miss five programs' scores (they are
keyed by the hash of the other form), and under another version `build_pairs.py` writes
the two programs in the other form.

## Tests

```
python -m unittest discover tests
```

They check the dataset's counts, rebuild the consensus labels and the run order from the
shipped labels, and exercise the parsing of an agent's answer into a set of assertions.

## Layout

```
configs/           the experiments' configs (models, judge, pairs per run)
data/              the dataset (above)
drp_coding/        the package
  run.py           a run: prompts, the agent's answers, the sandbox, the judge
  prompts.py       the prompts (prompts/: their texts as templates) and the answers' parsers
  judge.py         the judge: two votes, one per order, a tie UNCERTAIN
  llm.py           requests, their cache, and the transports (transports/)
  sandbox.py       running assertions and test suites (sandbox_child.py)
  assertions.py    what an agent's assertion may be
  data.py          the pairs, the labels and the run order
  evalplus.py      the HumanEval+ release, the samples, the hidden tests
  summary.py       accuracy and set size off game records
scripts/
  data/            building the dataset
  labels/          the labels and the consensus
  rejudge.py       a run's sets judged by another config's judge
  paper/           the paper's figures, table and prompt listings
tests/             checks of the dataset and of the answer parsing
```

## License

The code is under the repository's MIT License ([LICENSE](../LICENSE)).

`data/evalplus/` derives from [EvalPlus](https://github.com/evalplus/evalplus), which is
under the Apache License 2.0 (a copy is in `data/evalplus/LICENSE-APACHE-2.0`):
`HumanEvalPlus-v0.1.10.jsonl.gz` is its HumanEval+ release, unchanged, itself built on
OpenAI's [HumanEval](https://github.com/openai/human-eval) (MIT License); the programs in
`solutions.jsonl` and `pairs.jsonl` are from its pre-generated Code Llama samples,
normalized as described above; and `scores_all.jsonl.gz` and `test_groups.jsonl` are
computed from the two. The task descriptions in `tasks.jsonl` are HumanEval's.
