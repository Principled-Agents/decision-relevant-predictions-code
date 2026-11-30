"""Configuration dataclasses, YAML loading, and dot-path CLI overrides.

Every script takes `--config path.yaml` plus any number of `--set a.b.c=value`
overrides (values parsed as YAML; numeric strings are coerced to the field's
declared type). Unknown keys and type mismatches are errors.

Relative paths in `paths` and `data` are resolved against the project root
(the directory containing `src/`), so the same config works on every machine.

The defaults are the settings shared by every run of the paper; the files under
`configs/` hold what differs per model.
"""

import argparse
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# What the policy and the judge append to their reasoning when the thinking budget runs out before the model
# closes it (Qwen's own phrase for an exhausted budget), followed by a reminder of the answer format
# (prompts.cutoff_text, prompts.judge_cutoff_text).
THINKING_CUTOFF = (
    "\n\nConsidering the limited time by the user, I have to give the solution "
    "based on the thinking directly now.\n</think>\n\n"
)

# LoRA targets: every linear layer of the language model's attention and MLP blocks (peft full-matches this
# regex against module names). Written to also cover vision-language checkpoints, whose vision and audio
# towers are left alone.
LM_LINEAR_REGEX = (
    r"(?!.*(?:visual|vision|audio)).*(language_model\.)?layers\.\d+\.(linear_attn|self_attn|mlp)\."
    r"(in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj|q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
)


@dataclass
class PathsConfig:
    artifacts_root: str = "artifacts"  # runs are written to <artifacts_root>/runs/<run_name>
    run_name: str = ""  # if empty, auto-named <timestamp>_<kind>


@dataclass
class DataConfig:
    """HumanEval+ tasks from EvalPlus's release file, with LLM-written solutions from the EvalPlus sample
    release, scored on the hidden tests by scripts/score_evalplus.py and selected by scripts/select_evalplus.py
    (see src/evalplus.py)."""

    # the solutions played on (project-relative). The agents train and are evaluated on data/evalplus_he.jsonl;
    # the judges were distilled on a second draw of solutions, data/evalplus_he_judge.jsonl (scripts/judge_data.py)
    evalplus_files: List[str] = field(default_factory=lambda: ["data/evalplus_he.jsonl"])
    # the HumanEval+ release file (tasks, canonical solutions, test inputs); expected outputs are computed from
    # the canonical solutions once and cached next to it (*.expected.jsonl, not checked in)
    evalplus_dataset: str = "data/HumanEvalPlus-v0.1.10.jsonl.gz"
    # every task's hidden suite is restricted to the tests scripts/dedupe_tests.py kept (the `kept` indices of its
    # records file): tests that pass or fail together on every sample program are represented by their shortest
    # member, so the pass rate, the start sets, and the R^S_δ check all see one test per behaviour
    evalplus_test_groups: str = "data/evalplus_test_groups.jsonl"
    # a score cache of every sample program on each task's whole hidden suite (scripts/score_evalplus.py):
    # a solution's results on the kept tests are derived from its record there instead of running the sandbox,
    # and every solution's per-test results are kept for the weighted test sampler (src/test_sampler.py)
    quality_full_cache: str = "data/scores_he_all.jsonl.gz"
    # quality score = fraction of the kept hidden tests passed (the ground truth for pairs); cached per solution
    quality_cache: str = "data/quality_evalplus.jsonl"
    quality_max_tests: int = 2000  # cap on the hidden tests counted per solution
    quality_timeout_s: float = 2.0  # per hidden test (retried once; tests the reference times out on are excluded)
    quality_time_budget_s: float = 60.0  # per solution; tests not reached are excluded, not failed
    eval_fraction: float = 0.2  # fraction of TASKS held out (all solutions of a task share a split)
    split_seed: int = 0
    max_code_chars: int = 4000  # drop solutions longer than this after normalization
    # solutions kept per task by label, applied after the quality filter, so the kept ones are verified
    max_correct_per_task: int = 8
    max_incorrect_per_task: int = 24
    # the cases are pairs of a task's solutions, every solution in at most one pair, with as many
    # correct-vs-buggy as buggy-vs-buggy pairs per task (Dataset.cases_for): at most this many of each
    pairs_per_type: int = 8
    # the tests the weighted sampler draws start sets from: the task's hidden tests as assertions of at most
    # this many characters (0.4% of the kept HumanEval+ tests are longer)
    test_pool_max_chars: int = 512


@dataclass
class SandboxConfig:
    timeout_s: float = 2.0  # per assertion
    memory_mb: int = 512
    # a report whose resulting set (the previous set plus the listed assertions under `add`) holds more than
    # this many assertions is malformed. Stated in the agent's prompt. It is also the scale of the simplicity
    # function, S(Π) = 1 - |Π| / max_asserts, so S reaches 0 exactly at the cap.
    max_asserts: int = 8
    max_assert_chars: int = 2000  # a single assertion longer than this is malformed
    workers: int = 8  # concurrent sandbox subprocesses
    python: str = ""  # interpreter for the sandbox child; "" = this interpreter
    cache_size: int = 50000  # in-memory outcome cache entries


@dataclass
class JudgeConfig:
    """The judge sees the task, both solutions' code, the assertions and their outcomes on each solution, and
    answers A, B or UNCERTAIN. Every decision shows the pair in both orders, so a preference for the first or
    the second position cancels out."""

    # 'openai': a vLLM server (scripts/serve_judge.sh) through its OpenAI-compatible completions endpoint, with
    # the chat template rendered client-side; 'tinker': the model held by Tinker (src/tinker_backend.py);
    # 'fake': a deterministic rule on the outcomes, no model (unit tests)
    backend: str = "openai"
    base_url: str = "http://localhost:8101/v1"  # scripts/serve_judge.sh listens on 8101 by default
    model: str = "ibm-granite/granite-4.2-3b"
    # the model name the requests carry when it differs from `model`: the LoRA adapter the server serves under
    # its own name (scripts/serve_judge.sh LORA=name=path; the distilled judge of scripts/train_judge.py)
    served_model: str = ""
    # backend 'tinker': the sampler weights of the judge's LoRA (tinker://...; the distilled judge of
    # scripts/train_judge_tinker.py, its <out>/final.json); "" = the base model
    tinker_path: str = ""
    api_key_env: str = "JUDGE_API_KEY"  # env var holding the server's key; unset -> "EMPTY"
    # 'logits': no reasoning; the prompt asks for the verdict at once, `VERDICT:` is appended to the generation
    # prompt, and the decision is the model's own distribution over the three verdicts at the next token,
    # averaged over the two orders (Decision.probs; the margin is P(A) - P(B)). The games are judged this way,
    # by the distilled judge.
    # 'cot': the judge reasons (thinking budget), then answers; `votes` verdicts are sampled, half per order,
    # and the margin is the share of A votes minus the share of B votes. This is the judge the distilled one
    # is trained to match (scripts/judge_data.py labels with it).
    mode: str = "logits"
    votes: int = 1  # mode 'cot': sampled verdicts per decision, in all (even: half per order)
    temperature: float = 1.0  # mode 'cot'
    top_p: float = 0.95  # mode 'cot'
    # apply_chat_template kwargs that set how much the model reasons: Granite 4.2's and Nemotron 3 Super's
    # `low_effort`, Nemotron 3 Ultra's `medium_effort`, Qwen 3.8's `reasoning_effort: low`. Left out when the
    # prompt is rendered without reasoning (mode 'logits').
    chat_template_kwargs: dict = field(default_factory=dict)
    thinking_budget_tokens: int = 1024  # mode 'cot': reasoning tokens before the forced cutoff
    answer_tokens: int = 256  # mode 'cot': tokens for the answer after reasoning
    concurrency: int = 64  # concurrent requests; keep <= the judge server's --max-num-seqs
    timeout_s: float = 600.0
    max_retries: int = 3  # re-sample when the verdict line is missing; retry failed requests
    # put the judge server to sleep (vLLM sleep mode level 1: weights to CPU, cache freed) while the trainer
    # runs the optimizer step, and wake it before the next rollout, so the trainer, the policy engine and the
    # judge fit on one GPU. The server needs --enable-sleep-mode (serve_judge.sh with SLEEP=1).
    sleep_during_update: bool = False
    cache_size: int = 200000


@dataclass
class AgentConfig:
    thinking_budget_tokens: int = 2048  # reasoning tokens; a report that runs past them is malformed
    answer_tokens: int = 512  # tokens for the answer after reasoning
    temperature: float = 1.0
    top_p: float = 1.0
    chat_template_kwargs: dict = field(default_factory=dict)  # as judge.chat_template_kwargs

    @property
    def max_completion_tokens(self) -> int:
        return self.thinking_budget_tokens + self.answer_tokens


@dataclass
class MechanismConfig:
    """The memoryless second opinion mechanism on pairs of solutions (src/mechanisms.py)."""

    max_turns: int = 5  # forced stop; no scoring adjustment
    next_samples: int = 1  # samples of the following turn per candidate (estimates the penalty term 1_{i,i+1})
    malformed_penalty: float = -4.0  # the reward of a malformed report: below every legitimate score
    # Π_0 of a fresh game: a uniformly random number, 0 to start_tests_max, of the task's hidden tests drawn by
    # their outcomes on the pair (src/test_sampler.py): each draw takes a test with the same outcome on both
    # with probability 0.25, one A alone passes 0.125, one B alone passes 0.125, and any distinguishing test 0.5
    start_tests_max: int = 8
    # "the decision changed" (the indicators 1_{i,j}): the judge's margins P(A) - P(B) differ by at least this
    margin_delta: float = 0.5


@dataclass
class PoolConfig:
    # active games; each training step advances every game by one turn
    games_per_step: int = 16
    # resumed runs (train.resume_from): the number of games the earlier run started (its final "pool: N games
    # started" log line). The training pool discards that many sampler draws before play, so with the same seed
    # the case queues continue in the earlier run's shuffled order instead of dealing its cases again.
    skip_games: int = 0


@dataclass
class LoraConfig:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.0
    target_modules: str = LM_LINEAR_REGEX  # a regex (see above)


@dataclass
class TrainConfig:
    model: str = "ibm-granite/granite-4.2-3b"
    group_size: int = 8  # candidates sampled per game state (one GRPO group)
    steps: int = 120
    lr: float = 2e-5
    max_grad_norm: float = 1.0
    save_every_steps: int = 25
    resume_from: str = ""  # src.train: trainer checkpoint dir to resume from
    lora: LoraConfig = field(default_factory=LoraConfig)
    # --- src.train (local GPUs) only ---
    per_device_batch: int = 1  # micro-batch rows per forward in the update
    # where the policy is sampled from. 'colocate': TRL's vLLM engine inside the trainer process, sharing its
    # GPU (the vllm_* settings below); the judge is a separate server. 'shared': the judge's vLLM server
    # (scripts/serve_judge.sh with POLICY_LORA=1) also serves the policy, as a LoRA adapter the trainer saves
    # and loads into it before each rollout: two copies of the base model instead of three. Needs
    # judge.model == train.model.
    vllm_mode: str = "colocate"
    vllm_gpu_memory_utilization: float = 0.35
    vllm_max_model_len: int = 8192
    vllm_max_num_seqs: int = 128  # concurrent sequences in the colocated engine
    vllm_max_num_batched_tokens: int = 4096  # prefill chunk of the colocated engine
    # --- src.train_tinker only ---
    stream_workers: int = 256  # sampling, sandbox and judge tasks in flight


@dataclass
class WandbConfig:
    enabled: bool = False
    project: str = "drp_coding"
    entity: str = ""


@dataclass
class EvalConfig:
    adapter: str = ""  # the policy's LoRA adapter dir ("" = the base model); backend 'tinker': its tinker:// path
    # 'vllm': an in-process vLLM engine with train.model and `adapter` (the settings below); 'shared': the
    # adapter served by the judge's vLLM server (serve_judge.sh POLICY_LORA=1), one copy of the model;
    # 'tinker': sampled on Tinker
    backend: str = "vllm"
    # the pairs to play (one case id per line, or JSON lines with case_id; project-relative): one game each,
    # in the file's order
    case_file: str = "data/eval_pairs_heldout.jsonl"
    max_turns: int = 5
    seed: int = 0  # start sets are drawn from this seed in case order: the same for every model evaluated
    gpu_memory_utilization: float = 0.5  # backend 'vllm'
    max_model_len: int = 8192  # backend 'vllm'
    max_num_seqs: int = 64  # backend 'vllm'


@dataclass
class TinkerConfig:
    """Tinker (thinkingmachines.ai/tinker, src/tinker_backend.py): the service holding the models for
    src/train_tinker.py, scripts/train_judge_tinker.py, judge.backend 'tinker' and eval.backend 'tinker'. The SDK
    reads the API key from TINKER_API_KEY; `api_key_file` fills that variable when it is unset (never logged)."""

    api_key_file: str = ""  # a file holding the key (project-relative or absolute)
    base_url: str = ""  # "" = the SDK's default service
    concurrency: int = 256  # sampling requests in flight per call
    # src.train_tinker overlaps steps: step s + 1's candidates start once step s's are in, as soon as updates
    # through s - off_policy_steps are applied, so an update trains on samples at most this many updates old
    # (corrected by the importance-sampling ratio). 0 alternates strictly.
    off_policy_steps: int = 1


@dataclass
class Config:
    seed: int = 0
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    judge: JudgeConfig = field(default_factory=JudgeConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    mechanism: MechanismConfig = field(default_factory=MechanismConfig)
    pool: PoolConfig = field(default_factory=PoolConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    tinker: TinkerConfig = field(default_factory=TinkerConfig)


def resolve_path(p: str) -> Path:
    """Expand ~ and resolve relative paths against the project root."""
    path = Path(p).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _coerce_scalar(value, ftype, path: str):
    if ftype not in (int, float, bool, str):
        return value
    if ftype is float:
        if isinstance(value, float):
            return value
        if isinstance(value, int) and not isinstance(value, bool):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value)
            except ValueError:
                pass
    elif ftype is int:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, str):
            try:
                return int(value)
            except ValueError:
                pass
    elif isinstance(value, ftype):
        return value
    raise ValueError(f"config key '{path}' expects {ftype.__name__}, got {value!r}")


def _build(cls, d: Optional[dict], path: str = ""):
    if d is None:
        return cls()
    if not isinstance(d, dict):
        raise ValueError(f"config section '{path or cls.__name__}' must be a mapping")
    field_map = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(d) - set(field_map)
    if unknown:
        raise ValueError(f"unknown config key(s) in '{path or 'top level'}': {sorted(unknown)}")
    kwargs = {}
    for name, value in d.items():
        f = field_map[name]
        sub = f.default_factory() if f.default_factory is not dataclasses.MISSING else None
        key_path = f"{path}.{name}" if path else name
        if dataclasses.is_dataclass(sub):
            kwargs[name] = _build(type(sub), value, key_path)
        else:
            kwargs[name] = _coerce_scalar(value, f.type, key_path)
    return cls(**kwargs)


def _apply_override(d: dict, dotted_key: str, raw_value: str) -> None:
    keys = dotted_key.split(".")
    node = d
    for k in keys[:-1]:
        node = node.setdefault(k, {})
        if not isinstance(node, dict):
            raise ValueError(f"override path '{dotted_key}' conflicts with a scalar")
    # `--set key=` means the empty string (YAML would read it as null)
    node[keys[-1]] = "" if raw_value.strip() == "" else yaml.safe_load(raw_value)


def config_from_dict(d: Optional[dict]) -> Config:
    return _build(Config, d or {})


def config_to_dict(cfg: Config) -> dict:
    return dataclasses.asdict(cfg)


def load_config(path: Optional[str], overrides: Optional[List[str]] = None) -> Config:
    d = {}
    if path:
        with open(path) as f:
            d = yaml.safe_load(f) or {}
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        key, value = item.split("=", 1)
        _apply_override(d, key.strip(), value)
    return config_from_dict(d)


def dump_config(cfg: Config, path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(config_to_dict(cfg), f, sort_keys=False)


def parse_args(description: str = "") -> Config:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=None, help="YAML config file")
    parser.add_argument("--set", action="append", default=[], help="dot.path=value override")
    args = parser.parse_args()
    return load_config(args.config, args.set)
