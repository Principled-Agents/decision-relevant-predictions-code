"""Tinker (Thinking Machines' training and sampling service, thinkingmachines.ai/tinker) as the model backend.

Tinker hosts the base model and the LoRA weights and does the sampling, the forward-backward passes and the
optimizer steps; everything else (the games, the sandbox, the mechanism reward, the judge prompts) runs here,
unchanged. This module holds what the Tinker code paths share:

  TinkerPolicy  the agent's samples (policy.PolicyBackend: token ids and their log-probs, within the reasoning
                budget), from the latest weights (`set_client` after every update) or a saved checkpoint;
  TinkerJudge   judge.backend 'tinker': the judge's requests (the logits judge's verdict distribution, the
                reasoning judge's votes) against the base model or a LoRA (judge.tinker_path);
  helpers       the API key, clients, stop tokens, and the verdict read-out the distillation shares.

The trainer is src/train_tinker.py, the judge distillation scripts/train_judge_tinker.py, the evaluation
src/evaluate.py with eval.backend 'tinker'. The SDK (`pip install tinker`, 0.30 or later for the one-request
verdict read-out) reads the API key from TINKER_API_KEY; `load_api_key` fills it from tinker.api_key_file.

Tinker has no constrained decoding (vLLM's structured outputs), so the reasoning judge's verdict line is not
constrained: the verdict is parsed from the free answer (judge.max_retries).
"""

import math
import os
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .config import Config, JudgeConfig, TinkerConfig, resolve_path
from .judge import OpenAIJudge, Judge, verdict_continuations
from .policy import ChatTokenizer, PolicyBackend, Raw, Sample
from .prompts import PAIR_VERDICTS, judge_cutoff_text
from .thinking import THINK_CLOSE, THINK_OPEN

# the end-of-turn token of the models' chat format (ChatML), stopped at when the tokenizer has it (Tinker samples on
# past the end of the turn unless told to stop)
END_OF_TURN = ("<|im_end|>",)


def load_api_key(tcfg: TinkerConfig) -> None:
    """Set TINKER_API_KEY from tinker.api_key_file when it is unset (the key is never printed)."""
    if os.environ.get("TINKER_API_KEY") or not tcfg.api_key_file:
        return
    path = resolve_path(tcfg.api_key_file)
    key = path.read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError(f"tinker.api_key_file {path} is empty")
    os.environ["TINKER_API_KEY"] = key


_SERVICE = {}
_SERVICE_LOCK = threading.Lock()


def service_client(tcfg: Optional[TinkerConfig] = None):
    """One tinker.ServiceClient per base URL for the process (it holds the session)."""
    import tinker

    base_url = (tcfg.base_url if tcfg is not None else "") or None
    with _SERVICE_LOCK:
        if base_url not in _SERVICE:
            _SERVICE[base_url] = tinker.ServiceClient(base_url=base_url) if base_url else tinker.ServiceClient()
        return _SERVICE[base_url]


def sampling_client(model_path: str = "", base_model: str = "", tcfg: Optional[TinkerConfig] = None):
    """A SamplingClient on saved sampler weights (a tinker:// path) or, with no path, on `base_model`."""
    svc = service_client(tcfg)
    if model_path:
        return svc.create_sampling_client(model_path=model_path)
    if not base_model:
        raise ValueError("a Tinker sampling client needs a model path or a base model")
    return svc.create_sampling_client(base_model=base_model)


def model_input(ids: Sequence[int]):
    import tinker

    return tinker.ModelInput.from_ints([int(t) for t in ids])


def end_token_ids(chat: ChatTokenizer) -> List[int]:
    """Token ids the sampler stops at to end the turn: the tokenizer's EOS and the end-of-turn
    token when it has it."""
    ids = []
    eos = chat.eos_token_id
    for e in (eos if isinstance(eos, (list, tuple)) else [eos]):
        if e is not None:
            ids.append(int(e))
    vocab = {}
    get = getattr(chat.tok, "get_vocab", None)
    if callable(get):
        try:
            vocab = get()
        except Exception:  # noqa: BLE001
            vocab = {}
    for tok in END_OF_TURN:
        if tok in vocab:
            ids.append(int(vocab[tok]))
    return sorted(set(ids))


def _sample_params(max_tokens: int, temperature: float, top_p: float, stop):
    import tinker

    return tinker.SamplingParams(max_tokens=int(max_tokens), temperature=float(temperature), top_p=float(top_p), stop=stop)


def _as_rows(x) -> list:
    """A response matrix (TensorData, numpy array or nested lists) as nested Python lists."""
    if x is None:
        return []
    for attr in ("to_numpy", "numpy"):
        f = getattr(x, attr, None)
        if callable(f):
            x = f()
            break
    return x.tolist() if hasattr(x, "tolist") else [list(r) for r in x]


def find_after(ids: Sequence[int], pattern: Sequence[int]) -> Optional[int]:
    """The index just past the first occurrence of `pattern` in `ids`, or None."""
    k = len(pattern)
    if k == 0:
        return None
    if k == 1:
        try:
            return list(ids).index(pattern[0]) + 1
        except ValueError:
            return None
    for i in range(len(ids) - k + 1):
        if list(ids[i:i + k]) == list(pattern):
            return i + k
    return None


def split_budgeted(ids: Sequence[int], finish: str, close_ids: Sequence[int], budget: int, answer_tokens: int):
    """How the two-stage sampling (reasoning stopped at the closing tag or cut at `budget`, then the answer capped
    at `answer_tokens`) would have read one sample drawn in a single request of budget + answer_tokens tokens:
      ('closed', c, answer_end, truncated): the reasoning closed within the budget at ids[:c]; the answer is
          ids[c:answer_end], truncated when it did not end within answer_tokens;
      ('ended', n, None, truncated): no closing tag, and the sample ended (or was cut) as stage one would have
          left it: ids[:n] is the whole completion;
      ('over', budget, None, None): the reasoning ran past the budget: stage one would have stopped at ids[:budget]
          and forced the cutoff (when the reasoning had opened; the caller checks).
    Sampling is autoregressive, so a completion continued in the same request has the distribution the second
    request would have given it; only the tokens past a cut are wasted."""
    c = find_after(ids, close_ids)
    if c is not None and c <= budget:
        rest = len(ids) - c
        truncated = rest > answer_tokens or (rest == answer_tokens and finish == "length")
        return "closed", c, c + min(rest, answer_tokens), truncated
    if len(ids) <= budget and finish == "stop":
        return "ended", len(ids), None, False
    return "over", budget, None, None


class TinkerPolicy(PolicyBackend):
    """The agent sampled on Tinker. `client` is a SamplingClient: the trainer's latest weights
    (TrainingClient.save_weights_and_get_sampling_client, swapped in with `set_client` after every update), a saved
    checkpoint, or the base model. Samples come back as token ids with their log-probs, which the trainer's
    importance-sampling ratio divides by. The reasoning budget is PolicyBackend.generate's (stop at the closing
    tag, or at the budget and append the cutoff text, then sample the answer), with the reasoning and the answer
    drawn in one request (split_budgeted): only samples whose reasoning runs past the budget take a second one. The
    same samples in distribution, with one round trip instead of two for most."""

    concurrent_ok = True  # requests to the service: the trainer's streamed steps sample one per candidate

    def __init__(self, chat: ChatTokenizer, agent, client=None, tcfg: Optional[TinkerConfig] = None):
        super().__init__(chat, agent)
        self.client = client
        self.tcfg = tcfg or TinkerConfig()
        self.end_ids = end_token_ids(chat)

    def set_client(self, client) -> None:
        self.client = client

    def generate(self, prompt_ids: List[List[int]], n: int):
        if not prompt_ids or n <= 0:
            return []
        close_ids = self.chat.encode(THINK_CLOSE)
        budget, ans = self.thinking_budget, self.answer_tokens
        raws = self.raw_generate(prompt_ids, n, budget + ans, None)
        samples: List[Optional[Sample]] = [None] * len(raws)
        redo = []  # (sample index, reasoning ids, their log-probs): the cutoff forced, the answer still to sample
        for i, raw in enumerate(raws):
            kind, c, end, truncated = split_budgeted(raw.ids, raw.finish, close_ids, budget, ans)
            lps = raw.logprobs
            if kind == "closed":
                ids = list(raw.ids[:end])
                samples[i] = Sample(ids, None if lps is None else list(lps[:end]), [1] * len(ids), self.chat.decode(ids),
                                    False, truncated, stage1_tokens=c)
                continue
            ids = list(raw.ids[:c])
            part = None if lps is None else list(lps[:c])
            if kind == "ended" or not (self.chat.thinking_open or THINK_OPEN in self.chat.decode(ids)):
                s = self._single(Raw(ids, part, "stop" if kind == "ended" else "length"))
                s.stage1_tokens = len(ids)
                samples[i] = s
            else:
                redo.append((i, ids, part))
        if redo:
            answers = self.raw_generate([prompt_ids[i // n] + ids + self.cutoff_ids for i, ids, _ in redo], 1, ans, None)
            for (i, ids, part), s2 in zip(redo, answers):
                forced = list(self.cutoff_ids)
                full = ids + forced + list(s2.ids)
                lps = None if part is None or s2.logprobs is None else part + [0.0] * len(forced) + list(s2.logprobs)
                samples[i] = Sample(full, lps, [1] * len(ids) + [0] * len(forced) + [1] * len(s2.ids), self.chat.decode(full),
                                    True, s2.finish == "length", stage1_tokens=len(ids))
        return samples

    def raw_generate(self, prompt_ids, n, max_tokens, stop):
        if stop:
            raise ValueError("TinkerPolicy samples the reasoning and the answer in one request: it takes no stop strings")
        if not prompt_ids or n <= 0:
            return []
        if self.client is None:
            raise RuntimeError("TinkerPolicy: no sampling client yet")
        params = _sample_params(max_tokens, self.temperature, self.top_p, list(self.end_ids) or None)
        raws: List[Raw] = []
        step = max(1, self.tcfg.concurrency)
        for lo in range(0, len(prompt_ids), step):  # requests in flight at once
            chunk = prompt_ids[lo:lo + step]
            futures = [self.client.sample(prompt=model_input(p), num_samples=n, sampling_params=params) for p in chunk]
            for fut in futures:
                seqs = list(fut.result().sequences)
                if len(seqs) != n:
                    raise RuntimeError(f"tinker returned {len(seqs)} samples for {n}")
                for s in seqs:
                    ids, lps = list(s.tokens), s.logprobs
                    if lps is not None:
                        lps = [float(x) if x is not None else float("nan") for x in lps]
                    raws.append(Raw(ids, lps, "length" if s.stop_reason == "length" else "stop"))
        return raws


class TinkerJudge(OpenAIJudge):
    """judge.backend 'tinker': the judge model on Tinker, the base model judge.model or the LoRA whose sampler
    weights judge.tinker_path names (the distilled judge). Everything but the transport is OpenAIJudge's: the
    prompts, both orders, the cache, the concurrency (judge.concurrency threads, one request each).

    Mode 'logits' reads P(A), P(B), P(UNCERTAIN) at the first token where ` A`, ` B` and ` UNCERTAIN` differ,
    after the no-reasoning prompt ending in `VERDICT:` (judge.judge_direct_prefix): one request per order scores
    the three tokens at that position (target prompt log-probs, SDK >= 0.30). Mode 'cot' samples the votes within
    the reasoning budget, the reasoning and the answer in one request; Tinker has no constrained decoding, so the
    answer is free text."""

    def __init__(self, cfg: JudgeConfig, cache_path: Optional[Path] = None, chat=None, timeout_s: float = 2.0,
                 client=None, tcfg: Optional[TinkerConfig] = None):
        Judge.__init__(self, cfg, cache_path, timeout_s)
        if chat is None:
            raise ValueError("judge.backend 'tinker' needs a ChatTokenizer for the judge model")
        if cfg.mode not in ("cot", "logits"):
            raise ValueError(f"unknown judge.mode {cfg.mode!r}; expected 'cot' or 'logits'")
        if cfg.mode != "logits" and cfg.votes % 2:
            raise ValueError(f"judge.mode 'cot' needs an even judge.votes (half per order), got {cfg.votes}")
        self.chat = chat
        self.tcfg = tcfg or TinkerConfig()
        self.end_ids = end_token_ids(chat)
        self.client = client or sampling_client(cfg.tinker_path, cfg.model, self.tcfg)

    # the server has no sleep mode
    def is_sleeping(self) -> bool:
        return False

    def sleep(self) -> None:
        pass

    def wake(self) -> None:
        pass

    def _completions(self, prompt: str, n: int, max_tokens: int) -> List[Tuple[str, str]]:
        params = _sample_params(max_tokens, self.cfg.temperature, self.cfg.top_p, list(self.end_ids) or None)
        resp = self.client.sample(prompt=model_input(self.chat.encode(prompt)), num_samples=n, sampling_params=params).result()
        self.stats["requests"] += 1
        return [(self.chat.decode(list(s.tokens)), s.stop_reason) for s in resp.sequences]

    def _sample_budgeted(self, messages: List[dict], n: int) -> List[Tuple[str, bool, bool, bool]]:
        """OpenAIJudge's reasoning budget, with the reasoning and the answer of all n votes drawn in one request
        (split_budgeted): only votes whose reasoning runs past the budget take a second."""
        prompt = self.chat.render(messages, enable_thinking=True)
        thinking_open = self.chat.thinking_open
        budget, ans = self.cfg.thinking_budget_tokens, self.cfg.answer_tokens
        close_ids = self.chat.encode(THINK_CLOSE)
        params = _sample_params(budget + ans, self.cfg.temperature, self.cfg.top_p, list(self.end_ids) or None)
        resp = self.client.sample(prompt=model_input(self.chat.encode(prompt)), num_samples=n, sampling_params=params).result()
        self.stats["requests"] += 1
        out = []
        for s in resp.sequences:
            ids = list(s.tokens)
            kind, c, end, truncated = split_budgeted(ids, s.stop_reason, close_ids, budget, ans)
            if kind == "closed":
                out.append((self.chat.decode(ids[:end]), thinking_open, False, truncated))
            elif kind == "ended" or not (thinking_open or THINK_OPEN in self.chat.decode(ids[:c])):
                out.append((self.chat.decode(ids[:c]), thinking_open, False, kind != "ended"))
            else:  # past the budget: cut there, force the cutoff, sample the answer
                prefix = self.chat.decode(ids[:c]) + judge_cutoff_text()
                answer, f2 = self._completions(prompt + prefix, 1, ans)[0]
                out.append((prefix + answer, thinking_open, True, f2 == "length"))
        return out

    def verdict_logprobs(self, prefix: str) -> Dict[str, float]:
        prefix_ids, conts, start = verdict_continuations(self.chat, prefix)
        common = start - len(prefix_ids)
        firsts = [conts[v][common] for v in PAIR_VERDICTS]
        lps = read_token_logprobs(self.client, prefix_ids + conts[PAIR_VERDICTS[0]][:common + 1], start, firsts)
        self.stats["requests"] += 1
        return dict(zip(PAIR_VERDICTS, lps))


def read_token_logprobs(client, ids: List[int], position: int, tokens: Sequence[int]) -> List[float]:
    """log p(t | ids[:position]) for each t in `tokens`, from one request: the prompt `ids` (which must reach
    `position`) with target prompt log-probs at that position (SamplingClient.sample's target_prompt_logprobs,
    SDK >= 0.30: an int64 [len(ids) - 1, K] matrix whose row i is scored at position i + 1). The matrix is sparse
    (CSR) with only that row stored: the service scores every stored cell and rejects negative ids."""
    import tinker

    if not 0 < position < len(ids):
        raise ValueError(f"position {position} is outside the prompt of {len(ids)} tokens")
    nrows, k, row = len(ids) - 1, len(tokens), position - 1
    targets = tinker.TensorData(data=[int(t) for t in tokens], dtype="int64", shape=[nrows, k],
                                sparse_crow_indices=[0] * (row + 1) + [k] * (nrows - row),
                                sparse_col_indices=list(range(k)))
    resp = client.sample(prompt=model_input(ids), num_samples=1,
                         sampling_params=tinker.SamplingParams(max_tokens=1, temperature=1.0),
                         target_prompt_logprobs=targets).result()
    rows = _as_rows(getattr(resp, "target_prompt_logprobs", None))
    if len(rows) < position:
        raise RuntimeError("tinker returned no target prompt log-probs (the SDK needs to be 0.30 or later)")
    out = [float(x) for x in rows[position - 1][:len(tokens)]]
    if any(math.isnan(x) for x in out):
        raise RuntimeError(f"tinker returned NaN target log-probs at position {position}")
    return out


def tinker_policy_for(cfg: Config, chat: ChatTokenizer, model_path: str = ""):
    """TinkerPolicy on saved sampler weights, or on the base model train.model when `model_path` is empty."""
    return TinkerPolicy(chat, cfg.agent, sampling_client(model_path, cfg.train.model, cfg.tinker), cfg.tinker)
