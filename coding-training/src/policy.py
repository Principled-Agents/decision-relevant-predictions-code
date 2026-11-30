"""Policy generation backends, chat-prompt tokenization, and the thinking
budget.

All backends implement `raw_generate(prompt_ids, n, max_tokens, stop)`:
n raw continuations per prompt (prompt-major) with per-token log-probs when
available and how each one finished ("stop" or "length").

`generate(prompt_ids, n)` adds the thinking budget on top: reasoning is
sampled first up to the closing think tag (`</think>`) and at most
`thinking_budget` tokens; if the budget runs out before the closing tag, the
cutoff text (prompts.cutoff_text: "I have to give the solution ... now.
</think>") is appended, and the answer is then sampled with at most
`answer_tokens`. The returned Sample carries the whole completion, a mask
that is 0 on the forced cutoff tokens (they were not sampled, so TRL must not
train on them, passed to the trainer as `env_mask`), and whether either stage
was cut.

  TRLPolicy    inside training (train.vllm_mode 'colocate'): the trainer's
               own vLLM engine, after TRL's weight sync.
  SharedServerPolicy  the policy as a LoRA adapter on the judge's vLLM server:
               training with train.vllm_mode 'shared' (reloaded every step)
               and evaluation with eval.backend 'shared'.
  VLLMPolicy   standalone vLLM (evaluation with eval.backend 'vllm'),
               optionally with a LoRA adapter.
  FakePolicy   scripted completions for unit tests.

The policy held by Tinker is tinker_backend.TinkerPolicy.
"""

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

from .config import AgentConfig
from .prompts import cutoff_text
from .thinking import THINK_CLOSE, THINK_OPEN


class ChatTokenizer:
    """Chat templating + encode/decode on top of a HF tokenizer (or a test
    double exposing apply_chat_template / __call__ / decode)."""

    def __init__(self, tokenizer, enable_thinking: bool = True, chat_template_kwargs: Optional[dict] = None):
        self.tok = tokenizer
        self.enable_thinking = enable_thinking
        self.chat_template_kwargs = dict(chat_template_kwargs or {})  # e.g. Granite's low_effort
        # True when the rendered generation prompt ends with the opening think
        # tag, so completions carry only the closing tag.
        self.thinking_open = False
        # The closing tag as a single token id (vLLM can stop on it; None when it
        # is not one token, as in the char-level test doubles).
        close_ids = self.encode(THINK_CLOSE)
        self.close_token_id: Optional[int] = close_ids[0] if len(close_ids) == 1 else None
        # Think tags that are special tokens of the tokenizer must survive
        # decoding; every other special token is dropped, as skip_special_tokens
        # would. Empty when the tags are ordinary tokens: then decoding is the
        # plain skip_special_tokens=True.
        specials = set(getattr(tokenizer, "all_special_tokens", None) or [])
        # tokens added as special but not among the named ones: decode drops them too
        added = getattr(tokenizer, "added_tokens_decoder", None)
        if isinstance(added, dict):
            specials.update(t.content for t in added.values() if getattr(t, "special", False) and getattr(t, "content", None))
        in_tags = set()
        if specials and hasattr(tokenizer, "convert_ids_to_tokens"):
            for tag in (THINK_OPEN, THINK_CLOSE):
                in_tags.update(t for t in tokenizer.convert_ids_to_tokens(self.encode(tag)) if t in specials)
        self.keeps_special_tokens = bool(in_tags)
        self._drop = sorted(specials - in_tags, key=len, reverse=True) if in_tags else []

    # template kwargs that only set how much to reason (Granite 4.2's and Nemotron 3 Super's low_effort,
    # Nemotron 3 Ultra's medium_effort, Qwen 3.8's reasoning_effort); dropped when a prompt is
    # rendered without thinking, where Granite's and Nemotron's templates would still stamp
    # `{reasoning effort: low}` / `{reasoning effort: efficient}` on the user turn
    EFFORT_KWARGS = ("low_effort", "medium_effort", "reasoning_effort")

    def render(self, messages: List[dict], enable_thinking: Optional[bool] = None) -> str:
        """The generation prompt for `messages`. `enable_thinking` overrides the
        tokenizer's setting for this call (the judge's no-reasoning mode); with
        thinking off, the effort kwargs are left out."""
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        thinking = self.enable_thinking if enable_thinking is None else enable_thinking
        if thinking is not None:
            kwargs["enable_thinking"] = thinking
        kwargs.update({k: v for k, v in self.chat_template_kwargs.items() if thinking is not False or k not in self.EFFORT_KWARGS})
        text = self.tok.apply_chat_template(messages, **kwargs)
        self.thinking_open = text.rstrip().endswith(THINK_OPEN)
        return text

    def encode(self, text: str) -> List[int]:
        return list(self.tok(text, add_special_tokens=False)["input_ids"])

    def prompt_ids(self, messages: List[dict]) -> List[int]:
        return self.encode(self.render(messages))

    def decode(self, ids: Sequence[int]) -> str:
        if not self.keeps_special_tokens:
            return self.tok.decode(list(ids), skip_special_tokens=True)
        return self.clean(self.tok.decode(list(ids), skip_special_tokens=False))

    def clean(self, text: str) -> str:
        """Text decoded with special tokens kept (e.g. a vLLM server response
        with skip_special_tokens=false), with every special token outside the
        thinking tags removed."""
        for s in self._drop:
            text = text.replace(s, "")
        return text

    def cutoff_ids(self, text: str) -> List[int]:
        """Token ids of a forced cutoff text."""
        return self.encode(text)

    @property
    def eos_token_id(self):
        return getattr(self.tok, "eos_token_id", None)


@dataclass
class Raw:
    ids: List[int]
    logprobs: Optional[List[float]]
    finish: str  # "stop" (EOS or stop string) | "length"


@dataclass
class Sample:
    ids: List[int]
    logprobs: Optional[List[float]]
    mask: List[int]  # 1 = sampled by the policy, 0 = forced cutoff text
    text: str
    thinking_truncated: bool = False  # reasoning hit the budget; cutoff forced
    answer_truncated: bool = False  # answer hit answer_tokens
    stage1_tokens: int = 0


class PolicyBackend:
    # whether generate() may be called from several threads at once (streamed steps, rollout.TurnCollector.begin_step):
    # a server or Tinker behind it takes concurrent requests; an in-process engine does not
    concurrent_ok = False

    def __init__(self, chat: ChatTokenizer, agent: AgentConfig):
        self.chat = chat
        self.thinking_budget = agent.thinking_budget_tokens
        self.answer_tokens = agent.answer_tokens
        self.cutoff_ids = chat.cutoff_ids(cutoff_text())
        self.temperature = agent.temperature
        self.top_p = agent.top_p

    def raw_generate(self, prompt_ids: List[List[int]], n: int, max_tokens: int,
                     stop: Optional[List[str]]) -> List[Raw]:
        raise NotImplementedError

    def generate(self, prompt_ids: List[List[int]], n: int) -> List[Sample]:
        """n samples per prompt (prompt-major)."""
        if not prompt_ids or n <= 0:
            return []
        stage1 = self.raw_generate(prompt_ids, n, self.thinking_budget, [THINK_CLOSE])
        prompts2: List[List[int]] = []
        plan = []  # (stage1 index, forced cutoff?, needs stage 2?)
        for i, raw in enumerate(stage1):
            text = self.chat.decode(raw.ids)
            prompt = prompt_ids[i // n]
            if THINK_CLOSE in text:
                prompts2.append(prompt + raw.ids)
                plan.append((i, False, True))
            elif raw.finish == "length" and (self.chat.thinking_open or THINK_OPEN in text):
                prompts2.append(prompt + raw.ids + self.cutoff_ids)
                plan.append((i, True, True))
            else:  # ended without reasoning tags: take it as the whole answer
                plan.append((i, False, False))
        stage2 = self.raw_generate(prompts2, 1, self.answer_tokens, None) if prompts2 else []
        samples: List[Sample] = []
        j = 0
        for i, forced, needs2 in plan:
            raw = stage1[i]
            if not needs2:
                s = self._single(raw)
                s.stage1_tokens = len(raw.ids)
                samples.append(s)
                continue
            s2 = stage2[j]
            j += 1
            forced_ids = self.cutoff_ids if forced else []
            ids = raw.ids + forced_ids + s2.ids
            mask = [1] * len(raw.ids) + [0] * len(forced_ids) + [1] * len(s2.ids)
            logprobs = None
            if raw.logprobs is not None and s2.logprobs is not None:
                logprobs = raw.logprobs + [0.0] * len(forced_ids) + s2.logprobs
            samples.append(Sample(ids, logprobs, mask, self.chat.decode(ids), forced, s2.finish == "length",
                                  stage1_tokens=len(raw.ids)))
        return samples

    def _single(self, raw: Raw) -> Sample:
        return Sample(list(raw.ids), raw.logprobs, [1] * len(raw.ids), self.chat.decode(raw.ids),
                      False, raw.finish == "length")


class TRLPolicy(PolicyBackend):
    """Generation through the trainer's colocated vLLM engine: TRL syncs
    weights before calling `rollout_func`, so the engine holds the current
    policy."""

    def __init__(self, trainer, chat: ChatTokenizer, agent: AgentConfig):
        super().__init__(chat, agent)
        self.trainer = trainer

    def raw_generate(self, prompt_ids, n, max_tokens, stop):
        if not prompt_ids:
            return []
        from vllm import SamplingParams

        vg = self.trainer.vllm_generation
        if getattr(vg, "enable_sleep_mode", False):
            vg.llm.wake_up(tags=["kv_cache"])
        sp = SamplingParams(
            n=n, max_tokens=max_tokens, logprobs=0,
            temperature=vg.temperature, top_p=vg.top_p, top_k=vg.top_k,
            min_p=0.0 if vg.min_p is None else vg.min_p, repetition_penalty=vg.repetition_penalty,
            **vllm_stop_kwargs(self.chat, stop),
        )
        outs = vg.llm.generate([{"prompt_token_ids": ids} for ids in prompt_ids], sampling_params=sp, use_tqdm=False)
        raws = []
        for out in outs:
            for o in out.outputs:
                ids = list(o.token_ids)
                lps = None
                if o.logprobs:
                    lps = [o.logprobs[k][tid].logprob for k, tid in enumerate(ids)]
                raws.append(Raw(ids, lps, "length" if o.finish_reason == "length" else "stop"))
        return raws


class SharedServerPolicy(PolicyBackend):
    """train.vllm_mode 'shared': the policy is a LoRA adapter served by the
    judge's vLLM server (scripts/serve_judge.sh with POLICY_LORA=1), so one
    copy of the base model serves both the judge (its own LoRA) and the
    policy, and the trainer holds the only other copy.

    `sync(model, step)` saves the trainer's adapter (the LoRA weights only, a
    few hundred MB at most) and loads it into the server under a new name,
    `policy-<step>`: a new name is a new LoRA id in vLLM, so the prefix cache
    never serves blocks computed with an older adapter; the previous name is
    then unloaded and its directory deleted (the `keep` most recent are kept,
    since vLLM may reload an evicted adapter from its path). `raw_generate`
    samples from the current adapter through /v1/completions with the prompt
    as token ids, returning the sampled token ids and their log-probs (for
    TRL's importance-sampling correction, as the colocated engine does)."""

    concurrent_ok = True  # HTTP requests

    def __init__(self, base_url: str, chat: ChatTokenizer, agent: AgentConfig, adapter_dir, wake=None,
                 timeout_s: float = 3600.0, keep: int = 2, api_key: str = "EMPTY", transport=None):
        super().__init__(chat, agent)
        import httpx
        from pathlib import Path

        base = base_url.rstrip("/")
        self.base_url = base if base.endswith("/v1") else base + "/v1"
        # room for more requests in flight than httpx's default 100 connections
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout_s, transport=transport,  # transport: tests
                                    limits=httpx.Limits(max_connections=512, max_keepalive_connections=128))
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self.adapter_dir = Path(adapter_dir)
        self.wake = wake  # called before loading (the server sleeps during the optimizer step)
        self.keep = max(1, keep)
        self.served: Optional[str] = None  # the adapter name requests use
        self._loaded: List[tuple] = []  # (name, path), oldest first

    def _post(self, path: str, body: dict):
        resp = self._client.post(path, json=body, headers=self._headers)
        if resp.status_code >= 400:
            raise RuntimeError(f"policy server {path} failed ({resp.status_code}): {resp.text[:500]}")
        return resp

    def sync(self, model, step: int) -> str:
        """Save `model`'s adapter and serve it as `policy-<step>`."""
        import shutil
        import time

        from .utils import get_logger

        name = f"policy-{step}"
        if name == self.served:
            return name
        t0 = time.perf_counter()
        path = (self.adapter_dir / f"step_{step}").resolve()
        model.save_pretrained(str(path))
        if self.wake is not None:
            self.wake()
        self._post("/load_lora_adapter", {"lora_name": name, "lora_path": str(path)})
        old, self.served = self.served, name
        self._loaded.append((name, path))
        if old is not None:
            self._post("/unload_lora_adapter", {"lora_name": old})
        while len(self._loaded) > self.keep:
            _, stale = self._loaded.pop(0)
            shutil.rmtree(stale, ignore_errors=True)
        get_logger().info("policy adapter %s served (%.1fs)", name, time.perf_counter() - t0)
        return name

    def serve(self, path=None, base_model: str = "", name: str = "") -> str:
        """eval.backend 'shared': serve a saved adapter (a checkpoint's LoRA) under `name` (default
        `policy-<its directory name>`, so each checkpoint has its own LoRA id and prefix-cache blocks), or, with no
        path, the base model itself, which the server serves under `base_model` (serve_judge.sh's
        --served-model-name). A name the server already has is unloaded first (a rerun on the same server)."""
        from pathlib import Path

        from .utils import get_logger

        if not path:
            if not base_model:
                raise ValueError("SharedServerPolicy.serve: neither an adapter path nor the base model's served name")
            self.served = base_model
            get_logger().info("policy: the base model %s on the shared server", base_model)
            return self.served
        path = Path(path).resolve()
        name = name or f"policy-{path.name}"
        if self.wake is not None:
            self.wake()
        try:
            self._post("/unload_lora_adapter", {"lora_name": name})
        except RuntimeError:
            pass  # not loaded: the usual case
        self._post("/load_lora_adapter", {"lora_name": name, "lora_path": str(path)})
        self.served = name
        get_logger().info("policy: adapter %s served as %s on the shared server", path, name)
        return name

    def raw_generate(self, prompt_ids, n, max_tokens, stop):
        if not prompt_ids:
            return []
        if self.served is None:
            raise RuntimeError("SharedServerPolicy: no adapter loaded yet (sync or serve before generating)")
        body = {"model": self.served, "prompt": [list(p) for p in prompt_ids], "n": n, "max_tokens": max_tokens,
                "temperature": self.temperature, "top_p": self.top_p, "logprobs": 0, "return_token_ids": True,
                **vllm_stop_kwargs(self.chat, stop)}
        choices = sorted(self._post("/completions", body).json()["choices"], key=lambda c: c["index"])
        if len(choices) != len(prompt_ids) * n:
            raise RuntimeError(f"policy server returned {len(choices)} choices for {len(prompt_ids)}x{n}")
        raws = []
        for c in choices:
            ids = list(c["token_ids"])
            lps = (c.get("logprobs") or {}).get("token_logprobs")
            if lps is not None:
                lps = [float(x) if x is not None else float("nan") for x in lps]
                if len(lps) != len(ids):
                    raise RuntimeError(f"policy server returned {len(lps)} log-probs for {len(ids)} tokens")
            raws.append(Raw(ids, lps, "length" if c.get("finish_reason") == "length" else "stop"))
        return raws


def vllm_stop_kwargs(chat: ChatTokenizer, stop: Optional[List[str]]) -> dict:
    """SamplingParams kwargs for `stop`. A stop that is exactly the closing think
    tag becomes a stop on its token id: cheaper than string matching, and the
    only way when the tag is a special token, since vLLM matches stop strings on
    text with special tokens skipped. include_stop_str_in_output keeps the stop
    token in the returned ids in both cases."""
    if not stop:
        return {}
    if stop == [THINK_CLOSE] and chat.close_token_id is not None:
        return {"stop_token_ids": [chat.close_token_id], "include_stop_str_in_output": True}
    return {"stop": list(stop), "include_stop_str_in_output": True}


class VLLMPolicy(PolicyBackend):
    def __init__(self, model: str, chat: ChatTokenizer, agent: AgentConfig, adapter: str = "",
                 gpu_memory_utilization: float = 0.5, max_model_len: int = 8192, seed: int = 0,
                 max_num_seqs: int = 64):
        super().__init__(chat, agent)
        from vllm import LLM

        # prefix caching lets the answer stage of the two-stage generation reuse the prompt + reasoning prefix
        # instead of prefilling it again
        self.llm = LLM(
            model=model, enable_lora=bool(adapter), max_lora_rank=64,
            gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len, seed=seed,
            max_num_seqs=max_num_seqs, dtype="bfloat16", enable_prefix_caching=True,
        )
        self.lora_request = None
        if adapter:
            from vllm.lora.request import LoRARequest

            self.lora_request = LoRARequest("policy", 1, adapter)

    def raw_generate(self, prompt_ids, n, max_tokens, stop):
        from vllm import SamplingParams

        sp = SamplingParams(n=n, max_tokens=max_tokens, temperature=self.temperature, top_p=self.top_p,
                            **vllm_stop_kwargs(self.chat, stop))
        outs = self.llm.generate([{"prompt_token_ids": ids} for ids in prompt_ids], sampling_params=sp,
                                 lora_request=self.lora_request, use_tqdm=False)
        return [Raw(list(o.token_ids), None, "length" if o.finish_reason == "length" else "stop")
                for out in outs for o in out.outputs]


class FakePolicy(PolicyBackend):
    """Scripted policy for tests: `script(prompt_text, sample_index) -> text`.
    One token per character (see tests.conftest.CharTokenizer), truncated to
    max_tokens and cut after the first stop string."""

    concurrent_ok = True

    def __init__(self, chat: ChatTokenizer, agent: AgentConfig, script: Callable[[str, int], str]):
        super().__init__(chat, agent)
        self.script = script
        self.n_generated = 0

    def raw_generate(self, prompt_ids, n, max_tokens, stop):
        out = []
        for ids in prompt_ids:
            prompt_text = self.chat.decode(ids)
            for k in range(n):
                text = self.script(prompt_text, k)
                finish = "stop"
                if stop:
                    for s in stop:
                        if s in text:
                            text = text[: text.index(s) + len(s)]
                tids = self.chat.encode(text)
                if len(tids) > max_tokens:
                    tids = tids[:max_tokens]
                    finish = "length"
                out.append(Raw(tids, None, finish))
                self.n_generated += 1
        return out
