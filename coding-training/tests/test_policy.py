import types

from src.config import AgentConfig
from src.policy import ChatTokenizer, FakePolicy
from src.prompts import cutoff_text
from src.thinking import THINK_CLOSE, THINK_OPEN
from tests.conftest import CharTokenizer, ThinkOpenTokenizer
from tests.test_thinking import ThinkTokenTokenizer


def make(script, budget=30, answer=40, open_think=True):
    tok = ThinkOpenTokenizer() if open_think else CharTokenizer()
    chat = ChatTokenizer(tok)
    agent = AgentConfig(thinking_budget_tokens=budget, answer_tokens=answer)
    pol = FakePolicy(chat, agent, script)
    ids = chat.prompt_ids([{"role": "user", "content": "q"}])
    return pol, chat, ids


def test_thinking_closes_within_budget():
    def script(prompt, k):
        return "\nVERDICT-ish answer" if "</think>" in prompt else "short thought</think>"

    pol, chat, ids = make(script)
    (s,) = pol.generate([ids], 1)
    assert s.text == "short thought</think>\nVERDICT-ish answer"
    assert s.mask == [1] * len(s.ids) and not s.thinking_truncated and s.stage1_tokens == len("short thought</think>")
    assert s.ids == chat.encode(s.text) and s.logprobs is None and pol.n_generated == 2


def test_thinking_budget_forces_cutoff():
    def script(prompt, k):
        return " answer" if "</think>" in prompt else "x" * 100

    pol, chat, ids = make(script, budget=30)
    (s,) = pol.generate([ids], 1)
    forced = cutoff_text()  # the cutoff phrase with the answer format restated, closing the think block
    assert s.thinking_truncated and s.text == "x" * 30 + forced + " answer"
    assert s.mask == [1] * 30 + [0] * len(forced) + [1] * len(" answer")
    assert len(s.ids) == len(s.mask) and s.stage1_tokens == 30 and not s.answer_truncated
    assert pol.cutoff_ids == chat.encode(forced) == chat.cutoff_ids(forced)


def test_answer_truncation_flag():
    def script(prompt, k):
        return "y" * 100 if "</think>" in prompt else "t</think>"

    pol, chat, ids = make(script, answer=10)
    (s,) = pol.generate([ids], 1)
    assert s.answer_truncated and s.text.endswith("y" * 10)


def test_eos_without_tags_is_complete():
    pol, chat, ids = make(lambda p, k: "ACTION: done", open_think=False)  # the model skips the tags
    (s,) = pol.generate([ids], 1)
    assert s.text == "ACTION: done" and not s.thinking_truncated and pol.n_generated == 1
    assert s.mask == [1] * len(s.ids) and s.stage1_tokens == len(s.ids) and not s.answer_truncated
    # cut at the budget without having opened a think block: nothing is forced, the completion stands as it is
    pol, chat, ids = make(lambda p, k: "z" * 100, budget=30, open_think=False)
    (s,) = pol.generate([ids], 1)
    assert s.text == "z" * 30 and not s.thinking_truncated and s.answer_truncated and pol.n_generated == 1


def test_prompt_major_order():
    pol, chat, ids = make(lambda p, k: f"k{k}", open_think=False)
    ids2 = chat.prompt_ids([{"role": "user", "content": "other"}])
    s = pol.generate([ids, ids2], 2)
    assert [x.text for x in s] == ["k0", "k1", "k0", "k1"]
    assert pol.generate([], 2) == [] and pol.generate([ids], 0) == []


def test_samples_of_a_group_take_their_own_paths():
    """One prompt, three samples: reasoning closed, reasoning cut at the budget, and an answer without reasoning;
    the answer stage continues each from its own prefix, in order."""
    def script(prompt, k):
        if prompt.endswith("closed</think>"):
            return "ACTION: done"
        if THINK_CLOSE in prompt.split(THINK_OPEN)[-1]:  # after the forced cutoff
            return "ACTION: new"
        return ["closed</think>", "w" * 100, "ACTION: add"][k]

    class Recording(FakePolicy):  # keeps each stage's stop
        def raw_generate(self, prompt_ids, n, max_tokens, stop):
            self.stops = getattr(self, "stops", []) + [stop]
            return super().raw_generate(prompt_ids, n, max_tokens, stop)

    chat = ChatTokenizer(ThinkOpenTokenizer())
    pol = Recording(chat, AgentConfig(thinking_budget_tokens=20, answer_tokens=40), script)
    a, b, c = pol.generate([chat.prompt_ids([{"role": "user", "content": "q"}])], 3)
    assert a.text == "closed</think>ACTION: done" and not a.thinking_truncated
    assert b.text == "w" * 20 + cutoff_text() + "ACTION: new" and b.thinking_truncated and b.mask.count(0) == len(cutoff_text())
    assert c.text == "ACTION: add" and not c.thinking_truncated and c.stage1_tokens == len("ACTION: add")
    assert pol.stops == [[THINK_CLOSE], None]  # the reasoning stops at the closing tag; the answer runs to its end


# -- special tokens ----------------------------------------------------------------------------------------------

class SpecialTagTokenizer(ThinkTokenTokenizer):
    """Tokenizer double whose think tags are special tokens, next to an end-of-turn token: decoding with special
    tokens skipped would lose the tags."""

    TAGS = {THINK_OPEN: 1, THINK_CLOSE: 2, "<|im_end|>": 3}
    all_special_tokens = list(TAGS)

    def convert_ids_to_tokens(self, ids):
        inv = {v: k for k, v in self.TAGS.items()}
        return [inv.get(i, chr(i - 4) if i >= 4 else "") for i in ids]

    def decode(self, ids, skip_special_tokens=True):
        inv = {v: k for k, v in self.TAGS.items()}
        return "".join(("" if skip_special_tokens else inv[i]) if i in inv else chr(i - 4) for i in ids)


def test_think_tags_that_are_special_tokens_survive_decoding():
    chat = ChatTokenizer(SpecialTagTokenizer())
    assert chat.keeps_special_tokens and chat.close_token_id == 2
    ids = chat.encode("a</think>b<|im_end|>")
    assert chat.decode(ids) == "a</think>b"  # the tags kept, the other special token dropped
    assert chat.clean("a</think>b<|im_end|>") == "a</think>b"
    # tags that are ordinary tokens: plain decoding, nothing to clean
    plain = ChatTokenizer(ThinkTokenTokenizer())
    assert not plain.keeps_special_tokens and plain.clean("a<|im_end|>") == "a<|im_end|>"
    assert plain.decode(plain.encode("a</think>b")) == "a</think>b"

    class AddedOnly(SpecialTagTokenizer):  # special tokens the tokenizer does not name, only marks among its added tokens
        all_special_tokens = ["<|im_end|>"]
        added_tokens_decoder = {i: types.SimpleNamespace(content=t, special=True) for t, i in SpecialTagTokenizer.TAGS.items()}

    chat = ChatTokenizer(AddedOnly())
    assert chat.keeps_special_tokens and chat.decode(chat.encode("x</think>y<|im_end|>")) == "x</think>y"


# -- train.vllm_mode 'shared': the policy as a LoRA adapter on the judge's server ------------------------------

class _Saver:
    """Stands in for a PeftModel: save_pretrained writes an adapter file."""

    def save_pretrained(self, path):
        import os

        os.makedirs(path, exist_ok=True)
        open(os.path.join(path, "adapter_config.json"), "w").write("{}")


def _shared_policy(tmp_path, handler, **kw):
    import httpx

    from src.policy import SharedServerPolicy

    chat = ChatTokenizer(CharTokenizer())
    agent = AgentConfig(thinking_budget_tokens=10, answer_tokens=20, temperature=0.7, top_p=0.9)
    return SharedServerPolicy("http://srv:8001/v1", chat, agent, tmp_path / "adapters",
                              transport=httpx.MockTransport(handler), **kw), chat


def test_shared_policy_sync_loads_a_new_name_each_step_and_unloads_the_last(tmp_path):
    import json

    import httpx

    calls, wakes = [], []

    def handler(request):
        calls.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, text="ok")

    pol, _ = _shared_policy(tmp_path, handler, wake=lambda: wakes.append(1), keep=2)
    for step in (0, 0, 1, 2):  # the repeated step is a no-op
        pol.sync(_Saver(), step)
    assert pol.served == "policy-2" and len(wakes) == 3
    assert [(p, b.get("lora_name")) for p, b in calls] == [
        ("/v1/load_lora_adapter", "policy-0"),
        ("/v1/load_lora_adapter", "policy-1"), ("/v1/unload_lora_adapter", "policy-0"),
        ("/v1/load_lora_adapter", "policy-2"), ("/v1/unload_lora_adapter", "policy-1")]
    assert calls[0][1]["lora_path"] == str((tmp_path / "adapters" / "step_0").resolve())
    assert "load_inplace" not in calls[0][1]
    # the two most recent adapters stay on disk (vLLM may reload an evicted one from its path)
    assert sorted(p.name for p in (tmp_path / "adapters").iterdir()) == ["step_1", "step_2"]


def test_shared_policy_generate_sends_ids_and_parses_token_logprobs(tmp_path):
    import json

    import httpx

    seen = []

    def handler(request):
        body = json.loads(request.content)
        if request.url.path.endswith("load_lora_adapter"):
            return httpx.Response(200, text="ok")
        seen.append(body)
        choices = []
        # prompt-major, returned out of order to check the sort
        for i in reversed(range(len(body["prompt"]) * body["n"])):
            ids = [65 + i, 66]
            choices.append({"index": i, "token_ids": ids, "finish_reason": "length" if i == 0 else "stop",
                            "logprobs": {"token_logprobs": [-0.5, -1.0 * (i + 1)]}})
        return httpx.Response(200, json={"choices": choices})

    pol, chat = _shared_policy(tmp_path, handler)
    pol.sync(_Saver(), 7)
    raws = pol.raw_generate([[1, 2, 3], [4, 5]], 2, 16, None)
    assert seen[0] == {"model": "policy-7", "prompt": [[1, 2, 3], [4, 5]], "n": 2, "max_tokens": 16, "temperature": 0.7,
                       "top_p": 0.9, "logprobs": 0, "return_token_ids": True}
    assert [r.ids[0] for r in raws] == [65, 66, 67, 68]
    assert raws[0].finish == "length" and raws[1].finish == "stop"
    assert raws[3].logprobs == [-0.5, -4.0]
    # the stop on the closing think tag: a string stop here, where the tag is several tokens
    pol.raw_generate([[1]], 1, 8, ["</think>"])
    assert seen[1]["stop"] == ["</think>"] and seen[1]["include_stop_str_in_output"] is True and "stop_token_ids" not in seen[1]
    # and its token id when it is one token, as for the colocated engine
    import httpx as _httpx

    from src.policy import SharedServerPolicy

    one = SharedServerPolicy("http://srv:8001", ChatTokenizer(ThinkTokenTokenizer()), AgentConfig(), tmp_path / "a2",
                             transport=_httpx.MockTransport(handler))
    assert one.base_url == "http://srv:8001/v1"
    one.serve(None, base_model="base")
    one.raw_generate([[1]], 1, 8, ["</think>"])
    assert seen[2]["stop_token_ids"] == [2] and seen[2]["include_stop_str_in_output"] is True and "stop" not in seen[2]
    assert seen[2]["model"] == "base" and seen[2]["temperature"] == 1.0 and seen[2]["top_p"] == 1.0


def test_shared_policy_two_stage_generation_over_the_server(tmp_path):
    """generate() over the server: the reasoning request stops at the closing tag, the answer request continues
    each prompt + reasoning, and the log-probs of both stages are joined (0 on a forced cutoff)."""
    import json

    import httpx

    tok = ThinkTokenTokenizer()
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        choices = []
        for i, prompt in enumerate(body["prompt"]):
            if "stop_token_ids" in body:  # reasoning: the first sample closes, the second runs to the budget
                for k in range(body["n"]):
                    ids = tok("hm" + THINK_CLOSE)["input_ids"] if k == 0 else tok("r" * body["max_tokens"])["input_ids"]
                    choices.append({"index": i * body["n"] + k, "token_ids": ids, "finish_reason": "stop" if k == 0 else "length",
                                    "logprobs": {"token_logprobs": [-0.25] * len(ids)}})
            else:
                ids = tok("ok")["input_ids"]
                choices.append({"index": i, "token_ids": ids, "finish_reason": "stop", "logprobs": {"token_logprobs": [-0.5, None]}})
        return httpx.Response(200, json={"choices": choices})

    from src.policy import SharedServerPolicy

    chat = ChatTokenizer(tok)
    pol = SharedServerPolicy("http://srv:8001/v1", chat, AgentConfig(thinking_budget_tokens=6, answer_tokens=9), tmp_path / "a",
                             transport=httpx.MockTransport(handler))
    pol.serve(None, base_model="base")
    prompt = chat.prompt_ids([{"role": "user", "content": "q"}])
    a, b = pol.generate([prompt], 2)
    assert seen[0]["prompt"] == [prompt] and seen[0]["n"] == 2 and seen[0]["max_tokens"] == 6
    cut = chat.encode(cutoff_text())
    assert seen[1]["prompt"] == [prompt + chat.encode("hm" + THINK_CLOSE), prompt + chat.encode("r" * 6) + cut]
    assert seen[1]["n"] == 1 and seen[1]["max_tokens"] == 9 and "stop" not in seen[1] and "stop_token_ids" not in seen[1]
    assert a.text == "hm" + THINK_CLOSE + "ok" and a.logprobs[:3] == [-0.25] * 3 and a.logprobs[3] == -0.5 and a.logprobs[4] != a.logprobs[4]
    assert b.thinking_truncated and b.ids == chat.encode("r" * 6) + cut + chat.encode("ok")
    assert b.logprobs[6:6 + len(cut)] == [0.0] * len(cut) and b.mask == [1] * 6 + [0] * len(cut) + [1, 1]


def test_shared_policy_needs_a_loaded_adapter(tmp_path):
    import httpx
    import pytest

    pol, _ = _shared_policy(tmp_path, lambda r: httpx.Response(200))
    with pytest.raises(RuntimeError, match="no adapter"):
        pol.raw_generate([[1]], 1, 4, None)


def test_shared_policy_surfaces_server_errors(tmp_path):
    import httpx
    import pytest

    pol, _ = _shared_policy(tmp_path, lambda r: httpx.Response(400, text="LoRA is not enabled"))
    with pytest.raises(RuntimeError, match="LoRA is not enabled"):
        pol.sync(_Saver(), 0)


def test_shared_policy_serves_a_saved_adapter_or_the_base_model(tmp_path):
    """eval.backend 'shared': a checkpoint's adapter is loaded under policy-<dir name> (after an unload, in case a
    rerun on the same server loaded it already), and requests name it; with no adapter, requests name the base."""
    import json

    import httpx

    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append((request.url.path, body))
        if request.url.path.endswith("/unload_lora_adapter"):
            return httpx.Response(404, text="not loaded")
        if request.url.path.endswith("/load_lora_adapter"):
            return httpx.Response(200, text="ok")
        return httpx.Response(200, json={"choices": [{"index": 0, "token_ids": [65], "finish_reason": "stop"}]})

    pol, _ = _shared_policy(tmp_path, handler)
    ckpt = tmp_path / "run" / "checkpoints" / "checkpoint-120"
    assert pol.serve(ckpt) == "policy-checkpoint-120"
    assert [(p, b["lora_name"]) for p, b in calls] == [("/v1/unload_lora_adapter", "policy-checkpoint-120"),
                                                       ("/v1/load_lora_adapter", "policy-checkpoint-120")]
    assert calls[1][1]["lora_path"] == str(ckpt.resolve())
    pol.raw_generate([[1, 2]], 1, 8, None)
    assert calls[-1][0] == "/v1/completions" and calls[-1][1]["model"] == "policy-checkpoint-120"
    base, _ = _shared_policy(tmp_path, handler)
    n = len(calls)
    assert base.serve(None, base_model="ibm-granite/granite-4.2-8b") == "ibm-granite/granite-4.2-8b" and len(calls) == n
    base.raw_generate([[3]], 1, 8, None)
    assert calls[-1][1]["model"] == "ibm-granite/granite-4.2-8b"
    import pytest

    with pytest.raises(ValueError):
        base.serve(None)


def test_eval_shared_backend_needs_the_judge_server_and_one_base_model(tmp_path, monkeypatch):
    import pytest

    from src.config import load_config
    from src.evaluate import make_policy
    from src.policy import SharedServerPolicy

    served = []
    monkeypatch.setattr(SharedServerPolicy, "serve", lambda self, path=None, base_model="", name="": served.append((path, base_model)))
    chat = ChatTokenizer(CharTokenizer())
    ok = ["eval.backend=shared", "judge.backend=openai", "judge.base_url=http://localhost:8101/v1",
          "judge.model=ibm-granite/granite-4.2-8b", "train.model=ibm-granite/granite-4.2-8b"]
    pol = make_policy(load_config(None, ok + ["eval.adapter=/x/checkpoint-120"]), chat, tmp_path)
    assert isinstance(pol, SharedServerPolicy) and pol.base_url == "http://localhost:8101/v1"
    assert served == [("/x/checkpoint-120", "ibm-granite/granite-4.2-8b")]
    make_policy(load_config(None, ok), chat, tmp_path)
    assert served[-1] == (None, "ibm-granite/granite-4.2-8b")
    with pytest.raises(ValueError, match="one base model"):
        make_policy(load_config(None, ok + ["train.model=ibm-granite/granite-4.2-3b"]), chat, tmp_path)
