"""The Tinker backend without the service: the policy's and the reasoning judge's one-request sampling through a
scripted SamplingClient, the logits judge's one-request verdict read-out, the Dr. GRPO rows the trainer sends,
and the distillation's soft-target datum. A stand-in `tinker` module takes the SDK's place (tinker_backend imports
it lazily)."""

import math
import sys
import types
from pathlib import Path

import pytest

from src.config import AgentConfig, JudgeConfig, TinkerConfig
from src.judge import SWAP, JudgeRequest
from src.policy import ChatTokenizer
from src.prompts import PAIR_VERDICTS, cutoff_text, judge_cutoff_text, strip_thinking
from src.sandbox import Outcome
from src.thinking import THINK_CLOSE, THINK_OPEN
from tests.conftest import CharTokenizer, aset
from tests.test_thinking import ThinkTokenTokenizer

ROOT = Path(__file__).resolve().parent.parent

END = "<|im_end|>"


class ChatMLTokenizer(ThinkTokenTokenizer):
    """Tokenizer double with the think tags as single tokens and ChatML's end-of-turn token as the EOS (the rest
    one id per character); the generation prompt ends with `<think>`, as the models' templates end it."""

    TAGS = {THINK_OPEN: 1, THINK_CLOSE: 2, END: 3}
    eos_token_id = 3

    def get_vocab(self):
        return dict(self.TAGS)

    def decode(self, ids, skip_special_tokens=True):
        inv = {1: THINK_OPEN, 2: THINK_CLOSE, 3: "" if skip_special_tokens else END}
        return "".join(inv[i] if i in inv else chr(i - 4) for i in ids if i in inv or i >= 4)


# -- a stand-in for the tinker SDK -----------------------------------------------------------------------------

class _Future:
    def __init__(self, value):
        self.value = value

    def result(self):
        return self.value


class _ModelInput:
    def __init__(self, ids):
        self.ids = list(ids)

    @classmethod
    def from_ints(cls, ids):
        return cls(ids)


class _Params:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Tensor:
    """TensorData: dense (from_numpy) or sparse CSR (the constructor's crow / col indices; unstored cells read -1)."""

    def __init__(self, data=None, dtype=None, shape=None, sparse_crow_indices=None, sparse_col_indices=None):
        self.a = data
        if sparse_crow_indices is not None:
            import numpy as np

            assert dtype == "int64" and len(sparse_crow_indices) == shape[0] + 1 and min(data) >= 0
            self.a = np.full(shape, -1, dtype=np.int64)
            for i in range(shape[0]):
                for j in range(sparse_crow_indices[i], sparse_crow_indices[i + 1]):
                    self.a[i, sparse_col_indices[j]] = data[j]

    @classmethod
    def from_numpy(cls, a):
        return cls(a)

    def to_numpy(self):
        return self.a


class _Datum:
    def __init__(self, model_input, loss_fn_inputs):
        self.model_input, self.loss_fn_inputs = model_input, loss_fn_inputs


@pytest.fixture
def fake_tinker(monkeypatch):
    mod = types.SimpleNamespace(ModelInput=_ModelInput, SamplingParams=_Params, TensorData=_Tensor, Datum=_Datum,
                                AdamParams=_Params)
    monkeypatch.setitem(sys.modules, "tinker", mod)
    return mod


class ScriptClient:
    """A SamplingClient whose samples come from script(prompt_text, params) -> (text, stop_reason); every sampled
    token gets log-prob -0.5. Requests are recorded."""

    def __init__(self, tok, script):
        self.tok, self.script, self.requests = tok, script, []

    def sample(self, prompt, num_samples, sampling_params, include_prompt_logprobs=False, topk_prompt_logprobs=0,
               target_prompt_logprobs=None):
        text = self.tok.decode(prompt.ids, skip_special_tokens=False)
        self.requests.append((text, sampling_params))
        seqs = []
        for _ in range(num_samples):
            out, reason = self.script(text, sampling_params)
            ids = self.tok(out)["input_ids"]
            seqs.append(types.SimpleNamespace(tokens=ids, logprobs=[-0.5] * len(ids), stop_reason=reason))
        return _Future(types.SimpleNamespace(sequences=seqs))


# -- stop tokens ----------------------------------------------------------------------------------------------

def test_end_token_ids():
    from src.tinker_backend import end_token_ids

    assert end_token_ids(ChatTokenizer(ChatMLTokenizer())) == [3]  # the EOS, which is the end-of-turn token
    assert end_token_ids(ChatTokenizer(CharTokenizer())) == [3]  # no vocabulary to look the token up in: the EOS

    class OtherEos(ChatMLTokenizer):
        eos_token_id = 0

    assert end_token_ids(ChatTokenizer(OtherEos())) == [0, 3]  # the EOS and the end of the turn


# -- the policy ---------------------------------------------------------------------------------------------------

def _agent(budget=40, answer=30):
    return AgentConfig(thinking_budget_tokens=budget, answer_tokens=answer)


def test_split_budgeted_reads_one_request_as_two_stages():
    from src.tinker_backend import split_budgeted

    R, C, A, E = 50, 3, 60, 1  # reasoning, the closing tag, answer, end of turn
    assert split_budgeted([R, R, C, A, A, E], "stop", [C], 5, 4) == ("closed", 3, 6, False)
    assert split_budgeted([R, C] + [A] * 6, "length", [C], 3, 4) == ("closed", 2, 6, True)  # answer past its cap
    assert split_budgeted([R, R, C, A, A, A, A], "length", [C], 3, 4) == ("closed", 3, 7, True)  # exactly the cap, cut
    assert split_budgeted([R, R, C, A, A, A, E], "stop", [C], 3, 4) == ("closed", 3, 7, False)  # exactly the cap, ended
    assert split_budgeted([R] * 4 + [C, A], "length", [C], 3, 4) == ("over", 3, None, None)  # closed past the budget
    assert split_budgeted([A, A, E], "stop", [C], 5, 4) == ("ended", 3, None, False)  # no reasoning at all
    assert split_budgeted([R] * 9, "length", [C], 5, 4) == ("over", 5, None, None)
    assert split_budgeted([R, 7, 8, A], "stop", [7, 8], 5, 4) == ("closed", 3, 4, False)  # a multi-token tag


def test_policy_samples_reasoning_and_answer_in_one_request(fake_tinker):
    from src.tinker_backend import TinkerPolicy

    tok = ChatMLTokenizer()
    chat = ChatTokenizer(tok)
    whole = f"hmm{THINK_CLOSE}ACTION: done{END}"

    def script(prompt, params):
        if prompt.endswith(cutoff_text()):
            return f"ACTION: done{END}", "stop"
        return ("x" * 100, "length") if "long" in prompt else (whole, "stop")

    client = ScriptClient(tok, script)
    policy = TinkerPolicy(chat, _agent(answer=60), client, TinkerConfig())
    assert policy.end_ids == [3]
    s1, s2 = policy.generate([chat.prompt_ids([{"role": "user", "content": "q"}])], 2)
    assert len(client.requests) == 1 and client.requests[0][0].endswith(THINK_OPEN + "\n")
    params = client.requests[0][1]
    assert (params.max_tokens, params.temperature, params.top_p, params.stop) == (40 + 60, 1.0, 1.0, [3])
    assert s1.text == f"hmm{THINK_CLOSE}ACTION: done" and not s1.thinking_truncated and not s1.answer_truncated
    assert s1.stage1_tokens == len(chat.encode(f"hmm{THINK_CLOSE}")) and all(m == 1 for m in s1.mask)
    assert s1.ids == tok(whole)["input_ids"] and s1.logprobs == [-0.5] * len(s1.ids) and s2.ids == s1.ids
    # reasoning past the budget: cut there, the cutoff text forced (unsampled: mask 0, log-prob 0), the answer sampled
    (s,) = policy.generate([chat.prompt_ids([{"role": "user", "content": "long"}])], 1)
    cut = chat.cutoff_ids(cutoff_text())
    assert len(client.requests) == 3 and s.thinking_truncated and s.stage1_tokens == 40
    assert client.requests[2][0].endswith("x" * 40 + cutoff_text()) and client.requests[2][1].max_tokens == 60
    assert s.ids[40:40 + len(cut)] == cut and s.mask.count(0) == len(cut) and s.mask[40:40 + len(cut)] == [0] * len(cut)
    assert s.logprobs[40:40 + len(cut)] == [0.0] * len(cut) and s.logprobs[0] == -0.5
    assert strip_thinking(s.text, thinking_open=True).strip() == "ACTION: done"
    assert policy.generate([], 2) == []
    # the answer cut at its cap inside the one request; a completion that ends without reasoning
    capped = TinkerPolicy(chat, _agent(budget=10, answer=5), ScriptClient(tok, lambda p, params: (f"a{THINK_CLOSE}" + "y" * 13, "length")))
    (s,) = capped.generate([chat.prompt_ids([{"role": "user", "content": "q"}])], 1)
    assert s.text == f"a{THINK_CLOSE}yyyyy" and s.answer_truncated and s.stage1_tokens == 2 and len(s.logprobs) == 7
    bare = TinkerPolicy(chat, _agent(), ScriptClient(tok, lambda p, params: (f"ACTION: done{END}", "stop")))
    (s,) = bare.generate([chat.prompt_ids([{"role": "user", "content": "q"}])], 1)
    assert s.text == "ACTION: done" and not s.thinking_truncated and not s.answer_truncated and s.stage1_tokens == len(s.ids)
    with pytest.raises(ValueError):
        policy.raw_generate([[5]], 1, 3, [THINK_CLOSE])  # no two-stage sampling on Tinker
    with pytest.raises(RuntimeError):
        TinkerPolicy(chat, _agent()).generate([[5]], 1)  # no client yet


def test_policy_requests_go_out_in_chunks(fake_tinker):
    from src.tinker_backend import TinkerPolicy

    tok = ChatMLTokenizer()
    chat = ChatTokenizer(tok)
    client = ScriptClient(tok, lambda p, params: (f"t{THINK_CLOSE}" + p[len("<user>") + 1], "stop"))  # the prompt's letter
    policy = TinkerPolicy(chat, _agent(), client, TinkerConfig(concurrency=2))
    prompts = [chat.prompt_ids([{"role": "user", "content": c}]) for c in "abcde"]
    samples = policy.generate(prompts, 1)
    assert len(client.requests) == 5 and [s.text[-1] for s in samples] == list("abcde")
    policy.set_client(ScriptClient(tok, lambda p, params: (f"u{THINK_CLOSE}v", "stop")))
    assert policy.generate(prompts[:1], 1)[0].text == f"u{THINK_CLOSE}v" and len(client.requests) == 5


# -- the judge ------------------------------------------------------------------------------------------------------

PROGRAMS = ("def f(x):\n    return x + 1\n", "def f(x):\n    return x + 2\n")


def test_judge_votes_in_one_request(fake_tinker):
    from src.tinker_backend import TinkerJudge

    tok = ChatMLTokenizer()
    client = ScriptClient(tok, lambda p, params: (f"ok{THINK_CLOSE}\nVERDICT: A{END}", "stop"))
    cfg = JudgeConfig(backend="tinker", mode="cot", votes=4, thinking_budget_tokens=50, answer_tokens=20, temperature=0.8)
    judge = TinkerJudge(cfg, chat=ChatTokenizer(tok), client=client)
    outs = judge.sample_verdicts([{"role": "user", "content": "x"}], 2)
    assert [v for v, _, _ in outs] == ["A", "A"] and len(client.requests) == 1 and judge.stats["requests"] == 1
    params = client.requests[0][1]
    assert (params.max_tokens, params.temperature, params.top_p, params.stop) == (70, 0.8, 0.95, [3])
    assert outs[0][1] == f"ok{THINK_CLOSE}\nVERDICT: A" and client.requests[0][0].endswith(THINK_OPEN + "\n")
    # a decision: half the votes per order, the swapped showing's mapped back; one request per order
    request = JudgeRequest("t", "desc", aset("assert f(1) == 2"), ((Outcome("PASS"),), (Outcome("FAIL"),)), PROGRAMS)
    d = judge.decide(request)
    assert d.votes == ("A", "A", "B", "B") and d.verdict == "UNCERTAIN" and d.n_swapped == 2 and len(client.requests) == 3
    assert "A: PASS   B: FAIL" in client.requests[1][0] and "A: FAIL   B: PASS" in client.requests[2][0]
    assert not judge.is_sleeping() and judge.sleep() is None and judge.wake() is None
    with pytest.raises(ValueError):
        TinkerJudge(JudgeConfig(backend="tinker", mode="cot", votes=3), chat=ChatTokenizer(tok), client=client)
    with pytest.raises(ValueError):
        TinkerJudge(JudgeConfig(backend="tinker"), chat=None, client=client)


def test_judge_reasoning_past_the_budget_and_free_answers(fake_tinker):
    """No constrained decoding on Tinker: the verdict is parsed from the free answer. Reasoning past the budget is
    cut there, the judge's cutoff text forced, and the answer sampled in a second request."""
    from src.tinker_backend import TinkerJudge

    tok = ChatMLTokenizer()

    answers = iter([("r" * 42, "length"), (f"hm{THINK_CLOSE}I pick A.{END}", "stop"),
                    (f"t{THINK_CLOSE}" + ("VERDICT: A " * 4)[:40], "length"), (f"VERDICT: A{END}", "stop")])

    def script(prompt, params):
        if prompt.endswith(judge_cutoff_text()):
            return f"VERDICT: B{END}", "stop"
        return next(answers)

    client = ScriptClient(tok, script)
    cfg = JudgeConfig(backend="tinker", mode="cot", votes=2, thinking_budget_tokens=30, answer_tokens=12)
    judge = TinkerJudge(cfg, chat=ChatTokenizer(tok), client=client)
    outs = judge.sample_verdicts([{"role": "user", "content": "x"}], 4)
    assert len(client.requests) == 2 and client.requests[1][0].endswith("r" * 30 + judge_cutoff_text())
    assert client.requests[1][1].max_tokens == 12 and client.requests[1][1].stop == [3]
    # (verdict, text, answer truncated): the forced answer; an answer without the verdict line; an answer cut at its
    # cap; unfinished reasoning (the template opened the think block and nothing closed it)
    assert outs[0] == ("B", "r" * 30 + judge_cutoff_text() + "VERDICT: B", False)
    assert outs[1] == (None, f"hm{THINK_CLOSE}I pick A.", False)
    assert outs[2] == ("A", f"t{THINK_CLOSE}VERDICT: A V", True)
    assert outs[3] == (None, "VERDICT: A", False)
    assert judge.stats["thinking_truncated"] == 1 and judge.stats["votes_sampled"] == 4 and judge.stats["requests"] == 2


class VerdictClient:
    """Scores the verdicts' first tokens with fixed log-probs through target prompt log-probs (one request)."""

    def __init__(self, table):
        self.table, self.calls = table, []

    def sample(self, prompt, num_samples, sampling_params, include_prompt_logprobs=False, topk_prompt_logprobs=0,
               target_prompt_logprobs=None):
        import numpy as np

        t = target_prompt_logprobs.to_numpy()
        out = np.full(t.shape, np.nan)
        for i, j in zip(*np.nonzero(t >= 0)):
            out[i, j] = self.table[int(t[i, j])]
        self.calls.append((list(prompt.ids), num_samples, sampling_params, t))
        return _Future(types.SimpleNamespace(sequences=[], target_prompt_logprobs=_Tensor(out)))


def _judge(client):
    from src.tinker_backend import TinkerJudge

    cfg = JudgeConfig(backend="tinker", mode="logits", tinker_path="tinker://judge")
    return TinkerJudge(cfg, chat=ChatTokenizer(CharTokenizer()), client=client)


def test_judge_reads_verdicts_in_one_request(fake_tinker):
    pytest.importorskip("numpy")
    ids = {v: ord(v[0]) + 4 for v in PAIR_VERDICTS}  # the char double: the first letters differ
    table = {ids["A"]: math.log(0.7), ids["B"]: math.log(0.2), ids["UNCERTAIN"]: math.log(0.1)}
    client = VerdictClient(table)
    judge = _judge(client)
    lps = judge.verdict_logprobs("prompt VERDICT:")
    assert len(client.calls) == 1 and lps == pytest.approx({v: table[ids[v]] for v in PAIR_VERDICTS})
    # the request: the prefix and the tokens the verdicts share (the space) plus one, the three first tokens as
    # targets at that position only, one sample of one token
    prompt_ids, num_samples, params, targets = client.calls[0]
    chat = judge.chat
    assert prompt_ids == chat.encode("prompt VERDICT: A") and num_samples == 1 and params.max_tokens == 1
    assert targets.shape == (len(prompt_ids) - 1, 3) and list(targets[-1]) == [ids[v] for v in PAIR_VERDICTS]
    assert (targets[:-1] == -1).all() and judge.stats["requests"] == 1
    # a judge that favours whatever is shown first is cancelled out by the two orders
    messages = [{"role": "user", "content": "x"}]
    d = judge.decide_by_logits(messages, [{"role": "user", "content": "y"}])
    assert d.verdict == "UNCERTAIN" and d.probs["A"] == pytest.approx(d.probs["B"]) and SWAP["A"] == "B"
    assert len(client.calls) == 3 and d.n_swapped == 1
    assert chat.decode(client.calls[1][0]).endswith("<assistant>\nVERDICT: A")  # rendered without reasoning


def test_read_token_logprobs_checks_the_response(fake_tinker):
    pytest.importorskip("numpy")
    from src.tinker_backend import read_token_logprobs

    with pytest.raises(ValueError):
        read_token_logprobs(VerdictClient({}), [5, 6, 7], 3, [8])  # the position is past the prompt
    with pytest.raises(RuntimeError, match="NaN"):
        read_token_logprobs(VerdictClient({8: float("nan")}), [5, 6, 7], 2, [8])

    class NoTargets:
        def sample(self, **kw):
            return _Future(types.SimpleNamespace(sequences=[]))

    with pytest.raises(RuntimeError, match="0.30"):
        read_token_logprobs(NoTargets(), [5, 6, 7], 2, [8])


# -- the trainer's rows -------------------------------------------------------------------------------------------

def test_advantages_and_rows(fake_tinker):
    from src.train_tinker import group_advantages, rl_datum

    adv = group_advantages([1.0, 3.0, 2.0, 2.0], 2)
    assert adv == [-1.0, 1.0, 0.0, 0.0]  # each reward minus its group's mean, not scaled
    assert group_advantages([0.0, 2.0, -4.0, 0.5], 4) == [0.375, 2.375, -3.625, 0.875]
    with pytest.raises(ValueError):
        group_advantages([1.0, 2.0, 3.0], 2)
    d = rl_datum([10, 11, 12], [13, 14, 15], [-0.1, float("nan"), -0.3], [1, 1, 0], 0.5)
    assert d.model_input.ids == [10, 11, 12, 13, 14] and d.loss_fn_inputs["target_tokens"] == [11, 12, 13, 14, 15]
    assert d.loss_fn_inputs["logprobs"] == [0.0, 0.0, -0.1, 0.0, 0.0]  # NaN (not sampled) and forced tokens: no loss
    assert d.loss_fn_inputs["advantages"] == [0.0, 0.0, 0.5, 0.0, 0.0]
    assert rl_datum([1], [], [], [], 1.0) is None


def test_loss_config():
    from src.config import Config
    from src.train_tinker import LOSS_CONFIG, LOSS_FN, check_config

    # the loss of src/train.py: each token weighted by the sampler ratio truncated at 3, no lower bound
    assert LOSS_FN == "cispo" and LOSS_CONFIG == {"clip_low_threshold": 0.0, "clip_high_threshold": 3.0}
    cfg = Config()
    cfg.judge.backend, cfg.judge.tinker_path = "tinker", "tinker://judge"
    check_config(cfg)
    cfg.judge.tinker_path = ""  # the logits judge would be the base model, not the distilled one
    with pytest.raises(ValueError, match="tinker_path"):
        check_config(cfg)
    cfg.judge.tinker_path = "tinker://judge"
    cfg.train.resume_from = "tinker://state"  # resuming is src.train's
    with pytest.raises(ValueError, match="resume"):
        check_config(cfg)


def test_judge_soft_target_datum(fake_tinker):
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_judge_tinker import judge_datum

    item = {"prefix": [10, 11, 12], "firsts": [20, 21, 22], "target": [0.5, 0.3, 0.2]}
    d = judge_datum(item, 0.5)
    assert d.model_input.ids == [10, 11, 12]
    assert d.loss_fn_inputs["target_tokens"] == [[11, 11, 11], [12, 12, 12], [20, 21, 22]]
    assert d.loss_fn_inputs["weights"] == [[0.0] * 3, [0.0] * 3, [0.25, 0.15, 0.1]]
