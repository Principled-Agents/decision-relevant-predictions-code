import json
import math
import re

import pytest

from src.config import JudgeConfig
from src.prompts import judge_cutoff_text
from src.judge import Decision, FakeJudge, JudgeRequest, OpenAIJudge, majority, make_judge
from src.policy import ChatTokenizer
from src.sandbox import Outcome
from src.utils import read_jsonl
from tests.conftest import CharTokenizer, ThinkOpenTokenizer, aset
from tests.test_thinking import ThinkTokenTokenizer

PROGRAMS = ("def f(x):\n    return x + 1\n", "def f(x):\n    return x + 2\n")


def req(task="t", *per_solution, programs=PROGRAMS):
    n = len(per_solution[0]) if per_solution else 0
    a = aset(*[f"assert f({i})" for i in range(n)])
    return JudgeRequest(task, "desc", a, tuple(tuple(Outcome(s) for s in outs) for outs in per_solution), programs)


def test_fake_rule_and_dedup():
    j = FakeJudge(JudgeConfig(backend="fake", concurrency=2))
    ds = j.decide_many([req("t", ["PASS", "PASS"], ["PASS", "FAIL"]), req("t", ["FAIL"], ["PASS"]),
                        req("t", ["PASS", "PASS"], ["PASS", "FAIL"]), req("t", ["FAIL"], ["ERROR"])])
    assert [d.verdict for d in ds] == ["A", "B", "A", "UNCERTAIN"]
    assert j.n_calls == 3 and j.stats["decisions"] == 3 and j.stats["cache_hits"] == 1
    j.decide(req("t", ["PASS", "PASS"], ["PASS", "FAIL"]))
    assert j.n_calls == 3 and j.stats["cache_hits"] == 2
    assert j.snapshot() == dict(j.stats)


def test_every_set_reaches_the_judge():
    """The judge sees the code, so it has something to decide from even with no assertions or with the same
    outcomes on both solutions: neither is settled by rule."""
    j = FakeJudge(JudgeConfig(backend="fake"))
    d = j.decide(req("t", [], []))
    assert d.verdict == "UNCERTAIN" and not d.defaulted and d.texts == ("VERDICT: UNCERTAIN",) and j.n_calls == 1
    assert j.decide(req("t", ["PASS", "FAIL"], ["PASS", "FAIL"])).verdict == "UNCERTAIN" and j.n_calls == 2
    mixed = j.decide_many([req("t", ["PASS"], ["PASS"]), req("t", ["PASS"], ["FAIL"]), req("t", ["PASS"], ["PASS"])])
    assert [d.verdict for d in mixed] == ["UNCERTAIN", "A", "UNCERTAIN"] and j.n_calls == 4


def test_cache_persists(tmp_path):
    path = tmp_path / "judge_cache.jsonl"
    j = make_judge(JudgeConfig(backend="fake"), cache_path=path)
    d = j.decide(req("t", ["FAIL"], ["PASS"]))
    assert d.verdict == "B" and path.exists()
    (rec,) = read_jsonl(path)
    # what the cache file holds: the request's key and the decision, without the raw judge outputs
    assert rec == {"task_id": "t", "assertions": ["assert f(0)"], "outcomes": [["FAIL"], ["PASS"]],
                   "programs": list(PROGRAMS), "verdict": "B", "votes": ["B"], "margin": -1.0, "n_unparsed": 0,
                   "n_truncated": 0, "defaulted": False}
    j2 = make_judge(JudgeConfig(backend="fake"), cache_path=path)
    d2 = j2.decide(req("t", ["FAIL"], ["PASS"]))  # served from the persisted cache
    assert d2.verdict == "B" and d2.votes == ("B",) and d2.margin == -1.0 and j2.n_calls == 0 and j2.stats["cache_hits"] == 1
    assert len(list(read_jsonl(path))) == 1


def test_cache_file_with_further_fields_is_read(tmp_path):
    """Records may carry fields beyond the key and the decision; they are ignored."""
    path = tmp_path / "judge_cache.jsonl"
    r = req("t", ["PASS"], ["FAIL"])
    rec = {"task_id": "t", "kind": "pair", "assertions": list(r.assertions.items), "outcomes": [["PASS"], ["FAIL"]],
           "trusted": False, "programs": list(PROGRAMS), "verdict": "B", "votes": ["B"], "margin": -0.25, "n_unparsed": 0,
           "n_truncated": 0, "defaulted": False, "n_swapped": 1, "probs": {"A": 0.25, "B": 0.5, "UNCERTAIN": 0.25}}
    path.write_text(json.dumps(rec) + "\n")
    j = make_judge(JudgeConfig(backend="fake"), cache_path=path)
    d = j.decide(r)
    assert d.verdict == "B" and d.probs == rec["probs"] and d.n_swapped == 1 and d.margin == pytest.approx(-0.25)
    assert j.n_calls == 0


def test_key_depends_on_task_assertions_outcomes_and_programs():
    P, F = Outcome("PASS"), Outcome("FAIL")
    a = aset("assert f(1) == 2")
    base = JudgeRequest("t", "desc", a, ((P,), (F,)), PROGRAMS)
    others = [JudgeRequest("u", "desc", a, ((P,), (F,)), PROGRAMS),
              JudgeRequest("t", "desc", aset("assert f(1) == 3"), ((P,), (F,)), PROGRAMS),
              JudgeRequest("t", "desc", a, ((F,), (F,)), PROGRAMS),
              JudgeRequest("t", "desc", a, ((Outcome("ERROR", "TypeError"),), (F,)), PROGRAMS),
              # the same outcomes on different solutions are different decisions
              JudgeRequest("t", "desc", a, ((P,), (F,)), (PROGRAMS[0], "def f(x):\n    return x + 3\n"))]
    assert len({base.key, *[o.key for o in others]}) == 6
    # neither the description nor the stated time limit is part of the key (both belong to the task)
    assert JudgeRequest("t", "other", a, ((P,), (F,)), PROGRAMS, timeout_s=5.0).key == base.key
    assert base.swapped().programs == tuple(reversed(PROGRAMS)) and base.swapped().outcomes == ((F,), (P,))
    assert base.swapped().key != base.key and base.swapped().swapped() == base
    j = FakeJudge(JudgeConfig(backend="fake"))
    j.decide_many([base, *others])
    assert j.n_calls == 6


def test_majority_p_and_margin():
    assert majority(["A", "B", "B"]) == "B"
    assert majority(["A", "B"]) == "UNCERTAIN"  # a tie prefers neither solution
    assert majority(["A", "B", "UNCERTAIN"]) == "UNCERTAIN"
    assert majority(["A", "A", "UNCERTAIN", "UNCERTAIN"]) == "UNCERTAIN"
    assert majority(("UNCERTAIN", "UNCERTAIN", "A")) == "UNCERTAIN" and majority(("A", "A", "B", "A")) == "A"
    d = Decision("A", ("A", "B", "A"))
    assert d.p("A") == pytest.approx(2 / 3) and d.p("UNCERTAIN") == 0.0
    assert Decision("A", ("A", "A", "B", "UNCERTAIN")).margin == pytest.approx(0.25)
    assert Decision("UNCERTAIN", ("UNCERTAIN",)).margin == 0.0 and Decision("B", ()).margin == -1.0  # no parsed vote: the verdict's sign
    assert Decision("A", ("A",), probs={"A": 0.7, "B": 0.2, "UNCERTAIN": 0.1}).margin == pytest.approx(0.5)
    assert Decision("A", ("A", "B")).to_record()["margin"] == 0.0
    rec = Decision("A", ("A", "B"), ("x", "y"), 1, 2, False, None, 1).to_record(with_texts=True)
    assert rec == {"verdict": "A", "votes": ["A", "B"], "margin": 0.0, "n_unparsed": 1, "n_truncated": 2,
                   "defaulted": False, "n_swapped": 1, "texts": ["x", "y"]}


class ScriptedJudge(OpenAIJudge):
    """OpenAIJudge with the HTTP layer replaced by a script of (text, finish_reason); an exception in the script
    is raised in place of a response."""

    def __init__(self, cfg, chat, script):
        self.script = list(script)
        self.calls = []
        super().__init__(cfg, None, chat)

    def _post(self, path, body):
        raise AssertionError("no HTTP in tests")

    def _completions(self, prompt, n, max_tokens, stop, regex=None):
        self.calls.append((prompt, n, max_tokens, stop, regex))
        if self.script and isinstance(self.script[0], Exception):
            raise self.script.pop(0)
        self.stats["requests"] += 1
        out = []
        for _ in range(n):
            out.append(self.script.pop(0) if self.script else ("", "stop"))
        return out


def cot(**kw):
    return JudgeConfig(backend="openai", mode="cot", **kw)


def test_budgeted_judge_thinking_closed_and_forced():
    cfg = cot(votes=2, max_retries=1, thinking_budget_tokens=50, answer_tokens=20)
    chat = ChatTokenizer(ThinkOpenTokenizer())
    # the reasoning closes the tag, the answer follows in stage 2 (once per order)
    j = ScriptedJudge(cfg, chat, [("hmm\n</think>", "stop"), ("\nVERDICT: B", "stop"), ("ok</think>", "stop"), ("VERDICT: A", "stop")])
    d = j.decide(req("t", ["FAIL"], ["PASS"]))
    assert d.verdict == "B" and d.votes == ("B", "B") and not d.defaulted and d.n_unparsed == 0 and d.n_swapped == 1
    assert d.texts == ("hmm\n</think>\nVERDICT: B", "ok</think>VERDICT: A")
    assert j.calls[0][3] == ["</think>"] and j.calls[0][2] == 50 and j.calls[1][2] == 20 and j.calls[1][0].endswith("hmm\n</think>")
    assert j.calls[0][4] is None and j.calls[1][4] == r"\s*VERDICT: (A|B|UNCERTAIN)\s*"  # answer stage constrained
    assert j.calls[0][0].endswith("<think>\n") and "Think it through" in j.calls[0][0]  # rendered with reasoning
    assert j.stats["thinking_truncated"] == 0 and j.stats["votes_sampled"] == 2 and j.stats["requests"] == 4
    # budget exhausted: cutoff text is forced, then the answer
    j = ScriptedJudge(cfg, chat, [("endless reasoning", "length"), ("VERDICT: A", "stop"), ("x</think>", "stop"), ("VERDICT: B", "length")])
    d = j.decide(req("t", ["FAIL"], ["PASS"]))
    assert d.verdict == "A" and d.votes == ("A", "A") and j.stats["thinking_truncated"] == 1 and d.n_truncated == 1
    forced = judge_cutoff_text()  # the cutoff phrase with the verdict line restated
    assert j.calls[1][0].endswith("endless reasoning" + forced) and j.calls[1][4] == r"\s*VERDICT: (A|B|UNCERTAIN)\s*"
    assert d.texts[0] == "endless reasoning" + forced + "VERDICT: A"
    assert "`VERDICT: A`, `VERDICT: B`, or `VERDICT: UNCERTAIN` and nothing else.\n</think>" in forced
    assert re.fullmatch(OpenAIJudge.verdict_regex(), "VERDICT: UNCERTAIN\n")
    # reasoning that ends without closing its tag (no budget cut): the output stands as it is, unparsable
    j = ScriptedJudge(cot(votes=2, max_retries=0), chat, [("VERDICT: A", "stop"), ("VERDICT: A", "stop")])
    d = j.decide(req("t", ["FAIL"], ["PASS"]))
    assert d.defaulted and d.verdict == "UNCERTAIN" and d.n_unparsed == 2 and len(j.calls) == 2


def test_judge_retry_and_default():
    chat = ChatTokenizer(CharTokenizer())  # the template does not open the think block: answers stand as sampled
    j = ScriptedJudge(cot(votes=2, max_retries=1), chat, [("no verdict here", "length"), ("VERDICT: A", "stop"), ("VERDICT: B", "stop")])
    d = j.decide(req("t", ["PASS"], ["FAIL"]))
    assert d.verdict == "A" and d.votes == ("A", "A") and d.n_unparsed == 1 and d.n_truncated == 1 and len(d.texts) == 3
    assert not d.defaulted and [c[1] for c in j.calls] == [1, 1, 1]
    j = ScriptedJudge(cot(votes=2, max_retries=1), chat, [("nothing", "stop"), ("still nothing", "stop"), ("no", "stop"), ("nope", "stop")])
    d = j.decide(req("t", ["PASS"], ["FAIL"]))
    assert d.defaulted and d.verdict == "UNCERTAIN" and d.votes == () and d.n_unparsed == 4 and d.margin == 0.0
    assert d.texts == ("nothing", "still nothing", "no", "nope")
    assert j.stats["defaulted"] == 1 and j.stats["unparsed"] == 4 and j.stats["votes_sampled"] == 4
    # only the missing votes are sampled again
    j = ScriptedJudge(cot(votes=6, max_retries=2), chat, [("VERDICT: A", "stop"), ("?", "stop"), ("?", "stop"), ("VERDICT: A", "stop"),
                                                          ("?", "stop"), ("VERDICT: B", "stop")] + [("VERDICT: B", "stop")] * 3)
    d = j.decide(req("t", ["PASS"], ["FAIL"]))
    assert [c[1] for c in j.calls] == [3, 2, 1, 3] and d.votes == ("A", "A", "B", "A", "A", "A") and d.n_unparsed == 3


def test_failed_requests_are_retried():
    chat = ChatTokenizer(CharTokenizer())
    j = ScriptedJudge(cot(votes=2, max_retries=1), chat, [RuntimeError("down"), ("VERDICT: A", "stop"), ("VERDICT: A", "stop")])
    d = j.decide(req("t", ["PASS"], ["FAIL"]))
    assert d.votes == ("A", "B") and d.verdict == "UNCERTAIN" and not d.defaulted
    assert j.stats["failed_requests"] == 1 and j.stats["requests"] == 2 and len(j.calls) == 3
    # every attempt of the first order fails: its votes are missing, the other order's stand
    j = ScriptedJudge(cot(votes=2, max_retries=1), chat, [RuntimeError("down"), RuntimeError("down"), ("VERDICT: A", "stop")])
    d = j.decide(req("t", ["PASS"], ["FAIL"]))
    assert d.votes == ("B",) and d.verdict == "B" and d.n_swapped == 1 and j.stats["failed_requests"] == 2
    j = ScriptedJudge(cot(votes=2, max_retries=1), chat, [RuntimeError("down")] * 4)
    d = j.decide(req("t", ["PASS"], ["FAIL"]))
    assert d.defaulted and d.verdict == "UNCERTAIN" and d.texts == () and j.stats["failed_requests"] == 4
    assert j.stats["defaulted"] == 1


def test_judge_votes_majority_over_both_orders():
    chat = ChatTokenizer(CharTokenizer())
    # first order: A, A; the swapped showing answers A, B, which mean B, A in the original order
    j = ScriptedJudge(cot(votes=4, max_retries=0), chat,
                      [("VERDICT: A", "stop"), ("VERDICT: A", "stop"), ("VERDICT: A", "stop"), ("VERDICT: B", "stop")])
    d = j.decide(req("t", ["PASS", "FAIL"], ["FAIL", "FAIL"]))
    assert d.votes == ("A", "A", "B", "A") and d.verdict == "A" and d.n_swapped == 2 and d.margin == pytest.approx(0.5)
    assert d.p("A") == pytest.approx(0.75) and d.probs is None
    assert len(j.calls) == 2 and j.calls[0][1] == 2 and j.calls[1][1] == 2
    assert "A: PASS   B: FAIL" in j.calls[0][0] and "A: FAIL   B: PASS" in j.calls[1][0]  # the second showing is swapped
    assert j.stats["votes_swapped"] == 2 and d.to_record()["n_swapped"] == 2
    # UNCERTAIN is not swapped; a tie between the most voted verdicts is UNCERTAIN
    j = ScriptedJudge(cot(votes=4, max_retries=0), chat,
                      [("VERDICT: A", "stop"), ("VERDICT: UNCERTAIN", "stop"), ("VERDICT: A", "stop"), ("VERDICT: UNCERTAIN", "stop")])
    d = j.decide(req("t", ["PASS", "FAIL"], ["FAIL", "FAIL"]))
    assert d.votes == ("A", "UNCERTAIN", "B", "UNCERTAIN") and d.verdict == "UNCERTAIN" and d.margin == 0.0
    # the votes are sampled half per order: an odd number is refused
    with pytest.raises(ValueError):
        OpenAIJudge(cot(votes=3), None, chat)
    with pytest.raises(ValueError):
        OpenAIJudge(JudgeConfig(backend="openai", mode="vote"), None, chat)
    with pytest.raises(ValueError):
        OpenAIJudge(cot(votes=2), None, None)  # the judge renders its own prompts


def test_prompt_shows_the_code_and_the_swapped_showing_swaps_it():
    chat = ChatTokenizer(CharTokenizer())
    j = ScriptedJudge(cot(votes=2, max_retries=0), chat, [("VERDICT: A", "stop"), ("VERDICT: B", "stop")])
    r = JudgeRequest("t", "desc", aset("assert f(1) == 2"), ((Outcome("PASS"),), (Outcome("FAIL"),)), PROGRAMS)
    d = j.decide(r)
    assert d.votes == ("A", "A") and d.verdict == "A" and d.n_swapped == 1
    first, second = j.calls[0][0], j.calls[1][0]
    assert "## Solution A\n```python\ndef f(x):\n    return x + 1\n```\n\n## Solution B\n```python\ndef f(x):\n    return x + 2\n```" in first
    assert "A: PASS   B: FAIL" in first and "You can see both solutions." in first
    # the swapped showing swaps the code with the outcomes
    assert "## Solution A\n```python\ndef f(x):\n    return x + 2\n```" in second and "A: FAIL   B: PASS" in second
    # the time limit the prompt states: the request's, else the judge's
    assert "within 2 seconds" in first
    assert "within 5 seconds" in j.messages_for(JudgeRequest("t", "desc", r.assertions, r.outcomes, PROGRAMS, timeout_s=5.0))[1]["content"]
    assert "within 1.5 seconds" in OpenAIJudge(cot(votes=2), None, chat, 1.5).messages_for(r)[1]["content"]
    # a request without both programs is a mistake
    with pytest.raises(ValueError):
        j.messages_for(JudgeRequest("t", "desc", r.assertions, r.outcomes, PROGRAMS[:1]))


class RecordingJudge(OpenAIJudge):
    """OpenAIJudge whose server is a function of the request body."""

    def __init__(self, cfg, chat, respond):
        self.respond = respond
        self.bodies = []
        super().__init__(cfg, None, chat)

    def _post(self, path, body):
        assert path == "/completions"
        self.bodies.append(body)
        self.stats["requests"] += 1
        return self.respond(body)


def test_completions_request_bodies():
    """What the reasoning judge sends: the rendered prompt as text, the stop at the closing think tag (its token id
    when it is one token), and the verdict line's regex for the answer stage."""
    def respond(body):
        if "structured_outputs" in body:
            return {"choices": [{"text": "VERDICT: A", "finish_reason": "stop"}]}
        return {"choices": [{"text": "reasoning</think>", "finish_reason": "stop"}] * body["n"]}

    cfg = cot(votes=4, model="org/model", temperature=0.6, top_p=0.9, thinking_budget_tokens=64, answer_tokens=16)
    j = RecordingJudge(cfg, ChatTokenizer(ThinkTokenTokenizer()), respond)
    d = j.decide(req("t", ["PASS"], ["FAIL"]))
    assert d.votes == ("A", "A", "B", "B") and d.verdict == "UNCERTAIN" and len(j.bodies) == 6
    stage1, answer = j.bodies[0], j.bodies[1]
    assert stage1 == {"model": "org/model", "prompt": stage1["prompt"], "n": 2, "max_tokens": 64, "temperature": 0.6, "top_p": 0.9,
                      "stop_token_ids": [ThinkTokenTokenizer.TAGS["</think>"]], "include_stop_str_in_output": True}
    assert answer == {"model": "org/model", "prompt": stage1["prompt"] + "reasoning</think>", "n": 1, "max_tokens": 16,
                      "temperature": 0.6, "top_p": 0.9, "structured_outputs": {"regex": r"\s*VERDICT: (A|B|UNCERTAIN)\s*"}}
    assert j.bodies[3]["prompt"] != stage1["prompt"] and j.bodies[3]["n"] == 2  # the swapped showing
    # the closing tag as several tokens: a string stop; requests name the served adapter when there is one
    j = RecordingJudge(cot(votes=2, served_model="judge-lora"), ChatTokenizer(ThinkOpenTokenizer()), respond)
    j.decide(req("t", ["PASS"], ["FAIL"]))
    assert j.bodies[0]["stop"] == ["</think>"] and "stop_token_ids" not in j.bodies[0] and j.bodies[0]["model"] == "judge-lora"


class LogprobJudge(OpenAIJudge):
    """OpenAIJudge whose server scores prompt log-probabilities by a table of
    continuation text -> logprob per token (CharTokenizer: one id per char); `table`
    may be a function of the prompt text. An exception in `fail` is raised in place
    of a response."""

    def __init__(self, cfg, chat, table, fail=()):
        self.table = table  # continuation string (after 'VERDICT:') -> per-token logprob
        self.fail = list(fail)
        self.calls = []
        super().__init__(cfg, None, chat)

    def _post(self, path, body):
        self.calls.append((path, body))
        if self.fail:
            raise self.fail.pop(0)
        self.stats["requests"] += 1
        ids = body["prompt"]
        text = self.chat.decode(ids)
        cont = text[text.rindex("VERDICT:") + len("VERDICT:"):]
        table = self.table(text) if callable(self.table) else self.table
        lp = next(v for k, v in table.items() if k.startswith(cont))  # scored up to the distinguishing token
        entries = [None] + [{str(t): {"logprob": lp, "rank": 1, "decoded_token": "x"}} for t in ids[1:]]
        return {"choices": [{"text": "", "prompt_logprobs": entries}]}


def by_evidence(text):
    """A judge that follows the outcomes whichever way the pair is shown: it favours the solution that passes."""
    a_passes = "A: PASS   B: FAIL" in text
    return {" A": -0.2 if a_passes else -1.0, " B": -1.0 if a_passes else -0.2, " UNCERTAIN": -0.5}


def test_logits_mode_reads_the_verdict_distribution():
    cfg = JudgeConfig(backend="openai", mode="logits", model="org/model", served_model="judge-lora")
    chat = ChatTokenizer(CharTokenizer())
    # per-token logprobs; the verdict is read at the first token where the continuations differ (here the
    # second character: every continuation starts with a space under the char tokenizer), one token each
    j = LogprobJudge(cfg, chat, by_evidence)
    d = j.decide(req("t", ["FAIL"], ["PASS"]))
    assert d.verdict == "B" and d.votes == ("B",) and not d.defaulted and d.probs is not None and d.n_swapped == 1
    lps = {"A": -1.0, "B": -0.2, "UNCERTAIN": -0.5}  # in both showings, mapped back
    z = sum(math.exp(v) for v in lps.values())
    for v, lp in lps.items():
        assert d.p(v) == pytest.approx(math.exp(lp) / z)
    assert d.margin == pytest.approx(d.p("A") - d.p("B")) and sum(d.probs.values()) == pytest.approx(1.0)
    assert "p(B)=" in d.texts[0] and d.to_record()["probs"]["B"] == pytest.approx(d.p("B"))
    # one scoring request per verdict and order, no sampling, thinking off and the verdict line started
    assert len(j.calls) == 6 and j.stats["votes_sampled"] == 0 and j.stats["requests"] == 6
    for path, body in j.calls:
        assert path == "/completions" and set(body) == {"model", "prompt", "max_tokens", "temperature", "prompt_logprobs"}
        assert body["model"] == "judge-lora" and body["max_tokens"] == 1 and body["temperature"] == 0.0 and body["prompt_logprobs"] == 0
    texts = [chat.decode(b["prompt"]) for _, b in j.calls]
    assert [t.rsplit("VERDICT:", 1)[1] for t in texts] == [" A", " B", " U"] * 2
    assert all(t.rsplit("VERDICT:", 1)[0].endswith("<assistant>\n") for t in texts)
    assert all("A: FAIL   B: PASS" in t for t in texts[:3]) and all("A: PASS   B: FAIL" in t for t in texts[3:])
    # the prompt asks for the verdict at once
    assert "Do not reason about your task" in j.messages_for(req("t", ["FAIL"], ["PASS"]))[1]["content"]
    assert "Think it through" in OpenAIJudge(cot(votes=2), None, chat).messages_for(req("t", ["FAIL"], ["PASS"]))[1]["content"]


def test_logits_both_orders_average_out_a_position_preference():
    cfg = JudgeConfig(backend="openai", mode="logits")
    chat = ChatTokenizer(CharTokenizer())
    # the same table in both showings: a pure position preference, which the average cancels
    j = LogprobJudge(cfg, chat, {" A": -0.1, " B": -2.0, " UNCERTAIN": -3.0})
    d = j.decide(req("t", ["FAIL"], ["PASS"]))
    assert d.probs["A"] == pytest.approx(d.probs["B"]) and d.n_swapped == 1 and len(j.calls) == 6
    assert d.margin == pytest.approx(0.0) and d.verdict == "UNCERTAIN"  # a tie prefers neither solution


def test_logits_failed_requests_are_retried_then_defaulted():
    cfg = JudgeConfig(backend="openai", mode="logits", max_retries=2)
    chat = ChatTokenizer(CharTokenizer())
    j = LogprobJudge(cfg, chat, by_evidence, fail=[RuntimeError("down"), RuntimeError("down")])
    d = j.decide(req("t", ["FAIL"], ["PASS"]))
    assert d.verdict == "B" and not d.defaulted and j.stats["failed_requests"] == 2 and len(j.calls) == 8
    j = LogprobJudge(cfg, chat, by_evidence, fail=[RuntimeError("down")] * 3)
    d = j.decide(req("t", ["FAIL"], ["PASS"]))
    assert d.defaulted and d.verdict == "UNCERTAIN" and d.votes == () and d.probs is None and d.margin == 0.0
    assert j.stats["failed_requests"] == 3 and j.stats["defaulted"] == 1 and len(j.calls) == 3


def test_logits_decision_round_trips_through_the_cache(tmp_path):
    path = tmp_path / "judge_cache.jsonl"
    cfg = JudgeConfig(backend="openai", mode="logits")
    chat = ChatTokenizer(CharTokenizer())
    j = LogprobJudge(cfg, chat, by_evidence)
    j._writer = __import__("src.utils", fromlist=["JsonlWriter"]).JsonlWriter(path)
    d = j.decide(req("t", ["FAIL"], ["PASS"]))
    j2 = make_judge(JudgeConfig(backend="fake"), cache_path=path)
    d2 = j2.decide(req("t", ["FAIL"], ["PASS"]))
    assert d2.verdict == "B" and d2.probs == pytest.approx(d.probs) and d2.margin == pytest.approx(d.margin) and j2.n_calls == 0


def test_make_judge_backends(tmp_path):
    chat = ChatTokenizer(CharTokenizer())
    assert isinstance(make_judge(JudgeConfig(backend="fake")), FakeJudge)
    j = make_judge(JudgeConfig(backend="openai"), tmp_path / "c.jsonl", chat=chat, timeout_s=1.0)
    assert type(j) is OpenAIJudge and j.timeout_s == 1.0 and j.chat is chat
    with pytest.raises(ValueError):
        make_judge(JudgeConfig(backend="count"))
