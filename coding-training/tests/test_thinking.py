"""The thinking tags: the chat tokenizer's handling of templates that open the think block, stopping on the
closing tag, and the chat-template settings that say how much to reason."""

from src.config import THINKING_CUTOFF
from src.policy import ChatTokenizer, vllm_stop_kwargs
from src.prompts import cutoff_text, judge_cutoff_text, strip_thinking
from src.thinking import THINK_CLOSE, THINK_OPEN
from tests.conftest import CharTokenizer, ThinkOpenTokenizer


class ThinkTokenTokenizer(ThinkOpenTokenizer):
    """Tokenizer double with the think tags as single tokens, as the models' own tokenizers have them."""

    TAGS = {THINK_OPEN: 1, THINK_CLOSE: 2}

    def __call__(self, text, add_special_tokens=False):
        ids, i = [], 0
        while i < len(text):
            for tag, tid in self.TAGS.items():
                if text.startswith(tag, i):
                    ids.append(tid)
                    i += len(tag)
                    break
            else:
                ids.append(ord(text[i]) + 4)
                i += 1
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=True):
        inv = {v: k for k, v in self.TAGS.items()}
        return "".join(inv[i] if i in inv else chr(i - 4) for i in ids if i in inv or i >= 4)


def test_tags_and_cutoff_texts():
    assert (THINK_OPEN, THINK_CLOSE) == ("<think>", "</think>")
    # a forced cutoff ends the reasoning: one closing tag, and nothing of the text is left as an answer
    for text in (THINKING_CUTOFF, cutoff_text(), judge_cutoff_text()):
        assert text.count(THINK_CLOSE) == 1 and THINK_OPEN not in text
        assert strip_thinking("reasoning" + text, thinking_open=True).strip() == ""


def test_chat_tokenizer_sees_the_template_open_the_think_block():
    q = ChatTokenizer(ThinkOpenTokenizer(), enable_thinking=True)
    assert q.render([{"role": "user", "content": "q"}]).endswith(THINK_OPEN + "\n") and q.thinking_open
    plain = ChatTokenizer(CharTokenizer(), enable_thinking=True)
    plain.render([{"role": "user", "content": "q"}])
    assert not plain.thinking_open
    # the closing tag as one token id, when the tokenizer has it as one
    assert q.close_token_id is None
    t = ChatTokenizer(ThinkTokenTokenizer(), enable_thinking=True)
    assert t.close_token_id == ThinkTokenTokenizer.TAGS[THINK_CLOSE]
    ids = t.encode("a" + THINK_CLOSE + "b")
    assert len(ids) == 3 and t.decode(ids) == "a" + THINK_CLOSE + "b"


def test_vllm_stop_kwargs():
    t = ChatTokenizer(ThinkTokenTokenizer())  # the closing tag is one token: stop on its id
    assert vllm_stop_kwargs(t, [THINK_CLOSE]) == {"stop_token_ids": [t.close_token_id], "include_stop_str_in_output": True}
    assert vllm_stop_kwargs(t, ["```"]) == {"stop": ["```"], "include_stop_str_in_output": True}
    assert vllm_stop_kwargs(t, None) == {} and vllm_stop_kwargs(t, []) == {}
    q = ChatTokenizer(CharTokenizer())  # `</think>` is several char tokens: string stop
    assert vllm_stop_kwargs(q, ["</think>"]) == {"stop": ["</think>"], "include_stop_str_in_output": True}


def test_chat_template_kwargs_forwarded_and_configurable():
    from src.config import load_config

    class KwTokenizer(CharTokenizer):
        seen = {}

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
            KwTokenizer.seen = dict(kwargs)
            return super().apply_chat_template(messages, tokenize, add_generation_prompt)

    chat = ChatTokenizer(KwTokenizer(), enable_thinking=True, chat_template_kwargs={"low_effort": True})
    chat.render([{"role": "user", "content": "q"}])
    assert KwTokenizer.seen == {"enable_thinking": True, "low_effort": True}
    # rendered without thinking (the judge's logits mode): the effort setting is meaningless and left out
    chat.render([{"role": "user", "content": "q"}], enable_thinking=False)
    assert KwTokenizer.seen == {"enable_thinking": False}
    chat.render([{"role": "user", "content": "q"}], enable_thinking=True)
    assert KwTokenizer.seen == {"enable_thinking": True, "low_effort": True}
    # Nemotron 3 Ultra's only effort switch ("{reasoning effort: efficient}") is dropped the same way
    ultra = ChatTokenizer(KwTokenizer(), enable_thinking=True, chat_template_kwargs={"medium_effort": True})
    ultra.render([{"role": "user", "content": "q"}])
    assert KwTokenizer.seen == {"enable_thinking": True, "medium_effort": True}
    ultra.render([{"role": "user", "content": "q"}], enable_thinking=False)
    assert KwTokenizer.seen == {"enable_thinking": False}
    # and Qwen 3.8's
    qwen = ChatTokenizer(KwTokenizer(), enable_thinking=True, chat_template_kwargs={"reasoning_effort": "low"})
    qwen.render([{"role": "user", "content": "q"}])
    assert KwTokenizer.seen == {"enable_thinking": True, "reasoning_effort": "low"}
    qwen.render([{"role": "user", "content": "q"}], enable_thinking=False)
    assert KwTokenizer.seen == {"enable_thinking": False}
    # no effort setting by default; the model configs set their own
    assert load_config(None, []).agent.chat_template_kwargs == {} and load_config(None, []).judge.chat_template_kwargs == {}
    cfg = load_config(None, ["agent.chat_template_kwargs.low_effort=true", "judge.chat_template_kwargs.reasoning_effort=low"])
    assert cfg.agent.chat_template_kwargs == {"low_effort": True}
    assert cfg.judge.chat_template_kwargs == {"reasoning_effort": "low"}
