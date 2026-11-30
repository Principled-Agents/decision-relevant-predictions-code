#!/usr/bin/env python
"""Train the distilled logits judge: a LoRA on the judge model that, prompted
with the no-reasoning judge prompt and `VERDICT:` prefilled, puts its
next-token probability on A / B / UNCERTAIN in the proportions the
reasoning judge voted (scripts/judge_data.py).

    python scripts/train_judge.py --config configs/granite_3b.yaml \
        --data "<artifacts>/runs/judge_data_granite_3b" --eval-parts 4 \
        --out "<artifacts>/runs/judge_lora_granite_3b"

Every context is trained on at most once, in both A/B orders (the swapped
order shows B's code and outcomes first and swaps the target), so the
adapter is trained to be position-invariant against the symmetrised
target. The loss is the cross-entropy of the target against the model's
*un-normalised* next-token probabilities of the three verdicts after
`VERDICT:` (the first token of each: ` A`, ` B`, and the first token of
` UNCERTAIN`; the rest of UNCERTAIN is near-deterministic given it), so
probability mass is pushed onto the verdict tokens; at deployment
(judge.mode: logits, OpenAIJudge.verdict_logprobs reads the same first
tokens) the three are normalised. One forward over the prompt per
(context, order), four of them at a time. The prompt is rendered exactly
as the deployed judge renders it (prompts.build_judge_messages with
cot=False; the chat template without thinking, plus `VERDICT:`:
judge.judge_direct_prefix).

`--data` names the labelling run dirs (their contexts.jsonl) or files;
the records of the `--eval-parts` are the evaluation set (400 of them at
most), every other part trains, in shuffled order.

Training stops after `--max-steps` optimizer steps (100: 800 contexts at
`--grad-accum` 8), or when every context has been used once with 0.
Evaluation (before training for the base model, and for the final
adapter): the mean KL of the target from the normalised distribution,
the agreement of the arg-max verdicts, the positional bias (mean total
variation between the two orders' normalised distributions, and mean
p(shown first) - p(shown second)), and the un-normalised mass on the
three verdicts. The adapter (PEFT format) goes to <out>/final;
metrics.jsonl keeps the evaluations. Serve the adapter with
`LORA=judge-lora=<out>/final scripts/serve_judge.sh ...`: the configs'
judge.served_model names it.
"""

import argparse
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.assertions import AssertionSet  # noqa: E402
from src.config import load_config, resolve_path  # noqa: E402
from src.data import load_dataset  # noqa: E402
from src.judge import SWAP, common_prefix_length, judge_direct_prefix  # noqa: E402
from src.policy import ChatTokenizer  # noqa: E402
from src.prompts import PAIR_VERDICTS, build_judge_messages  # noqa: E402
from src.sandbox import Outcome  # noqa: E402
from src.utils import read_jsonl, setup_logging  # noqa: E402

JUDGE_DRAW = ["data/evalplus_he_judge.jsonl"]  # the solutions the contexts were drawn on (scripts/judge_data.py)
LR = 1e-4
MICRO_BATCH = 4  # prompts per forward (items: contexts x orders)
EVAL_LIMIT = 400  # evaluation contexts at most
SEED = 0  # of the shuffles


def parse_parts(spec: str) -> List[int]:
    out = []
    for piece in spec.split(","):
        if "-" in piece:
            a, b = piece.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif piece.strip():
            out.append(int(piece))
    return out


def outcome_of(label: str) -> Outcome:
    if label.startswith("ERROR (") and label.endswith(")"):
        return Outcome("ERROR", label[len("ERROR ("):-1])
    return Outcome(label)


def record_key(rec: dict) -> Tuple[str, int]:
    return rec["case_id"], rec["context"]


def load_records(paths: List[Path]) -> List[dict]:
    """The records of every data path (a run dir's contexts.jsonl, or a
    file), deduplicated by key."""
    records, seen = [], set()
    for p in paths:
        f = p / "contexts.jsonl" if p.is_dir() else p
        for rec in read_jsonl(f):
            k = record_key(rec)
            if k not in seen:
                seen.add(k)
                records.append(rec)
    return records


class Examples:
    """Contexts rendered into (prefix ids, per-verdict continuation ids, target), both orders."""

    def __init__(self, cfg, dataset, chat: ChatTokenizer, records: List[dict]):
        self.cfg, self.dataset, self.chat = cfg, dataset, chat
        self.items = []
        for rec in records:
            task = dataset.tasks[rec["task_id"]]
            sols = {s.solution_id: s for s in dataset.solutions if s.task_id == task.task_id}
            programs = [sols[sid].program for sid in rec["solution_ids"]]
            outcomes = [tuple(outcome_of(l) for l in labels) for labels in rec["outcomes"]]
            for order in (0, 1):
                outs = outcomes if order == 0 else outcomes[::-1]
                progs = programs if order == 0 else programs[::-1]
                target = rec["target"] if order == 0 else {v: rec["target"][SWAP.get(v, v)] for v in PAIR_VERDICTS}
                messages = build_judge_messages(task.description, AssertionSet(tuple(rec["assertions"])), outs, progs,
                                                timeout_s=cfg.sandbox.timeout_s, cot=False)
                prefix = judge_direct_prefix(chat, messages)
                prefix_ids = chat.encode(prefix)
                conts = {}
                for v in PAIR_VERDICTS:
                    ids = chat.encode(prefix + " " + v)
                    if ids[:len(prefix_ids)] != prefix_ids:
                        raise RuntimeError(f"tokenization of {v!r} does not extend the prefix cleanly")
                    conts[v] = ids[len(prefix_ids):]
                # the verdict is read at the first token where the continuations differ (the first one with the
                # real tokenizer; the tokens they share, if any, join the prompt), as OpenAIJudge.verdict_logprobs
                common = common_prefix_length([conts[v] for v in PAIR_VERDICTS])
                firsts = [conts[v][common] for v in PAIR_VERDICTS]
                prefix_ids = prefix_ids + conts[PAIR_VERDICTS[0]][:common]
                self.items.append({"prefix": prefix_ids, "conts": conts, "firsts": firsts,
                                   "target": [target[v] for v in PAIR_VERDICTS],
                                   "order": order, "case_id": rec["case_id"], "context": rec["context"]})

    def __len__(self):
        return len(self.items)


def verdict_logprobs(model, items, device, pad_id: int):
    """(len(items), 3): the log-probability of each verdict's first token as
    the next token after each item's prompt, from one forward over the
    micro-batch of prompts (right-padded)."""
    import torch

    n = max(len(it["prefix"]) for it in items)
    ids = torch.full((len(items), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(items), n), dtype=torch.long)
    for k, it in enumerate(items):
        ids[k, :len(it["prefix"])] = torch.tensor(it["prefix"])
        mask[k, :len(it["prefix"])] = 1
    ids, mask = ids.to(device), mask.to(device)
    logits = model(input_ids=ids, attention_mask=mask).logits
    last = torch.tensor([len(it["prefix"]) - 1 for it in items], device=device)
    logp = torch.log_softmax(logits[torch.arange(len(items), device=device), last].float(), dim=-1)  # (B, vocab)
    firsts = torch.tensor([it["firsts"] for it in items], device=device)  # (B, 3)
    return logp.gather(1, firsts)


def evaluate(model, examples: Examples, device, pad_id: int, label: str, log, micro_batch: int = 4) -> Dict[str, float]:
    import torch

    model.eval()
    rows = []
    with torch.no_grad():
        for start in range(0, len(examples.items), micro_batch):
            chunk = examples.items[start:start + micro_batch]
            rows.extend(verdict_logprobs(model, chunk, device, pad_id).tolist())
    model.train()
    return eval_metrics(examples.items, rows, label, log)


def eval_metrics(items, rows, label: str, log) -> Dict[str, float]:
    """The evaluation of the items from their three verdict log-probabilities (`rows`, un-normalised: the
    next-token log-probabilities of the verdicts' first tokens): the mean KL of the target from the normalised
    distribution, arg-max agreement, the un-normalised verdict mass, and the positional bias."""
    kls, agree, masses, by_key = [], [], [], {}
    for item, lp in zip(items, rows):
        m = max(lp)
        z = sum(math.exp(x - m) for x in lp)
        probs = [math.exp(x - m) / z for x in lp]
        masses.append(sum(math.exp(x) for x in lp))
        t = item["target"]
        kls.append(sum(ti * (math.log(max(ti, 1e-9)) - math.log(max(pi, 1e-9))) for ti, pi in zip(t, probs) if ti > 0))
        if max(t) > 0.5:
            agree.append(int(probs.index(max(probs)) == t.index(max(t))))
        by_key.setdefault((item["case_id"], item["context"]), {})[item["order"]] = probs
    diffs, first_minus_second = [], []
    for k, orders in by_key.items():
        if 0 in orders and 1 in orders:
            p0, p1 = orders[0], orders[1]
            p1_mapped = [p1[PAIR_VERDICTS.index(SWAP.get(v, v))] for v in PAIR_VERDICTS]  # order 2's verdicts, mapped back
            diffs.append(sum(abs(a - b) for a, b in zip(p0, p1_mapped)) / 2)
            # p(the solution shown first): A in order 0, B in order 1
            first_minus_second.append((p0[0] + p1[1]) / 2 - (p0[1] + p1[0]) / 2)
    m = {"label": label, "n": len(items), "kl_mean": statistics.fmean(kls) if kls else float("nan"),
         "argmax_agreement": statistics.fmean(agree) if agree else float("nan"),
         "verdict_mass_mean": statistics.fmean(masses) if masses else float("nan"),
         "order_tv_mean": statistics.fmean(diffs) if diffs else float("nan"),
         "p_first_minus_second": statistics.fmean(first_minus_second) if first_minus_second else float("nan")}
    log.info("eval %s: %s", label, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], help="dot.path=value config override")
    ap.add_argument("--data", required=True, nargs="+",
                    help="judge_data run dirs (their contexts.jsonl) and/or files; the records of all of them")
    ap.add_argument("--eval-parts", default="7", help="the parts held out for evaluation; every other part trains")
    ap.add_argument("--out", required=True, help="adapter directory (project-relative or absolute)")
    ap.add_argument("--grad-accum", type=int, default=8, help="contexts (both orders each) per optimizer step")
    ap.add_argument("--max-steps", type=int, default=100, help="stop after this many optimizer steps (0: use every context once)")
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = load_config(args.config, args.set)
    cfg.data.evalplus_files = list(JUDGE_DRAW)
    out = resolve_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = setup_logging(out)
    eval_parts = set(parse_parts(args.eval_parts))
    rng = random.Random(SEED)

    dataset = load_dataset(cfg.data)  # the labels are in the records; the programs are all that is needed
    tokenizer = AutoTokenizer.from_pretrained(cfg.judge.model)
    chat = ChatTokenizer(tokenizer, chat_template_kwargs=cfg.judge.chat_template_kwargs)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    records = load_records([resolve_path(d) for d in args.data])
    eval_recs = [r for r in records if r["part"] in eval_parts]
    if not eval_recs:
        sys.exit(f"no records of the eval parts {sorted(eval_parts)} in {args.data}")
    rng.shuffle(eval_recs)
    eval_recs = eval_recs[:EVAL_LIMIT]
    eval_ex = Examples(cfg, dataset, chat, eval_recs)
    log.info("eval set: %d contexts of parts %s (%d examples); prefix length median %d tokens", len(eval_recs),
             sorted(eval_parts), len(eval_ex), statistics.median(len(i["prefix"]) for i in eval_ex.items))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # straight onto the GPU: the 30B's 58.6 GB would otherwise pass through host memory
    model = AutoModelForCausalLM.from_pretrained(cfg.judge.model, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
                                                 device_map={"": device} if device == "cuda" else None)
    model.to(device)
    metrics = open(out / "metrics.jsonl", "a")

    def record(m):
        metrics.write(json.dumps(m) + "\n")
        metrics.flush()

    record(evaluate(model, eval_ex, device, pad_id, "base", log, MICRO_BATCH))
    lora = cfg.train.lora
    model = get_peft_model(model, LoraConfig(r=lora.r, lora_alpha=lora.alpha, lora_dropout=lora.dropout,
                                             target_modules=lora.target_modules, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)

    used: Set[Tuple[str, int]] = set()  # contexts with at least one order in an optimizer step
    step, seen, t0 = 0, 0, time.perf_counter()
    batch_size = 2 * args.grad_accum  # items: contexts x orders

    train_recs = [r for r in records if r["part"] not in eval_parts]
    rng.shuffle(train_recs)
    items = Examples(cfg, dataset, chat, train_recs).items
    rng.shuffle(items)
    log.info("training on %d contexts (%d items)", len(train_recs), len(items))
    last_loss = float("nan")
    for start in range(0, len(items), batch_size):
        if args.max_steps and step >= args.max_steps:
            break
        batch = items[start:start + batch_size]
        total = 0.0
        for mb in range(0, len(batch), MICRO_BATCH):
            chunk = batch[mb:mb + MICRO_BATCH]
            lps = verdict_logprobs(model, chunk, device, pad_id)  # (b, 3)
            targets = torch.tensor([it["target"] for it in chunk], device=device, dtype=lps.dtype)
            loss = -(targets * lps).sum() / len(batch)  # un-normalised: the verdicts' own next-token probabilities
            loss.backward()
            total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        seen += len(batch)
        used.update((it["case_id"], it["context"]) for it in batch)
        last_loss = total
        if step % 10 == 0:
            log.info("step %d: loss %.4f (%d items, %d contexts used of %d loaded, %.0fs)", step, total, seen, len(used),
                     len(train_recs), time.perf_counter() - t0)
    if args.max_steps and step >= args.max_steps:
        log.info("reached --max-steps %d", args.max_steps)
    model.save_pretrained(str(out / "final"))
    m = evaluate(model, eval_ex, device, pad_id, "final", log, MICRO_BATCH)
    m.update({"step": step, "contexts_trained": len(used), "contexts_loaded": len(train_recs), "loss": last_loss})
    record(m)
    log.info("done: %d items (%d contexts, none twice) in %d steps, of %d contexts loaded; %s", seen, len(used), step,
             len(train_recs), out / "final")
    return 0


if __name__ == "__main__":
    sys.exit(main())
