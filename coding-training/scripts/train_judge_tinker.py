#!/usr/bin/env python
"""Train the distilled logits judge on Tinker: scripts/train_judge.py's training, with the LoRA, the optimizer and
the forward-backward passes on Tinker instead of a local GPU.

    python scripts/train_judge_tinker.py --config configs/qwen38_27b.yaml \
        --data "<artifacts>/runs/judge_data_qwen38_27b" --eval-parts 7 --out "<artifacts>/runs/judge_lora_qwen38_27b"

The examples are train_judge.py's (train_judge.Examples: every context in both A/B orders, the no-reasoning prompt
ending in `VERDICT:` exactly as the deployed judge renders it, judge.judge_direct_prefix), and so is the loss: the
cross-entropy of the reasoning judge's vote shares against the model's un-normalised next-token probabilities of
the three verdicts' first tokens. Here each example is one datum whose last position has the three tokens as
targets, weighted by the shares (Tinker's cross_entropy takes several targets per position and sums w * -log p).
An optimizer step takes --grad-accum contexts (both orders each), Adam at train_judge.py's learning rate with
weight decay 0 and gradients clipped at 1.0, as train_judge.py's AdamW; training stops after --max-steps steps or
when every training context has been used once. The LoRA has rank train.lora.r on the attention and MLP layers.

Evaluation (the base model first, the final adapter last) reads the three log-probabilities with one request per
example (tinker_backend.read_token_logprobs) and reports train_judge.py's metrics (train_judge.eval_metrics).
<out>/final.json holds the final sampler weights' path (what judge.tinker_path takes) and the state's;
metrics.jsonl keeps the evaluations. The API key: TINKER_API_KEY, or tinker.api_key_file.
"""

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import load_config, resolve_path  # noqa: E402
from src.data import load_dataset  # noqa: E402
from src.policy import ChatTokenizer  # noqa: E402
from src.tinker_backend import load_api_key, model_input, read_token_logprobs, service_client  # noqa: E402
from src.utils import setup_logging  # noqa: E402
from train_judge import EVAL_LIMIT, JUDGE_DRAW, LR, SEED, Examples, eval_metrics, load_records, parse_parts, record_key  # noqa: E402

EVAL_THREADS = 32  # evaluation requests in flight


def judge_datum(item: dict, scale: float):
    """One example as a cross_entropy datum: the prompt as input; at its last position the three verdict tokens,
    weighted by the target shares times `scale`; every other position a zero-weight placeholder target."""
    import tinker

    prefix = item["prefix"]
    L = len(prefix)
    k = len(item["firsts"])
    targets = [[prefix[i + 1]] * k for i in range(L - 1)] + [list(item["firsts"])]
    weights = [[0.0] * k for _ in range(L - 1)] + [[float(t) * scale for t in item["target"]]]
    return tinker.Datum(model_input=model_input(prefix), loss_fn_inputs={"target_tokens": targets, "weights": weights})


def score_items(client, items, threads: int):
    """The three verdict log-probabilities of every item, `threads` requests at a time."""

    def one(item):
        prefix, firsts = item["prefix"], item["firsts"]
        return read_token_logprobs(client, prefix + [firsts[0]], len(prefix), firsts)

    with ThreadPoolExecutor(max_workers=max(1, threads)) as ex:
        return list(ex.map(one, items))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], help="dot.path=value config override")
    ap.add_argument("--data", required=True, nargs="+", help="judge_data run dirs (their contexts.jsonl) and/or files")
    ap.add_argument("--eval-parts", default="7", help="the parts held out for evaluation; every other part trains")
    ap.add_argument("--out", required=True, help="output directory (project-relative or absolute)")
    ap.add_argument("--grad-accum", type=int, default=8, help="contexts (both orders each) per optimizer step")
    ap.add_argument("--max-steps", type=int, default=100, help="stop after this many optimizer steps (0: every context once)")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    cfg.data.evalplus_files = list(JUDGE_DRAW)
    out = resolve_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = setup_logging(out)
    load_api_key(cfg.tinker)
    svc = service_client(cfg.tinker)
    rng = random.Random(SEED)
    eval_parts = set(parse_parts(args.eval_parts))

    from transformers import AutoTokenizer

    dataset = load_dataset(cfg.data)  # the labels are in the records; the programs are all that is needed
    chat = ChatTokenizer(AutoTokenizer.from_pretrained(cfg.judge.model), chat_template_kwargs=cfg.judge.chat_template_kwargs)
    records = load_records([resolve_path(d) for d in args.data])
    eval_recs = [r for r in records if r["part"] in eval_parts]
    if not eval_recs:
        sys.exit(f"no records of the eval parts {sorted(eval_parts)} in {args.data}")
    rng.shuffle(eval_recs)
    eval_recs = eval_recs[:EVAL_LIMIT]
    eval_ex = Examples(cfg, dataset, chat, eval_recs)
    log.info("eval set: %d contexts of parts %s (%d examples)", len(eval_recs), sorted(eval_parts), len(eval_ex))
    metrics = open(out / "metrics.jsonl", "a")

    def evaluate(client, label: str, extra: dict = None) -> dict:
        rows = score_items(client, eval_ex.items, EVAL_THREADS)
        m = eval_metrics(eval_ex.items, rows, label, log)
        m.update(extra or {})
        metrics.write(json.dumps(m) + "\n")
        metrics.flush()
        return m

    evaluate(svc.create_sampling_client(base_model=cfg.judge.model), "base")

    rank = cfg.train.lora.r
    training_client = svc.create_lora_training_client(base_model=cfg.judge.model, rank=rank, seed=SEED,
                                                      train_mlp=True, train_attn=True, train_unembed=False)
    log.info("tinker LoRA: %s, rank %d", cfg.judge.model, rank)
    import tinker

    adam = tinker.AdamParams(learning_rate=LR, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0, grad_clip_norm=1.0)
    train_recs = [r for r in records if r["part"] not in eval_parts]
    rng.shuffle(train_recs)
    items = Examples(cfg, dataset, chat, train_recs).items
    rng.shuffle(items)
    log.info("training on %d contexts (%d examples)", len(train_recs), len(items))
    batch_size = 2 * args.grad_accum  # examples: contexts x orders

    step, loss, t0 = 0, float("nan"), time.perf_counter()
    for start in range(0, len(items), batch_size):
        if args.max_steps and step >= args.max_steps:
            log.info("reached --max-steps %d", args.max_steps)
            break
        batch = items[start:start + batch_size]
        datums = [judge_datum(it, 1.0 / len(batch)) for it in batch]
        fb = training_client.forward_backward(datums, "cross_entropy")
        opt = training_client.optim_step(adam)
        res = fb.result()
        opt.result()
        step += 1
        loss = float((getattr(res, "metrics", None) or {}).get("loss:sum", float("nan")))
        if step % 10 == 0:
            log.info("step %d: loss %.4f (%d examples, %.0fs)", step, loss, min(step * batch_size, len(items)),
                     time.perf_counter() - t0)
    state = training_client.save_state("final")
    sampler = training_client.save_weights_for_sampler("final")
    final = {"step": step, "sampler_path": sampler.result().path, "state_path": state.result().path,
             "base_model": cfg.judge.model, "rank": rank}
    (out / "final.json").write_text(json.dumps(final, indent=2))
    evaluate(svc.create_sampling_client(model_path=final["sampler_path"]), "final",
             {"step": step, "loss": loss, "examples_trained": min(step * batch_size, len(items))})
    log.info("done: %d steps, %d contexts used once; judge.tinker_path: %s", step,
             len({record_key({"case_id": it["case_id"], "context": it["context"]}) for it in items[:step * batch_size]}),
             final["sampler_path"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
