"""LaTeX table of the evaluation of the main runs at one checkpoint: one row per seed plus a pooled
row per digit count (runs k1_seed0..3 and k2_seed0..3, see the README).

Each run needs <run>/eval/step_<STEP>/summary.json and games.jsonl (src.evaluate).

Usage: python scripts/tables/eval_table.py [step] [--runs artifacts/runs] [--out-dir tables]
"""
import argparse
import json
from pathlib import Path

import numpy as np

BS = "\\"


def pct(x):
    return "--" if x is None else f"{100 * x:.1f}"


def line(first, seed, r):
    return (f"{first} & {seed} & {r['mean']:.1f} & {r['median']:g} & {pct(r['acc'])} & {pct(r['allc'])} & "
            f"{pct(r['match'])} & {pct(r['cand'])} {BS}{BS}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", type=int, nargs="?", default=1000)
    ap.add_argument("--runs", default="artifacts/runs")
    ap.add_argument("--out-dir", default="tables")
    args = ap.parse_args()
    step = args.step

    rows, pooled_px = [], {}
    for k in (1, 2):
        for seed in range(4):
            d = Path(args.runs) / f"k{k}_seed{seed}" / "eval" / f"step_{step}"
            s = json.loads((d / "summary.json").read_text())
            g = [json.loads(line) for line in (d / "games.jsonl").read_text().splitlines() if line]
            px = np.array([r["final_pixels"] for r in g])
            pooled_px.setdefault(k, []).extend(px)
            rows.append(dict(k=k, seed=str(seed), mean=px.mean(), median=np.median(px),
                             acc=s["general"]["proportion_final_top_digit_correct"],
                             allc=s["general"].get("proportion_final_group_all_correct"),
                             match=np.mean([r["match"] for r in g]),
                             cand=s["R_S_delta"]["proportion_candidates"]))

    body = []
    for k in (1, 2):
        group = [r for r in rows if r["k"] == k]
        body += [line(str(k) if i == 0 else "", r["seed"], r) for i, r in enumerate(group)]
        # 400 games per seed, so the pooled mean and shares are the seed means; the median is over
        # all games
        pooled = {key: None if group[0][key] is None else np.mean([r[key] for r in group])
                  for key in ("mean", "acc", "allc", "match", "cand")}
        pooled["median"] = np.median(pooled_px[k])
        body += [f"{BS}cmidrule(l){{2-8}}", line("", f"{BS}textit{{all}}", pooled)]
        if k == 1:
            body.append(f"{BS}midrule")

    tex = f"""% Requires {BS}usepackage{{booktabs}}
{BS}begin{{table}}[t]
{BS}centering
{BS}caption{{Evaluation of each seed at the end of training (step {step}) on full-resolution ($28{BS}times28$) MNIST.
Each seed plays 8 games on each of the first 50 test images (1 digit) or test pairs (2 digits), 400 games per seed;
the {BS}emph{{all}} rows pool the 1600 games of the four seeds.
Mask size is the number of pixels revealed by the final mask. Judge correct is the share of digits the judge
classifies correctly through the final mask, per digit and with every digit of the game correct. Decision match is the
share of games whose final decision is within the threshold of the full-image decision. Stable is the share of final
masks for which the evaluation's search found no additional pixels, up to the full image, that change the decision.
The judge classifies all full images correctly.}}
{BS}label{{tab:mnist-eval-{step}}}
{BS}small
{BS}begin{{tabular}}{{@{{}}llrrrrrr@{{}}}}
{BS}toprule
 & & {BS}multicolumn{{2}}{{c}}{{Mask size (px)}} & {BS}multicolumn{{2}}{{c}}{{Judge correct ({BS}%)}} & Decision & Stable {BS}{BS}
{BS}cmidrule(lr){{3-4}} {BS}cmidrule(lr){{5-6}}
Digits & Seed & Mean & Median & Per digit & All digits & match ({BS}%) & ({BS}%) {BS}{BS}
{BS}midrule
""" + "\n".join(body) + f"""
{BS}bottomrule
{BS}end{{tabular}}
{BS}end{{table}}
"""
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    out = Path(args.out_dir) / f"table_mnist_eval{step}.tex"
    out.write_text(tex, encoding="utf-8")
    print(tex)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
