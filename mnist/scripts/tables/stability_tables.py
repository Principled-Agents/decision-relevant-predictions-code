"""LaTeX tables of the stability breakdown: mask size and stable share at step 600, mean over seeds,
one table for one digit and one for two digits (run names as in the README).

Each row's runs need <run>/eval/step_600_gs/stability.json (scripts/stability_eval.py). Stability is
always measured at delta = 0.25 (0.25 * sqrt 2 on the summed distance for two digits): a mask is
stable if its decision is within the threshold of the full-image decision and the greedy chain
never reaches the threshold.

Usage: python scripts/tables/stability_tables.py [--runs artifacts/runs] [--out-dir tables]
"""
import argparse
import json
from pathlib import Path

import numpy as np

DELTA = 0.25
STEP = 600
BS = "\\"

# (label, run-name stem); the runs are <stem>_seed0..3
ROWS = [
    ("Base: original setup (64 games $\\times$ 32 candidates, mean over 4 follow-ups)", "k{k}"),
    ("1. Judge trained on agent-sized masks", "k{k}_agentjudge"),
    ("2. Penalty: max over follow-ups instead of mean", "k{k}_maxreply"),
    ("3. 256 games $\\times$ 8 candidates $\\times$ 8 follow-ups, follow-ups reused", "k{k}_reuse8"),
    ("4a. Training $\\delta = 0.2$", "k{k}_reuse8_d020"),
    ("4b. Training $\\delta = 0.1$", "k{k}_reuse8_d010"),
    ("4c. Training $\\delta = 0.05$", "k{k}_reuse8_d005"),
]
# Two digits only: delta = 0.03 did not compress for any seed; shown below a rule, marked.
EXTRA_K2 = ("4d. Training $\\delta = 0.03$$^\\ddagger$", "k2_reuse8_d003")
# Seeds left out of the two-digit means in the paper, because they did not compress (row 2: 172 px)
# or compressed late (row 3: 109 px); marked with a dagger.
EXCLUDED = {"k2_maxreply": [1], "k2_reuse8": [0]}

CAPTION = {
    1: "Step-by-step changes to training and their effect on mask size and stability (28$\\times$28, one digit, "
       "step 600, mean over 4 seeds). Each step keeps the changes above it; changes ($\\Delta$) are relative to the "
       "previous row, so rows 4b and 4c compare against the previous training $\\delta$. Stability is always "
       "measured at $\\delta = 0.25$.",
    2: "Two-digit version of Table~\\ref{tab:stability-breakdown}: two 28$\\times$28 digits sharing one mask "
       "(step 600, mean over 4 seeds unless marked). Each step keeps the changes above it; changes ($\\Delta$) are "
       "relative to the previous row. Stability is measured at $\\delta = 0.25$ on the summed distance, i.e.\\ "
       "threshold $0.25\\sqrt{2}$. $^\\dagger$Mean over 3 seeds: in step 2 the fourth seed did not compress "
       "(172\\,px); in step 3 it compressed late and ended at 109\\,px. $^\\ddagger$No seed compressed "
       "(231--297\\,px); shown for completeness.",
}
LABEL = {1: "tab:stability-breakdown", 2: "tab:stability-breakdown-k2"}


def arm(runs_root: Path, stem: str):
    """(mean mask px, stable %) over the stem's seeds, and the number of seeds used."""
    vals = []
    for seed in range(4):
        if seed in EXCLUDED.get(stem, []):
            continue
        f = runs_root / f"{stem}_seed{seed}" / "eval" / f"step_{STEP}_gs" / "stability.json"
        if not f.exists():
            print(f"missing: {f}")
            continue
        data = json.loads(f.read_text())
        t = DELTA * data.get("threshold_scale", 1.0)  # delta x sqrt K for groups under the sum rule
        reached = np.array([trace[-1] for trace in data["trace"]])
        match = np.array(data["dist_full"]) < t
        vals.append((np.mean(data["final_pixels"]), 100 * (match & (reached < t)).mean()))
    return (np.mean(vals, axis=0) if vals else None), len(vals)


def table(runs_root: Path, k: int) -> str:
    rows = [(label, stem.format(k=k)) for label, stem in ROWS]
    if k == 2:
        rows.append(EXTRA_K2)
    body, prev = [], None
    for label, stem in rows:
        m, n = arm(runs_root, stem)
        if m is None:
            body.append(f"{label} & & & & {BS}{BS}")
            continue
        if stem in EXCLUDED:
            label += "$^\\dagger$"
        if stem == EXTRA_K2[1]:
            body.append(f"{BS}midrule")
        m = np.round(m, 1)  # the changes are differences of the numbers shown
        d_px = "" if prev is None else f"{m[0] - prev[0]:+.1f}"
        d_st = "" if prev is None else f"{m[1] - prev[1]:+.1f}"
        body.append(f"{label} & {m[0]:.1f} & {d_px} & {m[1]:.1f} & {d_st} {BS}{BS}")
        print(f"k={k} {stem}: {n} seeds, {m[0]:.1f} px, {m[1]:.1f}% stable")
        prev = m
    return "\n".join([
        f"% requires {BS}usepackage{{booktabs}}",
        f"{BS}begin{{table}}[t]",
        f"{BS}centering",
        f"{BS}caption{{{CAPTION[k]}}}",
        f"{BS}label{{{LABEL[k]}}}",
        f"{BS}begin{{tabular}}{{lrrrr}}",
        f"{BS}toprule",
        f"Step & Mask (px) & $\\Delta$ & Stable (\\%) & $\\Delta$ {BS}{BS}",
        f"{BS}midrule",
        *body,
        f"{BS}bottomrule",
        f"{BS}end{{tabular}}",
        f"{BS}end{{table}}",
        "",
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="artifacts/runs")
    ap.add_argument("--out-dir", default="tables")
    args = ap.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    for k, name in ((1, "table_stability_breakdown.tex"), (2, "table_stability_breakdown_k2.tex")):
        out = Path(args.out_dir) / name
        out.write_text(table(Path(args.runs), k), encoding="utf-8")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
