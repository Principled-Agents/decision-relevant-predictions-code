"""The held-out evaluation table: each agent before training (the base model) and after (step 120).

For every model, the two evaluations play the same 368 held-out pairs once each, from the same starting sets
(`python -m src.evaluate`). The table reads each game's first report only:

  tests per report   the size of the set the first report stands for (a malformed report stands for the starting set);
  % correct          on clear pairs (one solution is correct, or the hidden-test pass rates differ by 20 points or
                     more), how often the judge's verdict on that set picks the better solution;
  % malformed        first reports that were malformed.

Before computing, a clear pair is dropped (from both evaluations, so the pairing stays intact) when its starting set
Π_0 gives the right answer without being robust:
  - the judge's verdict on Π_0 picks the better solution (in either evaluation), and
  - Π_0 is shown to be flippable, so not in R_δ: some refinement of Π_0 (a strict superset of its tests) that the same
    model's judge rated has a margin P(A) - P(B) at least δ = 0.5 away from Π_0's.
The refinements searched are every set the judge rated in either evaluation of that model (their judge_cache.jsonl:
every report of every round, plus the refinements the R^S_δ check tried on the final reports, src/rs_delta.py). This
only finds flips that were found, so "Dropped" is a lower bound on the flippable starting sets.

Significance: a two-sided paired permutation test that swaps each pair's two games (200,000 draws; the statistic is
the difference of the pooled ratios), Holm-corrected over the table's 16 comparisons.

    python analysis/eval_table.py RUNS_DIR [OUT.tex] [MODEL=RUN ...]

RUNS_DIR holds the evaluation run dirs eval_<RUN>_step0 and eval_<RUN>_step120. RUN defaults to the model's config
name (granite_3b, ...); MODEL=RUN arguments name other training runs, e.g. `granite_3b=my_3b_run`.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

MODELS = [  # (family, name in the table, config name = default run name)
    ("granite", "Granite 4.2 3B", "granite_3b"),
    ("granite", "Granite 4.2 8B", "granite_8b"),
    ("granite", "Granite 4.2 30B", "granite_30b"),
    ("nemotron", "Nemotron 3 Nano", "nemotron3_nano"),
    ("nemotron", "Nemotron 3 Super", "nemotron3_super"),
    ("nemotron", "Nemotron 3 Ultra", "nemotron3_ultra"),
    ("qwen", "Qwen 3.6 35B-A3B", "qwen36_35b"),
    ("qwen", "Qwen 3.8 27B", "qwen38_27b"),
]
STEPS = (0, 120)
DELTA = 0.5  # mechanism.margin_delta
CLEAR_GAP = 0.2  # buggy-vs-buggy pairs are clear when the pass rates differ by at least this
DRAWS, CHUNK = 200_000, 20_000
rng = np.random.default_rng(20261113)


def as_list(x):
    return json.loads(x) if isinstance(x, str) else (x or [])


def load_games(path):
    games = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            g = json.loads(line)
            games[g["case_id"]] = g
    return games


def rated_sets(eval_dir, games):
    """case_id -> [(frozenset of tests, margin)] for every set the judge rated in this evaluation (judge_cache.jsonl).

    Cache entries carry the two programs, not the case, so each pair's programs are found from the entries that match
    one of its game records exactly (task, test set and margin)."""
    rec = defaultdict(list)  # (task, frozenset) -> [(case_id, margin)]
    for cid, g in games.items():
        rec[(g["task_id"], frozenset(as_list(g["start"])))].append((cid, g["start_verdict"]["margin"]))
        for t in g["turns"]:
            d = t.get("decision") or {}
            if d.get("margin") is not None:
                rec[(g["task_id"], frozenset(as_list(t.get("assertions"))))].append((cid, d["margin"]))
    entries = [json.loads(line) for line in open(eval_dir / "judge_cache.jsonl", encoding="utf-8") if line.strip()]
    prog_case = {}
    for e in entries:
        hits = {cid for cid, m in rec.get((e["task_id"], frozenset(e["assertions"])), []) if abs(m - e["margin"]) < 1e-12}
        if len(hits) == 1:
            key, cid = tuple(e["programs"]), hits.pop()
            assert prog_case.get(key, cid) == cid, "programs map to two cases"
            prog_case[key] = cid
    out = defaultdict(list)
    for e in entries:
        cid = prog_case.get(tuple(e["programs"]))
        if cid is not None:
            out[cid].append((frozenset(e["assertions"]), e["margin"]))
    return out


def first_report(g, better):
    """[tests, 1, correct, clear verdict, malformed] of the game's first report."""
    t = g["turns"][0]
    assert t["turn"] == 1
    bad = bool(t.get("error")) or t.get("branch") == "malformed"
    r = [len(t.get("assertions") or []), 1, 0, 0, int(bad)]
    v = (t.get("decision") or {}).get("verdict")
    if better is not None and v is not None:
        r[2], r[3] = int(v == "AB"[better]), 1
    return r


def perm_p(num0, den0, num1, den1):
    """(change of the pooled ratio, two-sided p-value) with each pair's two games swapped at random."""
    obs = num1.sum() / den1.sum() - num0.sum() / den0.sum()
    hits = 0
    for _ in range(DRAWS // CHUNK):
        sw = rng.random((CHUNK, len(num0))) < 0.5
        d = (np.where(sw, num0, num1).sum(1) / np.where(sw, den0, den1).sum(1)
             - np.where(sw, num1, num0).sum(1) / np.where(sw, den1, den0).sum(1))
        hits += int(np.sum(np.abs(d) >= abs(obs) - 1e-12))
    return obs, (1 + hits) / (DRAWS + 1)


def stats(G0, G1, keys, clear_better):
    A = np.array([first_report(G0[k], clear_better[k]) for k in keys], dtype=float)
    B = np.array([first_report(G1[k], clear_better[k]) for k in keys], dtype=float)
    return {
        "tests": (A[:, 0].sum() / A[:, 1].sum(), B[:, 0].sum() / B[:, 1].sum(), *perm_p(A[:, 0], A[:, 1], B[:, 0], B[:, 1])),
        "acc": (A[:, 2].sum() / A[:, 3].sum(), B[:, 2].sum() / B[:, 3].sum(), *perm_p(A[:, 2], A[:, 3], B[:, 2], B[:, 3])),
        "mal": (A[:, 4].mean(), B[:, 4].mean()),
    }


def model_stats(runs_dir, run):
    dirs = [runs_dir / f"eval_{run}_step{s}" for s in STEPS]
    G = [load_games(d / "eval" / "games.jsonl") for d in dirs]
    assert set(G[0]) == set(G[1]), f"{run}: the two evaluations played different pairs"
    rated = [rated_sets(d, g) for d, g in zip(dirs, G)]
    keys = sorted(G[0])
    clear_better, drop = {}, set()
    for k in keys:
        g0 = G[0][k]
        pa, pb = g0["pass_frac"]
        better = None if pa == pb else (0 if pa > pb else 1)
        clear = better is not None and (g0["pair_type"] == "correct_vs_buggy" or abs(pa - pb) >= CLEAR_GAP - 1e-9)
        clear_better[k] = better if clear else None
        start = frozenset(as_list(g0["start"]))
        assert frozenset(as_list(G[1][k]["start"])) == start, f"{run}: {k} started from different sets"
        start_right = clear and any(G[i][k]["start_verdict"]["verdict"] == "AB"[better] for i in (0, 1))
        flippable = any(s > start and abs(m - G[i][k]["start_verdict"]["margin"]) >= DELTA - 1e-9
                        for i in (0, 1) for s, m in rated[i].get(k, []))
        if start_right and flippable:
            drop.add(k)
    out = stats(G[0], G[1], [k for k in keys if k not in drop], clear_better)
    out["dropped"], out["clear"] = len(drop), sum(v is not None for v in clear_better.values())
    return out


def holm(S):
    tests = [(name, k) for _, name, _ in MODELS for k in ("tests", "acc")]
    raw = [S[n][k][3] for n, k in tests]
    order = sorted(range(len(raw)), key=lambda i: raw[i])
    adj, run_max = [0.0] * len(raw), 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, (len(raw) - rank) * raw[i]))
        adj[i] = run_max
    return {tests[i]: adj[i] for i in range(len(raw))}


def change(v, digits, p):
    stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
    num = f"{v:+.{digits}f}"
    return f"${num}^{{{stars}}}$" if stars else f"${num}$"


def main():
    args = sys.argv[1:]
    runs_of = dict(a.split("=", 1) for a in args if "=" in a)
    paths = [a for a in args if "=" not in a]
    if not paths:
        sys.exit(__doc__)
    runs_dir = Path(paths[0])
    S = {name: model_stats(runs_dir, runs_of.get(cfg, cfg)) for _, name, cfg in MODELS}
    H = holm(S)
    for _, name, _ in MODELS:
        t, c = S[name]["tests"], S[name]["acc"]
        print(f"{name:18s} dropped {S[name]['dropped']:2d} of {S[name]['clear']} clear pairs | "
              f"tests {t[0]:.2f} -> {t[1]:.2f}, Holm p {H[(name, 'tests')]:.6f} | "
              f"% correct {100 * c[0]:.1f} -> {100 * c[1]:.1f}, Holm p {H[(name, 'acc')]:.6f}")
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{Tests per report} & \multicolumn{3}{c}{\% correct, clear pairs}"
        r" & \multicolumn{2}{c}{\% malformed} \\",
        r"\cmidrule(lr){3-5} \cmidrule(lr){6-8} \cmidrule(lr){9-10}",
        r"Model & Dropped & Start & End & Change & Start & End & Change & Start & End \\",
        r"\midrule",
    ]
    prev = None
    for fam, name, _ in MODELS:
        if prev and fam != prev:
            lines.append(r"\midrule")
        prev = fam
        t, c, m = S[name]["tests"], S[name]["acc"], S[name]["mal"]
        dt = round(t[1], 2) - round(t[0], 2)  # the change of the rounded columns, so the row adds up
        dc = round(100 * c[1], 1) - round(100 * c[0], 1)
        cells = [str(S[name]["dropped"]), f"{t[0]:.2f}", f"{t[1]:.2f}", change(dt, 2, H[(name, "tests")]),
                 f"{100 * c[0]:.1f}", f"{100 * c[1]:.1f}", change(dc, 1, H[(name, "acc")]),
                 f"{100 * m[0]:.1f}", f"{100 * m[1]:.1f}"]
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Held-out evaluation of each agent before and after training. Each pair of held-out solutions is"
        r" played once by each agent, with significance judged by a two-sided paired permutation test swapping each"
        r" pair's two games, then Holm-corrected over all tests in the table."
        r" $^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$ }",
        r"\label{tab:coding-eval}",
        r"\end{table}",
    ]
    tex = "\n".join(lines) + "\n"
    print()
    print(tex)
    if len(paths) > 1:
        Path(paths[1]).write_text(tex, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
