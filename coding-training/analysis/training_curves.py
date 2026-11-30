"""The training figure: tests per report and the judge's accuracy on clear pairs over the training steps.

A 2 x 3 grid, tests per report on top and accuracy below, one column per model family, steps 5 to 100 as a 10-step
moving average (the steps so far before step 10). Read from each training run's games.jsonl:

  - every candidate report of every step counts (all games of the pool, whatever turn they are on; a malformed
    report counts as the set it stands for, the previous one);
  - tests per report is the number of assertions in the set the judge saw;
  - clear pairs are correct-vs-buggy pairs and buggy pairs whose hidden-test pass rates differ by 20 points or more;
    a verdict is right when it picks the correct solution, or the one passing more hidden tests (UNCERTAIN is wrong).

    python analysis/training_curves.py RUNS_DIR OUT.png [MODEL=RUN ...]

RUNS_DIR holds the training run dirs. RUN defaults to the model's config name (granite_3b, ...); MODEL=RUN arguments
name other run dirs (a name under RUNS_DIR or a path), e.g. `granite_3b=my_3b_run`.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

MAX_STEP, FIRST_STEP, WINDOW = 100, 5, 10
CLEAR_GAP = 0.2
SOLID, DASHED, UNEVEN = "-", (0, (4, 2)), (0, (7, 2, 2.5, 2))
MODELS = [  # config name = default run name, legend name, family, colour, line style
    ("granite_3b", "Granite 4.2 3B", "granite", "#1f77b4", SOLID),
    ("granite_8b", "Granite 4.2 8B", "granite", "#ff7f0e", DASHED),
    ("granite_30b", "Granite 4.2 30B", "granite", "#2ca02c", UNEVEN),
    ("nemotron3_nano", "Nemotron 3 Nano", "nemotron", "#d62728", SOLID),
    ("nemotron3_super", "Nemotron 3 Super", "nemotron", "#9467bd", DASHED),
    ("nemotron3_ultra", "Nemotron 3 Ultra", "nemotron", "#8c564b", UNEVEN),
    ("qwen36_35b", "Qwen 3.6 35B-A3B", "qwen", "#e377c2", SOLID),
    ("qwen38_27b", "Qwen 3.8 27B", "qwen", "#17becf", DASHED),
]
FAMILIES = [("granite", "Granite 4.2"), ("nemotron", "Nemotron 3"), ("qwen", "Qwen")]
TESTS_TOP = 6  # the top of the tests axis
AXIS_GREY, TEXT = "#555555", "#222222"


def step_series(games_path):
    """Per step 1..MAX_STEP: (sum, count) of the reports' set sizes, and of right verdicts on clear pairs."""
    tests = [[0.0, 0] for _ in range(MAX_STEP)]
    right = [[0.0, 0] for _ in range(MAX_STEP)]
    with open(games_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            g = json.loads(line)
            if g["step"] > MAX_STEP:
                continue
            i = g["step"] - 1
            pa, pb = g["pass_frac"]
            better = None if pa == pb else (0 if pa > pb else 1)
            clear = better is not None and (g["pair_type"] == "correct_vs_buggy" or abs(pa - pb) >= CLEAR_GAP - 1e-9)
            for c in g["candidates"]:
                tests[i][0] += len(c.get("assertions") or [])
                tests[i][1] += 1
                verdict = (c.get("decision") or {}).get("verdict")
                if clear and verdict is not None:
                    right[i][0] += float(verdict == "AB"[better])
                    right[i][1] += 1
    return tests, right


def moving(series):
    """(steps, values) from FIRST_STEP on: the reports of the last WINDOW steps pooled."""
    xs, ys = [], []
    for i in range(FIRST_STEP - 1, len(series)):
        window = series[max(0, i - WINDOW + 1):i + 1]
        total, n = sum(s for s, _ in window), sum(c for _, c in window)
        if n:
            xs.append(i + 1)
            ys.append(total / n)
    return xs, ys


def style(ax, bottom):
    ax.set_xlim(0, MAX_STEP)
    ax.set_xticks(range(0, MAX_STEP + 1, 20))
    if bottom:
        ax.set_xlabel("Training step")
    ax.grid(True, axis="y", color="#e3e3e3", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main():
    args = sys.argv[1:]
    runs_of = dict(a.split("=", 1) for a in args if "=" in a)
    paths = [a for a in args if "=" not in a]
    if len(paths) != 2:
        sys.exit(__doc__)
    runs_dir, out = Path(paths[0]), Path(paths[1])
    tests, acc = {}, {}
    for cfg, *_ in MODELS:
        t, r = step_series(runs_dir / runs_of.get(cfg, cfg) / "games.jsonl")
        tests[cfg], acc[cfg] = moving(t), moving(r)
    assert max(max(ys) for _, ys in tests.values()) <= TESTS_TOP, "a tests curve runs above the axis"

    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 6.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "text.color": TEXT, "axes.labelcolor": TEXT,
        "axes.edgecolor": AXIS_GREY, "axes.linewidth": 0.7, "xtick.color": AXIS_GREY, "ytick.color": AXIS_GREY,
        "xtick.labelcolor": TEXT, "ytick.labelcolor": TEXT, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.major.size": 3, "ytick.major.size": 3, "lines.linewidth": 1.5, "savefig.dpi": 300,
    })
    fig, axes = plt.subplots(2, 3, figsize=(5.5, 2.75), sharex=True, sharey="row", constrained_layout=True)
    fig.get_layout_engine().set(wspace=0.07)  # room between one panel's "100" and the next one's "0"
    for col, (fam, title) in enumerate(FAMILIES):
        top, bottom = axes[0][col], axes[1][col]
        for cfg, label, f, colour, ls in MODELS:
            if f == fam:
                top.plot(*tests[cfg], color=colour, linestyle=ls, label=label)
                xs, ys = acc[cfg]
                bottom.plot(xs, [100 * y for y in ys], color=colour, linestyle=ls, label=label)
        top.set_title(title)
        top.set_ylim(0, TESTS_TOP)
        top.set_yticks(range(0, TESTS_TOP + 1, 2))
        style(top, bottom=False)
        bottom.set_ylim(50, 100)
        bottom.set_yticks(range(50, 101, 10))
        bottom.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
        style(bottom, bottom=True)
        bottom.legend(loc="lower center", frameon=False, handlelength=3.0, labelspacing=0.2, borderaxespad=0.15)
    axes[0][0].set_ylabel("Tests per report")
    axes[1][0].set_ylabel("% correct, clear pairs")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
