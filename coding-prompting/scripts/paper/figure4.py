"""Figure 4: ChatGPT Sol 6 writes the tests, ChatGPT Luna 6 judges them without seeing the
code; the judge's accuracy against the number of tests per report, for the twelve prompts.

    python scripts/paper/figure4.py                  # paper/figure4.pdf and .png
    python scripts/paper/figure4.py --normalized     # paper/figure4_normalized.*

A point pools a prompt's runs (configs/sol6_luna6.yaml) on Figure 4's 200 pairs
(data/run_order.json), each in both orders: 400 games. Accuracy counts an UNCERTAIN verdict
or a malformed report as a miss (--normalized: among the decided verdicts only). Vertical
bars: 95% percentile intervals from 10,000 bootstrap resamples of the tasks (a task's
pairs, in both orders, stay together); the same resampling weights for every prompt.
"""

import math

import numpy as np

from common import FAMILY, LEGEND, LEVELS, arguments, level_games, name, save

import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.ticker import FormatStrFormatter, NullFormatter  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

SEED = 20260926
RESAMPLES = 10_000
# family -> (colour, marker, marker size)
MARKERS = {"standard": ("#2a78d6", "o", 7.0), "second_opinion": ("#d9581f", "s", 6.6), "rebuttal": ("#d9581f", "D", 6.6)}
DISPLAY = {"target": r"SO-$\Pi^{*}$", "target_plus_fixed": r"R-$\Pi^{*+}$"}
NAME_SIZE = 11.5
INK, LEADER = "#1a1a1a", "#888888"


def task_bootstrap(games: list, normalized: bool) -> dict:
    """The point and its 95% interval, the tasks resampled with replacement."""
    tasks = sorted({g["task_id"] for g in games})
    index = {t: i for i, t in enumerate(tasks)}
    totals = np.zeros((len(tasks), 4))  # per task: games, correct, decided (A or B), well-formed
    sizes = 0
    for g in games:
        well = not g["malformed"]
        right = well and g["decision"]["verdict"] == "AB"[g["better_index"]]
        totals[index[g["task_id"]]] += [1, right, g["decision"]["verdict"] in ("A", "B"), well]
        sizes += len(g["assertions"]) if well else 0
    # the same weights for every prompt (the same tasks): the generator is seeded afresh
    weights = np.random.default_rng(SEED).multinomial(len(tasks), np.full(len(tasks), 1 / len(tasks)), size=RESAMPLES)
    sampled = weights @ totals
    point = totals.sum(axis=0)
    denominator = 2 if normalized else 0
    ratios = sampled[:, 1] / sampled[:, denominator]
    lo, hi = np.quantile(ratios[np.isfinite(ratios)], [0.025, 0.975])
    return {"n": int(point[0]), "acc": float(point[1] / point[denominator]), "lo": float(lo), "hi": float(hi),
            "tests": sizes / point[3]}


# ---------------------------------------------------------------------------
# The names: each at the cheapest clear spot around its point, with a hairline leader
# ---------------------------------------------------------------------------

RADII = (9, 16, 24, 34, 46, 60, 78, 96)  # points
ANGLES = tuple(range(0, 360, 30))


def _anchor(angle_deg: float):
    """(ha, va) that keeps a name on the far side of its offset from the point."""
    c, s_ = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    ha = "left" if c > 0.35 else "right" if c < -0.35 else "center"
    va = "bottom" if s_ > 0.35 else "top" if s_ < -0.35 else "center"
    return ha, va


def _segment_hits(p0, p1, boxes, step=2.0) -> int:
    """How many of the boxes the segment p0-p1 (display coordinates) passes through."""
    x0, y0 = p0
    x1, y1 = p1
    n = max(2, int(math.hypot(x1 - x0, y1 - y0) / step))
    hit = set()
    for i in range(n + 1):
        t = i / n
        x, y = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
        for k, bx in enumerate(boxes):
            if k not in hit and bx.contains(x, y):
                hit.add(k)
    return len(hit)


def place_labels(fig, ax, annotations, points_xy) -> None:
    """Place each name at the cheapest position around its point. Candidates are RADII x ANGLES
    offsets; a candidate costs its distance from the point, plus heavy penalties for a text box
    that leaves the axes or overlaps a placed name, a marker or the legend, lighter ones for
    lying on an error bar, and for a leader that crosses a placed name or another point's
    marker. Points in the most crowded neighbourhoods are placed first, so they take the near
    positions while they are free."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes_box = ax.get_window_extent(renderer)
    px = fig.dpi / 72  # pixels per point
    marker = 4 * px
    markers = [Bbox.from_extents(x - marker, y - marker, x + marker, y + marker) for x, y in ax.transData.transform(points_xy)]
    hard = list(markers)  # names must not cover these
    legend = ax.get_legend()
    if legend is not None:
        hard.append(legend.get_window_extent(renderer))
    bars = []
    for coll in ax.collections:
        for seg in coll.get_segments():
            pts = ax.transData.transform(seg)
            for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
                n = max(1, int(math.hypot(x1 - x0, y1 - y0) / 3.0))
                for i in range(n + 1):
                    t = i / n
                    x, y = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
                    bars.append(Bbox.from_extents(x - 1, y - 1, x + 1, y + 1))
    placed = []  # the text boxes of the names placed so far
    anchors = [ax.transData.transform(a.xy) for a in annotations]
    # crowding: how many other points sit within 45 points of this one
    order = sorted(range(len(annotations)),
                   key=lambda i: -sum(math.hypot(x - anchors[i][0], y - anchors[i][1]) < 45 * px for x, y in anchors))
    for i in order:
        ann, pt = annotations[i], anchors[i]
        best, best_cost = None, None
        for r in RADII:
            for ang in ANGLES:
                dx, dy = r * math.cos(math.radians(ang)), r * math.sin(math.radians(ang))
                ha, va = _anchor(ang)
                ann.xyann = (dx, dy)
                ann.set_ha(ha)
                ann.set_va(va)
                box = Text.get_window_extent(ann, renderer).padded(1.5)  # the text alone, not its leader
                cost = r
                if not (axes_box.contains(box.x0, box.y0) and axes_box.contains(box.x1, box.y1)):
                    cost += 10000
                cost += 1000 * sum(box.overlaps(b) for b in placed)
                cost += 1000 * sum(box.overlaps(b) for b in hard)
                cost += 40 * sum(box.overlaps(b) for b in bars) / 4
                # the leader: from the point to the box edge nearest it
                edge = (min(max(pt[0], box.x0), box.x1), min(max(pt[1], box.y0), box.y1))
                cost += 500 * _segment_hits(pt, edge, placed + [b for k, b in enumerate(markers) if k != i])
                if best_cost is None or cost < best_cost:
                    best, best_cost = (dx, dy, ha, va, box), cost
        dx, dy, ha, va, box = best
        ann.xyann = (dx, dy)
        ann.set_ha(ha)
        ann.set_va(va)
        placed.append(box)


def draw(rows: list, normalized: bool, out) -> None:
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 12,
        "axes.linewidth": 1.1, "axes.edgecolor": "#555555",
        "xtick.color": "#555555", "ytick.color": "#555555",
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
    })
    fig, ax = plt.subplots(figsize=(11.6, 4.6))
    fig.subplots_adjust(left=.085, right=.985, bottom=.18, top=.97)
    for family, (color, marker, ms) in MARKERS.items():
        group = [r for r in rows if FAMILY[r["level"]] == family]
        xs, ys = [r["tests"] for r in group], [r["acc"] for r in group]
        ax.errorbar(xs, ys, yerr=[[r["acc"] - r["lo"] for r in group], [r["hi"] - r["acc"] for r in group]],
                    fmt="none", ecolor=color, elinewidth=.85, alpha=.32, capsize=0, zorder=2)
        ax.plot(xs, ys, linestyle="none", marker=marker, markersize=ms, markeredgewidth=0, color=color, alpha=.9,
                label=LEGEND[family], zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(18, .8)  # reversed: fewer tests, i.e. simpler sets, to the right
    ax.set_xticks([16, 8, 4, 2, 1], labels=["16", "8", "4", "2", "1"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    # every interval in view, on a grid of 0.05
    y_from = min(.6, math.floor(min(r["lo"] for r in rows) * 20) / 20)
    y_to = max(.9, math.ceil(max(r["hi"] for r in rows) * 20) / 20)
    ax.set_ylim(y_from, y_to)
    ax.set_yticks([i / 20 for i in range(round(y_from * 20), round(y_to * 20) + 1)])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.grid(axis="y", color="#dedede", linewidth=.85)
    ax.set_axisbelow(True)
    ax.set_xlabel("Tests per report", fontsize=15, labelpad=9)
    ax.set_ylabel("Judge accuracy, among decided verdicts" if normalized else "Judge accuracy", fontsize=15, labelpad=8)
    ax.tick_params(axis="both", labelsize=12.5, length=5, width=1, pad=6)
    ax.tick_params(axis="x", which="minor", length=3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower left", frameon=False, fontsize=12, handlelength=1, borderpad=.25, labelspacing=.2,
              handletextpad=.5)
    ordered = sorted(rows, key=lambda r: -r["acc"])
    points = [(r["tests"], r["acc"]) for r in ordered]
    annotations = [ax.annotate(DISPLAY.get(r["level"], name(r["level"])), xy, xytext=(3, 2), textcoords="offset points",
                               fontsize=NAME_SIZE, color=INK, zorder=4,
                               arrowprops=dict(arrowstyle="-", lw=.7, color=LEADER, shrinkA=0, shrinkB=1.5))
                   for r, xy in zip(ordered, points)]
    place_labels(fig, ax, annotations, points)
    save(fig, out, dpi=240)
    plt.close(fig)


def main():
    ap = arguments(__doc__)
    ap.add_argument("--normalized", action="store_true", help="accuracy among the decided verdicts")
    args = ap.parse_args()
    rows = [{"level": level, **task_bootstrap(level_games(args.runs, "sol6_luna6", level), args.normalized)}
            for level in LEVELS]
    for r in rows:
        print(f"{name(r['level']):<20} n={r['n']}  tests {r['tests']:5.2f}  acc {r['acc']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]")
    out = args.out / ("figure4_normalized" if args.normalized else "figure4")
    draw(rows, args.normalized, out)
    print(f"wrote {out}.pdf and .png")


if __name__ == "__main__":
    main()
