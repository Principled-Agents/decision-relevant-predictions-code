"""Figure 2: Claude Opus 5 writes the tests, Claude Sonnet 5 judges them without seeing the
code; the judge's accuracy against the number of tests per report, for the twelve prompts.

    python scripts/paper/figure2.py                  # paper/figure2.pdf and .png
    python scripts/paper/figure2.py --normalized     # paper/figure2_normalized.*

A point pools a prompt's four runs (configs/opus5_sonnet5.yaml): 200 pairs (110 eval, 90
train), each in both orders, 400 games. Accuracy counts an UNCERTAIN verdict or a malformed
report as a miss; --normalized counts only the decided verdicts. Vertical bars: 95% Wilson
intervals. The x axis is logarithmic and reversed, smaller sets to the right. The names
sit at offsets chosen by hand for the paper's points (LABELS), so they may collide on the
points of other runs; --normalized places them automatically, as Figure 5 does.
"""

import math

from common import (FAINT, FAMILY, INK, LEADER, LEGEND, LEVELS, MARKERS, TEXT_WIDTH, arguments, display,
                    label_points, level_games, name, point, print_style, save)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

HEIGHT = 2.15  # inches
# where each prompt's name goes: offset from its point in points, and the alignment; a name further than LEADER_MIN
# points away gets a leader line
LABELS = {
    "SO-target-set": (-5, 6, "right", "bottom"),
    "SO-reward+strategy": (-20, -40, "right", "top"),
    "SO-reward": (-9, -19, "right", "top"),
    "R-reward": (12, -9, "left", "top"),
    "R-reward+strategy": (5, 8, "left", "bottom"),
    "R-target-set": (5, 0, "left", "center"),
    "plain": (5, 0, "left", "center"),
    "minimal": (5, 0, "left", "center"),
    "judge": (5, 0, "left", "center"),
    "lean": (6, -12, "left", "top"),
    "firm": (-5, 0, "right", "center"),
    "strict": (5, 0, "left", "center"),
}
LEADER_MIN = 9.0
NAME_SIZE = 6.8


def draw(pts: list, normalized: bool, out) -> None:
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, HEIGHT))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.175, top=0.97)
    for family, (color, marker, ms, z) in MARKERS.items():
        ps = [p for p in pts if FAMILY[p["level"]] == family]
        ax.vlines([p["tests"] for p in ps], [p["lo"] for p in ps], [p["hi"] for p in ps], color=color, lw=0.7,
                  alpha=0.45, zorder=z - 1)
        ax.plot([p["tests"] for p in ps], [p["acc"] for p in ps], marker, ls="none", color=color, ms=ms, mec="white",
                mew=0.5, zorder=z, label=LEGEND[family])
    ax.set_xscale("log", base=2)
    ax.set_xlim(17.5, 1.25)  # reversed: fewer tests, i.e. simpler sets, to the right
    ax.xaxis.set_major_locator(FixedLocator([16, 8, 4, 2]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    lo, hi = (0.80, 0.95) if normalized else (0.60, 0.90)
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_locator(FixedLocator([round(lo + 0.05 * i, 2) for i in range(int(round((hi - lo) / 0.05)) + 1)]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.2f}"))
    ax.grid(axis="y", color=FAINT, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("Tests per report")
    ax.set_ylabel("Judge accuracy, among decided verdicts" if normalized else "Judge accuracy")
    ax.legend(loc="lower left", frameon=False, handlelength=1.0, handletextpad=0.5, borderaxespad=0.3,
              labelspacing=0.3)
    if normalized:  # the names placed for the paper's metric would collide: placed automatically instead
        fig.canvas.draw()
        label_points(fig, ax, pts, NAME_SIZE, LEADER_MIN)
    else:
        for p in pts:
            dx, dy, ha, va = LABELS[name(p["level"])]
            far = math.hypot(dx, dy) > LEADER_MIN
            ax.annotate(display(p["level"]), (p["tests"], p["acc"]), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va=va, fontsize=NAME_SIZE, color=INK, zorder=6,
                        arrowprops=dict(arrowstyle="-", color=LEADER, lw=0.45, shrinkA=0, shrinkB=2.2) if far else None)
    save(fig, out)
    plt.close(fig)


def main():
    ap = arguments(__doc__)
    ap.add_argument("--normalized", action="store_true", help="accuracy among the decided verdicts")
    args = ap.parse_args()
    print_style()
    pts = [{"level": level, **point(level_games(args.runs, "opus5_sonnet5", level), args.normalized)} for level in LEVELS]
    for p in sorted(pts, key=lambda p: -p["tests"]):
        print(f"{name(p['level']):<20} n={p['n']}  tests {p['tests']:5.2f}  acc {p['acc']:.3f} [{p['lo']:.3f}, {p['hi']:.3f}]")
    out = args.out / ("figure2_normalized" if args.normalized else "figure2")
    draw(pts, args.normalized, out)
    print(f"wrote {out}.pdf and .png")


if __name__ == "__main__":
    main()
