"""Figure 5: who writes the tests and who judges them. Claude Opus 5 or GLM 5.3 writes the
tests, Claude Sonnet 5 or GLM 5.3 Flash judges them without seeing the code, for the twelve
prompts of Figure 2 on its 200 pairs, each in both orders: 400 games per point.

    python scripts/paper/figure5.py                  # paper/figure5.pdf and .png
    python scripts/paper/figure5.py --normalized     # paper/figure5_normalized.*

The four panels and where their games are (under runs/, or --runs):
  Opus 5 writes, Sonnet 5 judges         opus5_sonnet5/<run>/
  Opus 5 writes, GLM 5.3 Flash judges    opus5_sonnet5/<run>/rejudge/glm53_glm53flash/
  GLM 5.3 writes, Sonnet 5 judges        glm53_glm53flash/<run>/rejudge/opus5_sonnet5/
  GLM 5.3 writes, GLM 5.3 Flash judges   glm53_glm53flash/<run>/
A re-judge (scripts/rejudge.py) shows the same sets to the other judge. Accuracy counts an
UNCERTAIN verdict or a malformed report as a miss (--normalized: among the decided verdicts
only). Vertical bars: 95% Wilson intervals. Each prompt is named at the nearest spot clear
of the points, the bars and the other names.
"""

import math

from common import (FAINT, FAMILY, LEGEND, LEVELS, MARKERS, TEXT_WIDTH, arguments, display, label_points, level_games,
                    point, print_style, save)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

# (the config whose runs wrote the tests, the config whose judge re-judged them, or None for the run's own judge)
ARMS = {("opus5_sonnet5", None): "Opus 5 writes, Sonnet 5 judges",
        ("opus5_sonnet5", "glm53_glm53flash"): "Opus 5 writes, GLM 5.3 Flash judges",
        ("glm53_glm53flash", "opus5_sonnet5"): "GLM 5.3 writes, Sonnet 5 judges",
        ("glm53_glm53flash", None): "GLM 5.3 writes, GLM 5.3 Flash judges"}
MARKER_SCALE = 0.88  # Figure 2's markers, a little smaller for the smaller panels
NAME_SIZE = 6.0
HEIGHT = 5.4  # inches: room around each panel's cluster for all twelve names
LEADER_MIN = 8.0  # points: a name further out than this gets a leader line


def main():
    ap = arguments(__doc__)
    ap.add_argument("--normalized", action="store_true", help="accuracy among the decided verdicts")
    args = ap.parse_args()
    print_style()
    panels = {arm: [{"level": level, **point(level_games(args.runs, arm[0], level, arm[1]), args.normalized)}
                    for level in LEVELS] for arm in ARMS}
    if args.normalized:  # every interval in view, on a grid of 0.1
        ylim = (math.floor(min(p["lo"] for ps in panels.values() for p in ps) * 20) / 20 - 0.05,
                math.ceil(max(p["hi"] for ps in panels.values() for p in ps) * 10) / 10)
    else:
        ylim = (0.45, 0.9)

    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, HEIGHT), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.075, top=0.905, wspace=0.07, hspace=0.22)
    for (arm, title), ax in zip(ARMS.items(), axes.flat):
        pts = panels[arm]
        for family, (color, marker, ms, z) in MARKERS.items():
            ps = [p for p in pts if FAMILY[p["level"]] == family]
            ax.vlines([p["tests"] for p in ps], [p["lo"] for p in ps], [p["hi"] for p in ps], color=color, lw=0.7,
                      alpha=0.45, zorder=z - 1)
            ax.plot([p["tests"] for p in ps], [p["acc"] for p in ps], marker, ls="none", color=color,
                    ms=ms * MARKER_SCALE, mec="white", mew=0.45, zorder=z)
        ax.set_xscale("log", base=2)
        ax.set_xlim(17.5, 1.1)  # reversed: fewer tests, i.e. simpler sets, to the right; room for names right of the last points
        ax.xaxis.set_major_locator(FixedLocator([16, 8, 4, 2]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_ylim(*ylim)
        ax.yaxis.set_major_locator(FixedLocator([y / 10 for y in range(math.ceil(ylim[0] * 10), math.floor(ylim[1] * 10) + 1)]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.1f}"))
        ax.grid(axis="y", color=FAINT, linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title(title, fontsize=8, pad=4)
    for ax in axes[:, 0]:
        ax.set_ylabel("Judge accuracy, among decided verdicts" if args.normalized else "Judge accuracy")
    for ax in axes[1, :]:
        ax.set_xlabel("Tests per report")
    handles = [Line2D([], [], ls="none", marker=m, color=c, ms=ms, mec="white", mew=0.45, label=LEGEND[family])
               for family, (c, m, ms, _) in MARKERS.items()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 1.0), ncol=3, frameon=False,
               handlelength=1.0, handletextpad=0.4, columnspacing=1.6)

    fig.canvas.draw()  # the final layout, for the names' placement in display space
    for arm, ax in zip(ARMS, axes.flat):
        label_points(fig, ax, panels[arm], NAME_SIZE, LEADER_MIN)
    out = args.out / ("figure5_normalized" if args.normalized else "figure5")
    save(fig, out)
    print(f"wrote {out}.pdf and .png")
    for arm, title in ARMS.items():
        print(title + ": " + ", ".join(f"{display(p['level'])} {p['acc']:.2f}@{p['tests']:.1f}" for p in panels[arm]))


if __name__ == "__main__":
    main()
