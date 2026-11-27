"""The paper's MNIST figure (28x28 runs), sized for the ICLR text width: fig_mnist_combined.

Top row: (a) mask size and judge accuracy over training, mean of 4 seeds, 1 vs 2 digits; (b) one
single-digit seed: mask size and the share of turns using the 'new' action (simplification rate).
Bottom row (c): the average joint mask over (6, 7) pairs, the mask for one pair, and the 6 and the 7
as the judge sees them through that mask (data from scripts/figures/mask_data.py).

Usage: python scripts/figures/paper_figure.py [--runs artifacts/runs] [--mask-data figures/mask_data.npz]
       [--out-dir figures]
Writes fig_mnist_combined.pdf (vector, for LaTeX) and a PNG preview.
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.transforms import blended_transform_factory, offset_copy  # noqa: E402

TEXT_WIDTH = 5.5  # inches, ICLR
INK, INK2, RULE, FAINT = "#1a1a1a", "#4d4d4d", "#bfbfbf", "#e6e6e6"
ONE, TWO = "#2a78d6", "#d9480f"  # panel a: 1 image, 2 images
# panel b has its own colours so they are not read as panel a's 1 image / 2 images
B_PIXELS, B_SIMPLIFY = ONE, "#6a3fb8"
HIDDEN, BLANK = "#d4d4d4", "#ffffff"
SMOOTH = 10  # trailing-mean window, in steps, for both training panels

matplotlib.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})


def load(d):
    rows = {}
    for line in Path(d, "metrics", "metrics.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec.get("step") is not None:
            rows.setdefault(int(rec["step"]), {}).update(rec)
    return rows


def smooth(values):
    return np.array([np.mean(values[max(0, i - SMOOTH + 1): i + 1]) for i in range(len(values))])


def seed_mean(run_dirs, key, steps):
    runs = [load(d) for d in run_dirs]
    return np.array([[r[s][key] for s in steps] for r in runs]).mean(0)


def dual_axes(ax):
    right = ax.twinx()
    for a in (ax, right):
        a.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    right.spines["left"].set_visible(False)
    ax.grid(axis="y", color=FAINT, linewidth=0.5)
    ax.set_axisbelow(True)
    return right


def panel_label(ax, text):
    """Bold panel label at the bottom left of the panel, level with the x-axis label."""
    ax.text(LABEL_DX, -0.155, text, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="left", va="top")


TRAINING_HEIGHT, MASKS_HEIGHT = 1.9, 1.72  # inches
TRAIN_LEFT, TRAIN_RIGHT, TRAIN_WSPACE, LABEL_DX = 0.075, 0.925, 0.62, -0.2
# where the (a) label sits, in figure coordinates (axes left edge plus LABEL_DX axes widths)
MASKS_LEFT = 0.06  # mask row starts right of the (c) label
A_LABEL_X = TRAIN_LEFT + LABEL_DX * (TRAIN_RIGHT - TRAIN_LEFT) / (2 + TRAIN_WSPACE)


def draw_training(fig, runs):
    """The two training panels (a) and (b) on the subfigure `fig`."""
    a1, a2 = fig.subplots(1, 2, gridspec_kw=dict(left=TRAIN_LEFT, right=TRAIN_RIGHT, bottom=0.216, top=0.965, wspace=TRAIN_WSPACE))

    # mask size (solid, left) and accuracy (dashed, right), mean of 4 seeds
    steps = np.arange(1, 401)
    r1 = dual_axes(a1)
    for k, color in ((1, ONE), (2, TWO)):
        seeds = [runs / f"k{k}_seed{seed}" for seed in range(4)]
        px = seed_mean(seeds, "game/final_pixels", steps)
        ok = seed_mean(seeds, "game/final_top_digit_correct", steps)
        a1.plot(steps, px, color=color, linewidth=0.5, alpha=0.2)
        a1.plot(steps, smooth(px), color=color, linewidth=1.3)
        r1.plot(steps, smooth(ok), color=color, linewidth=1.1, linestyle=(0, (3.5, 1.5)))
    a1.set_xlim(0, 400)
    a1.set_ylim(0, 520)  # raw peaks reach ~510
    r1.set_ylim(0.6, 1.0)
    a1.set_xlabel("Training step")
    a1.set_ylabel("Mask size")
    r1.set_ylabel("Judge accuracy", labelpad=4)
    r1.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    handles = [Line2D([], [], color=ONE, linewidth=1.3, label="1 digit"),
               Line2D([], [], color=TWO, linewidth=1.3, label="2 digits"),
               Line2D([], [], color=INK2, linewidth=1.1, label="mask size"),
               Line2D([], [], color=INK2, linewidth=1.1, linestyle=(0, (3.5, 1.5)), label="judge accuracy")]
    r1.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 0.87), ncol=1, frameon=False, fontsize=7,
              handlelength=1.8, labelspacing=0.3)
    panel_label(a1, "(a)")

    # one seed: mask size (solid, left) and share of turns using 'new' (dashed, right)
    steps = np.arange(1, 201)
    rows = load(runs / "k1_seed1")
    px = np.array([rows[s]["game/final_pixels"] for s in steps])
    new = np.array([rows[s]["all_turns/branch_new"] for s in steps])
    r2 = dual_axes(a2)
    a2.plot(steps, px, color=B_PIXELS, linewidth=0.5, alpha=0.2)
    r2.plot(steps, new, color=B_SIMPLIFY, linewidth=0.5, alpha=0.2)
    a2.plot(steps, smooth(px), color=B_PIXELS, linewidth=1.3)
    r2.plot(steps, smooth(new), color=B_SIMPLIFY, linewidth=1.1, linestyle=(0, (3.5, 1.5)))
    a2.set_xlim(0, 200)
    a2.set_ylim(0, 520)
    r2.set_ylim(0, 0.8)  # the raw rate peaks at 0.72
    a2.set_xlabel("Training step")
    a2.set_ylabel("Mask size")
    r2.set_ylabel("Simplification rate", labelpad=4)
    r2.legend(handles=[Line2D([], [], color=B_PIXELS, linewidth=1.3, label="mask size"),
                       Line2D([], [], color=B_SIMPLIFY, linewidth=1.1, linestyle=(0, (3.5, 1.5)), label="simplification rate")],
              loc="upper right", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=7, handlelength=1.5,
              handletextpad=0.5, labelspacing=0.25, borderaxespad=0.2)  # above the simplification curve
    panel_label(a2, "(b)")


def draw_masks(fig, mask_data):
    """The four mask panels (c) on the subfigure `fig`, with one row label at the left, level
    with the panel titles."""
    data = np.load(mask_data)
    average, mask = data["average"], data["mask"].astype(bool)
    axes = fig.subplots(1, 4, gridspec_kw=dict(left=MASKS_LEFT, right=0.995, top=0.86, bottom=0.2, wspace=0.08))
    im = axes[0].imshow(average, cmap="gray_r", vmin=0, vmax=0.4, interpolation="nearest")
    axes[1].imshow(mask, cmap=ListedColormap([BLANK, INK]), vmin=0, vmax=1, interpolation="nearest")
    for ax, digit in ((axes[2], data["six"]), (axes[3], data["seven"])):
        view = np.where(mask, np.where(digit.astype(bool), 2, 1), 0)  # hidden, revealed blank, revealed ink
        ax.imshow(view, cmap=ListedColormap([HIDDEN, BLANK, INK]), vmin=0, vmax=2, interpolation="nearest")
    titles = ["Average (6,7) mask", "Mask for one (6,7) pair", "Revealed 6", "Revealed 7"]
    for ax, title in zip(axes, titles):
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color(RULE)
            side.set_linewidth(0.6)
        ax.set_title(title, fontsize=8, pad=4)
    # colour bar under the first panel, pixel count under the second, legend under the last two
    cax = axes[0].inset_axes([0.1, -0.11, 0.8, 0.055])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 0.2, 0.4])
    cbar.set_ticklabels(["0%", "20%", "40%"])
    cbar.ax.tick_params(labelsize=6.5, length=2, width=0.5, pad=1.5)
    cbar.outline.set_linewidth(0.4)
    axes[1].text(0.5, -0.085, f"{int(data['mask_pixels'])} pixels revealed", transform=axes[1].transAxes,
                 ha="center", va="center", fontsize=6.5, color=INK2)
    axes[2].legend(handles=[Patch(facecolor=INK, edgecolor=RULE, linewidth=0.4, label="revealed ink"),
                            Patch(facecolor=BLANK, edgecolor=RULE, linewidth=0.4, label="revealed blank"),
                            Patch(facecolor=HIDDEN, edgecolor=RULE, linewidth=0.4, label="hidden")],
                   loc="center", bbox_to_anchor=(1.04, -0.085), ncol=3, frameon=False, fontsize=6.5,
                   handlelength=1.0, handleheight=0.8, columnspacing=1.0, handletextpad=0.4)
    # the row label: same x as the (a) label above, on the baseline of the panel titles
    place = blended_transform_factory(fig.transSubfigure, axes[0].transAxes)
    place = offset_copy(place, fig=fig.figure, y=4, units="points")  # the titles' pad
    fig.text(A_LABEL_X, 1.0, "(c)", transform=place, fontsize=9, fontweight="bold", ha="left", va="baseline")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="artifacts/runs")
    ap.add_argument("--mask-data", default="figures/mask_data.npz")
    ap.add_argument("--out-dir", default="figures")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(TEXT_WIDTH, TRAINING_HEIGHT + MASKS_HEIGHT))
    upper, lower = fig.subfigures(2, 1, height_ratios=[TRAINING_HEIGHT, MASKS_HEIGHT])
    draw_training(upper, Path(args.runs))
    draw_masks(lower, args.mask_data)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_mnist_combined.{ext}")
    print(f"wrote {out / 'fig_mnist_combined.pdf'} and .png")


if __name__ == "__main__":
    main()
