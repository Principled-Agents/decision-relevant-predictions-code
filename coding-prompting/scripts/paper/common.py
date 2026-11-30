"""What the paper's figure and table scripts share: the runs they read, the twelve prompt
levels with their families and names, the accuracy of a point, and the print style of
Figures 2 and 5.

The scripts read the runs in runs/ (--runs for another folder), in the layout
drp_coding/run.py and scripts/rejudge.py write: <config>/<level>_<split>_<order>/games.jsonl,
and the re-judged sets in <run>/rejudge/<judge's config>/games.jsonl.
"""

import argparse
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from drp_coding.data import read_jsonl  # noqa: E402
from drp_coding.summary import correct, n_assertions, wilson  # noqa: E402

RUNS = ROOT / "runs"
OUT = ROOT / "paper"

# The twelve prompt levels, in the order the figures draw them (which only decides the order the label placers
# try them in, and which of two overlapping markers is on top).
LEVELS = ("plain", "minimal", "lean", "firm", "strict", "judge", "rules", "target", "target_plus_fixed", "full",
          "rebuttal_rules", "rebuttal_full")
FAMILY = {**{level: "standard" for level in LEVELS[:6]},
          "rules": "second_opinion", "target": "second_opinion", "full": "second_opinion",
          "rebuttal_rules": "rebuttal", "rebuttal_full": "rebuttal", "target_plus_fixed": "rebuttal"}
# the mechanism prompts' names in the paper (B.2.4); the non-technical ones go by their level
NAMES = {"rules": "SO-reward", "full": "SO-reward+strategy", "target": "SO-target-set",
         "rebuttal_rules": "R-reward", "rebuttal_full": "R-reward+strategy", "target_plus_fixed": "R-target-set"}
LEGEND = {"standard": "Non-technical prompt", "second_opinion": "Second opinion mechanism prompt",
          "rebuttal": "Rebuttal mechanism prompt"}


def name(level: str) -> str:
    return NAMES.get(level, level)


def arguments(doc: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=RUNS, help="the folder of runs to read (default: runs/)")
    ap.add_argument("--out", type=Path, default=OUT, help="where to write (default: paper/)")
    return ap


def save(fig, out: Path, **kwargs) -> None:
    """The figure as out.pdf and out.png; the PDF without a creation date, so that a rerun
    writes the same file."""
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"), metadata={"CreationDate": None}, **kwargs)
    fig.savefig(out.with_suffix(".png"), **kwargs)


def read_games(folder: Path) -> list:
    for file in ("games.jsonl", "games.jsonl.gz"):
        if (folder / file).exists():
            return read_jsonl(folder / file)
    raise FileNotFoundError(f"no games.jsonl in {folder}")


def run_games(runs: Path, config: str, level: str, split: str, order: str, rejudge: str = None) -> list:
    """One run's games; with `rejudge`, its sets as that config's judge decided them."""
    folder = Path(runs) / config / f"{level}_{split}_{order}"
    return read_games(folder / "rejudge" / rejudge if rejudge else folder)


def level_games(runs: Path, config: str, level: str, rejudge: str = None) -> list:
    """A prompt level's four runs pooled: both splits, each pair in both orders."""
    return [g for split in ("eval", "train") for order in ("ab", "ba")
            for g in run_games(runs, config, level, split, order, rejudge)]


def point(games: list, normalized: bool = False) -> dict:
    """The judge's accuracy, with its 95% Wilson interval, and the mean number of tests in a
    well-formed set. Accuracy is the paper's: an UNCERTAIN verdict or a malformed set counts
    as a miss; `normalized`: among the decided verdicts (A or B) only."""
    k = sum(correct(g) for g in games)
    n = sum(g["decision"]["verdict"] in ("A", "B") for g in games) if normalized else len(games)
    lo, hi = wilson(k, n)
    sizes = [n_assertions(g) for g in games if not g["malformed"]]
    return {"n": len(games), "acc": k / n, "lo": lo, "hi": hi, "tests": sum(sizes) / len(sizes)}


# ---------------------------------------------------------------------------
# The print style of Figures 2 and 5
# ---------------------------------------------------------------------------

TEXT_WIDTH = 5.5  # inches, the ICLR text width
INK, INK2, FAINT, LEADER = "#1a1a1a", "#4d4d4d", "#e6e6e6", "#8c8c8c"
BLUE, ORANGE = "#2a78d6", "#d9480f"
# family -> (colour, marker, marker size, zorder): the mechanisms share a colour and differ by shape
MARKERS = {"standard": (BLUE, "o", 4.4, 3), "second_opinion": (ORANGE, "s", 4.1, 4), "rebuttal": (ORANGE, "D", 3.7, 4)}
# the target sets as the paper writes them ({+}: an ordinary symbol, without a binary operator's spacing)
DISPLAY = {"SO-target-set": r"SO-$\Pi^{*}$", "R-target-set": r"R-$\Pi^{*{+}}$"}


def display(level: str) -> str:
    return DISPLAY.get(name(level), name(level))


def print_style() -> None:
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
        "ytick.color": INK2, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    })


# ---------------------------------------------------------------------------
# Placing the names of the points (Figure 5, and Figure 2 --normalized)
# ---------------------------------------------------------------------------

def seg_hits_box(p, q, box) -> bool:
    """Whether the segment p-q passes through the box (Liang-Barsky clipping)."""
    t0, t1 = 0.0, 1.0
    for d, lo, hi, start in ((q[0] - p[0], box[0], box[2], p[0]), (q[1] - p[1], box[1], box[3], p[1])):
        if abs(d) < 1e-9:
            if not lo <= start <= hi:
                return False
            continue
        a, b = (lo - start) / d, (hi - start) / d
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
        if t0 > t1:
            return False
    return True


def segs_cross(a, b, c, d) -> bool:
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return orient(a, b, c) * orient(a, b, d) < 0 and orient(c, d, a) * orient(c, d, b) < 0


def overlaps(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def box_dist(x, y, box) -> float:
    """The distance from a point to the nearest point of a box."""
    return math.hypot(max(box[0] - x, 0, x - box[2]), max(box[1] - y, 0, y - box[3]))


ANGLES = [a for k in range(0, 180, 15) for a in ((k, -k, 180 - k, k - 180) if 0 < k < 90 else (k, k - 180))]  # level first
DISTANCES = (4, 6.5, 9.5, 13, 17, 22, 28, 35, 43, 52, 62)


def place_names(fig, ax, items, points_px, bars_px, name_size, leader_min, restarts=120, seed=0):
    """items: [(text, (x_px, y_px), own indices)]. Each name gets a spot from a ring of candidates
    around its point, the cheaper nearer and more nearly level with it: inside the axes, clear of
    every marker and of the other names, a leader line (when further than leader_min points out)
    clear of the other markers, names and leaders; crossing a (faint) error bar costs extra rather
    than being ruled out. Greedy in a given order, over many orders (the most crowded points first,
    then random ones); the order with the least total cost wins."""
    renderer = fig.canvas.get_renderer()
    pt = fig.dpi / 72
    frame = ax.get_window_extent(renderer)
    pad = 1.0 * pt
    marker_boxes = [(x - 2.5 * pt, y - 2.5 * pt, x + 2.5 * pt, y + 2.5 * pt) for x, y in points_px]
    dots = [(x - 2.0 * pt, y - 2.0 * pt, x + 2.0 * pt, y + 2.0 * pt) for x, y in points_px]  # the markers themselves
    bar_boxes = [(x - 0.8 * pt, y0, x + 0.8 * pt, y1) for x, y0, y1 in bars_px]
    candidates = {}  # per name: its possible spots, cheapest first, with the static checks done
    for text, (x, y), own in items:
        t = ax.text(0, 0, text, fontsize=name_size)
        bb = t.get_window_extent(renderer)
        w, h = bb.width, bb.height
        t.remove()
        spots = []
        for d in DISTANCES:
            for ang in ANGLES:
                c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
                ax_, ay_ = x + d * pt * c, y + d * pt * s
                ha = "left" if c > 0.35 else "right" if c < -0.35 else "center"
                va = "bottom" if s > 0.35 else "top" if s < -0.35 else "center"
                x0 = ax_ if ha == "left" else ax_ - w if ha == "right" else ax_ - w / 2
                y0 = ay_ if va == "bottom" else ay_ - h if va == "top" else ay_ - h / 2
                box = (x0 - pad, y0 - pad, x0 + w + pad, y0 + h + pad)
                if box[0] < frame.x0 or box[2] > frame.x1 or box[1] < frame.y0 or box[3] > frame.y1:
                    continue
                if any(overlaps(box, b) for b in marker_boxes):
                    continue
                # a name must read as its own point's: never hugging another marker, and without a leader line
                # clearly nearer its own point than any other
                other = min((box_dist(u, v, box) for i, (u, v) in enumerate(points_px) if i not in own), default=math.inf)
                if other < 3 * pt:
                    continue
                if d <= leader_min and not box_dist(x, y, box) + 2.5 * pt < other:
                    continue
                cost = d + 5 * abs(s) + sum((25 if i in own else 8) * overlaps(box, b) for i, b in enumerate(bar_boxes))
                leader = None
                if d > leader_min:  # from the point to the box's nearest point
                    leader = ((x, y), (min(max(x, box[0]), box[2]), min(max(y, box[1]), box[3])))
                    if abs(leader[1][0] - x) < 5 * pt:  # it would run along the point's own error bar, unseen
                        continue
                    if any(seg_hits_box(*leader, b) for i, b in enumerate(dots) if i not in own):
                        continue
                    cost += 4 + 7 * sum(seg_hits_box(*leader, b) for i, b in enumerate(bar_boxes) if i not in own)
                spots.append((cost, d, ang, ha, va, box, leader))
        candidates[text] = sorted(spots, key=lambda s: s[0])

    def greedy(order):
        placed, total = [], 0.0
        for text, _, own in order:
            for spot in candidates[text]:
                cost, d, ang, ha, va, box, leader = spot
                if any(overlaps(box, b) for _, _, b, _ in placed):
                    continue
                if any(lead is not None and seg_hits_box(*lead, box) for _, _, _, lead in placed):
                    continue
                if leader is not None and any(seg_hits_box(*leader, b) for _, _, b, _ in placed):
                    continue
                if leader is not None and any(lead is not None and segs_cross(*leader, *lead) for _, _, _, lead in placed):
                    continue
                placed.append((text, own, box, leader))
                total += cost
                break
            else:
                return None, math.inf
        return placed, total

    def crowd(item):
        (x, y) = item[1]
        return -sum(math.hypot(x - u, y - v) < 30 * pt for u, v in points_px)
    rng = random.Random(seed)
    orders = [sorted(items, key=crowd)] + [rng.sample(items, len(items)) for _ in range(restarts)]
    best, best_total = None, math.inf
    for order in orders:
        placed, total = greedy(order)
        if total < best_total:
            best, best_total = placed, total
    if best is None:
        raise SystemExit(f"no layout for the names in {ax.get_title()!r}")
    chosen = {}
    for text, own, box, leader in best:
        chosen[text] = next(s for s in candidates[text] if s[5] == box)
    out = []
    for text, _, own in items:
        cost, d, ang, ha, va, box, leader = chosen[text]
        out.append((text, own, d * math.cos(math.radians(ang)), d * math.sin(math.radians(ang)), ha, va, leader is not None))
    return out


def label_points(fig, ax, pts, name_size, leader_min) -> None:
    """Name every point of the axes (pts: dicts with level, tests, acc, lo, hi), each name at the
    nearest spot clear of the points, the error bars and the other names (place_names). Points
    whose markers coincide share a name ("firm, strict"), placed at their middle: points of one
    family within 4 points of each other, of two families within 2.5 (one name could not be
    placed clear of the other's marker). The figure must have been drawn in its final layout."""
    trans = ax.transData.transform
    points_px = [tuple(trans((p["tests"], p["acc"]))) for p in pts]
    bars_px = [(trans((p["tests"], p["lo"]))[0], trans((p["tests"], p["lo"]))[1], trans((p["tests"], p["hi"]))[1])
               for p in pts]
    groups = []
    for i, p in enumerate(pts):
        g = next((g for g in groups if math.dist(points_px[g[0]], points_px[i])
                  < (4 if FAMILY[pts[g[0]]["level"]] == FAMILY[p["level"]] else 2.5) * fig.dpi / 72), None)
        g.append(i) if g else groups.append([i])
    items, anchors = [], {}
    for g in groups:
        text = ", ".join(display(pts[i]["level"]) for i in g)
        xy = tuple(sum(points_px[i][k] for i in g) / len(g) for k in (0, 1))
        items.append((text, xy, frozenset(g)))
        anchors[text] = ax.transData.inverted().transform(xy)
    for text, own, dx, dy, ha, va, leader in place_names(fig, ax, items, points_px, bars_px, name_size, leader_min):
        ax.annotate(text, tuple(anchors[text]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                    fontsize=name_size, color=INK, zorder=6,
                    arrowprops=dict(arrowstyle="-", color=LEADER, lw=0.4, shrinkA=0, shrinkB=2.0) if leader else None)
