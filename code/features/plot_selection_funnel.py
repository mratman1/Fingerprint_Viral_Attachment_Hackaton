"""
The selection funnel as a flow: 87 candidate descriptors enter, 21 come out.

    python3 -I plot_selection_funnel.py                 # t0, PDF
    python3 -I plot_selection_funnel.py --svg           # also the SVG docs/ embeds
    python3 -I plot_selection_funnel.py --window=30min  # the other window

Reads the manifests written by select_features.py -- nothing else, no dataset --
and counts the verdicts.  Each candidate carries the FIRST verdict it fails, so
the counts are a true funnel: they sum to the number of candidates, no feature
is counted twice, and the width of the stream is conserved at every split.
The script asserts that rather than trusting it.

Drawn as a flow, not as bars, because that is what the numbers are: one stream,
thinning.  Bars of the same counts invite reading them as independent
quantities, when each is only what is left of the one before.

Colours are the slide deck's: CORAL asks is this a MEASUREMENT at all -- does
it reproduce across split halves of a well's movies, does it survive
movie-resampling and a change of weighting.  PURPLE asks does this measurement
DUPLICATE one already kept?  Nothing is judged unreliable there; the
information survives in the partner that absorbed it.  MAGENTA is what is
still in the running.

A rejected flow stops one column right of the gate that rejected it, so how
far right a node sits is how late it was decided, and only the survivors cross
the full width.  A gate that rejects nothing is not drawn at all -- at t0 the
frame-interval check and the support floor; the step table in docs/features.md
keeps them, because a gate rejecting nothing is a result, not an omission.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
DOCS = HERE.parents[1] / "docs"

# The deck's palette: black ground, white type, and the three accent hues of
# the three boxes -- magenta "select", coral "split", purple "collapse".
BG, INK, MUTED = "#000000", "#ffffff", "#9a9a9a"
MAGENTA, CORAL, PURPLE, LAVENDER = "#C45FB5", "#E2705A", "#9B55C4", "#D3A4E8"
QUALITY, REDUNDANCY, COMPACT, START = MAGENTA, PURPLE, LAVENDER, "#6f6f6f"

# verdict in the manifest -> (short name, the gate, which question it asks)
STEPS = [
    ("unreliable (split-half)",       "split-half by movie",   "ρ ≥ 0.5",    CORAL),
    ("unreliable (movie resampling)", "movie resampling",      "≥ 0.5",      CORAL),
    ("weighting-sensitive",           "weighting consistency", "ρ ≥ 0.8",    CORAL),
    ("instrument-driven",             "frame-interval trend",  "|ρ| ≤ 0.6",  CORAL),
    ("sparse (missing wells)",        "support",               "every well", CORAL),
    ("redundant",                     "redundancy",            "|ρ| ≤ 0.90", REDUNDANCY),
]

DX = 1.95         # x between node columns
OUT = 1.5         # extra x the survivors run past the last reject
NW = 0.13         # width of a node bar
GAP2 = 6.5        # drawn units between the nodes of the last column
S = 0.62          # drawn units per feature: a leaner stream, more air

# svg.hashsalt fixes matplotlib's clip-path ids, so re-rendering the committed
# SVG gives the same bytes and a no-op shows up as a no-op in git
plt.rcParams.update({"font.size": 10, "text.color": INK, "svg.hashsalt": "funnel",
                     "figure.facecolor": BG, "savefig.facecolor": BG,
                     "axes.facecolor": BG})


def tint(colour, f: float):
    """Mix a colour toward the background: f = 0 keeps it, f = 1 vanishes."""
    def rgb(c):
        return tuple(int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))
    colour = rgb(colour) if isinstance(colour, str) else colour
    back = rgb(BG)
    return tuple(c + (b - c) * f for c, b in zip(colour, back))


def smooth(xs, knots):
    """y over xs: flat outside the knots, smoothstep between them."""
    xs = np.asarray(xs, float)
    ys = np.full_like(xs, knots[0][1])
    ys[xs >= knots[-1][0]] = knots[-1][1]
    for (x0, y0), (x1, y1) in zip(knots, knots[1:]):
        m = (xs >= x0) & (xs < x1)
        if not m.any() or x1 <= x0:
            continue
        t = (xs[m] - x0) / (x1 - x0)
        ys[m] = y0 + (y1 - y0) * (3 * t ** 2 - 2 * t ** 3)      # smoothstep
    return ys


def ribbon(ax, x0, x1, top, bottom, colour, z=3, edge=False):
    xs = np.linspace(x0, x1, 180)
    ax.fill_between(xs, smooth(xs, bottom), smooth(xs, top), color=colour,
                    edgecolor=BG if edge else "none",
                    lw=1.2 if edge else 0, zorder=z)


def funnel(window: str):
    """(steps that rejected something, n_candidates, n_kept, n_compact)."""
    man = RESULTS / window / f"feature_manifest_{window}.csv"
    if not man.exists():
        sys.exit(f"missing {man} -- run select_features.py first")
    m = pd.read_csv(man)
    counts = m.verdict.value_counts()
    rows, left = [], len(m)
    for verdict, name, gate, colour in STEPS:
        d = int(counts.get(verdict, 0))
        if d == 0:                       # rejected nothing, so it draws nothing
            continue
        rows.append((name, gate, d, left, left - d, colour))
        left -= d
    kept = int(counts.get("KEEP", 0))
    if left != kept:                     # the verdicts must partition the candidates
        sys.exit(f"{window}: funnel ends at {left} but {kept} are marked KEEP")
    return rows, len(m), kept, int(m.compact.sum())


def node(ax, x, y, h, colour, z=5):
    ax.add_patch(Rectangle((x, y), NW, h, facecolor=colour, edgecolor="none",
                           zorder=z))


def draw(ax, window: str):
    rows, n0, kept, n_compact = funnel(window)
    *quality, red = rows                      # the last split is redundancy
    X = [i * DX for i in range(len(quality) + 2)]
    x_out = X[-1]
    t = lambda v: float(v) * S                # feature count -> drawn thickness

    # A rejected flow stops where it was rejected, one column to the right of
    # its gate, and only the survivors run the full width: the further right a
    # node sits, the later it is in the selection, so the hierarchy reads
    # left-to-right as well as top-to-bottom.  Depth order is the order the
    # flows already have inside the stream, so no ribbon crosses another.
    stop = {r[0]: X[i + 1] for i, r in enumerate(quality)}
    stop[red[0]] = x_out
    x_keep = x_out + OUT                 # the survivors, furthest right
    slot, order = {}, [("kept", kept), ("compact", n_compact)]
    order += [(r[0], r[2]) for r in [red] + quality[::-1]]
    y = 0.0
    for name, h in order:
        slot[name] = y
        y += t(h) + GAP2
    depth = y

    # ---- the surviving stream: node bar per column, ribbon between ----
    value = [float(n0)] + [float(r[4]) for r in quality]
    for i, (name, gate, drop, v_in, v_out, colour) in enumerate(quality):
        xa, xb = X[i] + NW, X[i + 1]
        ribbon(ax, xa, xb, [(xa, 0.0), (xb, 0.0)],
               [(xa, t(v_out)), (xb, t(v_out))], tint(QUALITY, 0.45))
        # what this gate rejects, running on to its own node and stopping
        ribbon(ax, xa, stop[name], [(xa, t(v_out)), (stop[name], slot[name])],
               [(xa, t(v_in)), (stop[name], slot[name] + t(drop))],
               tint(colour, 0.32), z=2)
    for i, v in enumerate(value):
        node(ax, X[i], 0.0, t(v), QUALITY if i else START)
        ax.annotate(f"{int(v)}", (X[i] + NW / 2, -8.5), ha="center", va="bottom",
                    fontsize=12 if i else 15.5, color=INK, fontweight="bold",
                    zorder=6)
    for x, text in ((X[0], "candidates"), (X[-2], "measurable")):
        ax.annotate(text, (x + NW / 2, -1.5), ha="center", va="bottom",
                    fontsize=9.5, color=MUTED, zorder=6)

    # ---- the last split: one surviving set per redundancy threshold ----
    drop_red, v_in = red[2], red[3]
    xa = X[-2] + NW
    ribbon(ax, xa, x_keep, [(xa, 0.0), (x_keep, slot["kept"])],
           [(xa, t(kept)), (x_keep, slot["kept"] + t(kept))], tint(QUALITY, 0.45))
    ribbon(ax, xa, x_out, [(xa, t(kept)), (x_out, slot[red[0]])],
           [(xa, t(v_in)), (x_out, slot[red[0]] + t(drop_red))],
           tint(REDUNDANCY, 0.35), z=2)
    # the compact set is an ALTERNATIVE pruning of the same survivors, not a
    # further step: the same 59 read at a tighter threshold, so it is drawn
    # faintly and labelled as an alternative rather than as a share
    ribbon(ax, xa, x_keep, [(xa, 0.0), (x_keep, slot["compact"])],
           [(xa, t(n_compact)), (x_keep, slot["compact"] + t(n_compact))],
           tint(COMPACT, 0.35), z=1)

    # ---- the outcome and reject nodes, and their labels ----
    # The correlation threshold is the one number the figure keeps, because it
    # is what separates the two survivor sets: the 21 and the 8 are the same
    # 59 features pruned at |ρ| ≤ 0.90 and at |ρ| ≤ 0.75.
    blocks = [("kept", kept, x_keep, QUALITY, f"{kept}  features", "|ρ| ≤ 0.90"),
              ("compact", n_compact, x_keep, COMPACT, f"{n_compact}  compact",
               "|ρ| ≤ 0.75"),
              (red[0], drop_red, x_out, REDUNDANCY,
               f"−{drop_red}  {red[0]}", "|ρ| ≤ 0.90")]
    # a rejected quality flow gets ONE short line: a 2-feature node is thinner
    # than a two-line label, and those gates' thresholds are in docs/features.md
    blocks += [(r[0], r[2], stop[r[0]], r[5], f"−{r[2]}  {r[0]}", "")
               for r in quality[::-1]]
    for name, h, x, colour, title, sub in blocks:
        y0, h = slot[name], t(h)
        node(ax, x, y0, h, colour)
        big = name in ("kept", "compact")
        lab = x + NW + 0.10
        ax.annotate(title, (lab, y0 + h / 2), va="center",
                    fontsize=12.5 if name == "kept" else (11 if big else 9.8),
                    color=colour if big else INK,
                    fontweight="bold" if big else "normal", zorder=6)
        if sub:
            ax.annotate(sub, (lab, y0 + h / 2), xytext=(0, -13),
                        textcoords="offset points", va="center", fontsize=8.5,
                        color=MUTED, zorder=6)

    ax.set_xlim(-0.12, x_keep + 2.6)
    ax.set_ylim(-20, depth)
    ax.invert_yaxis()
    ax.axis("off")
    return n0, kept


def main() -> None:
    window = next((a.split("=", 1)[1] for a in sys.argv[1:]
                   if a.startswith("--window=")), "t0")
    fig, ax = plt.subplots(figsize=(10.4, 5.2))
    n0, kept = draw(ax, window)

    # one line of text above the diagram, nothing below it: the wells, the
    # gates that rejected nothing and the thresholds are all in docs/features.md
    fig.suptitle(f"Feature selection, {window}: {n0} candidates → {kept} features",
                 x=0.015, y=0.99, ha="left", fontsize=14.5, color=INK)

    fig.tight_layout(rect=(0, 0.0, 1, 0.95))
    DOCS.mkdir(exist_ok=True)
    dest = DOCS / "selection_funnel.pdf"
    fig.savefig(dest, bbox_inches="tight")
    print(f"wrote {dest}")
    if "--svg" in sys.argv[1:]:
        fig.savefig(dest.with_suffix(".svg"), bbox_inches="tight")
        print(f"wrote {dest.with_suffix('.svg')}")
    plt.close(fig)


if __name__ == "__main__":
    main()
