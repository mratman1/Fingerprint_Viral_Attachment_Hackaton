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

Two hues, asking two different questions.  BLUE: is this a MEASUREMENT at all
-- does it reproduce across split halves of a well's movies, does it survive
movie-resampling and a change of weighting.  ORANGE: does this measurement
DUPLICATE one already kept?  Nothing is judged unreliable there; the
information survives in the partner that absorbed it.

A gate that rejects nothing is not drawn -- at t0 that is the frame-interval
check and the support floor.  They are named under the figure, because a gate
rejecting nothing is a result, not an omission.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
DOCS = HERE.parents[1] / "docs"

INK, MUTED = "#1a1a1a", "#8a8a8a"
QUALITY, REDUNDANCY = "#0072B2", "#D55E00"

# verdict in the manifest -> (short name, the gate, which question it asks)
STEPS = [
    ("unreliable (split-half)",       "split-half by movie",   "ρ ≥ 0.5",    QUALITY),
    ("unreliable (movie resampling)", "movie resampling",      "≥ 0.5",      QUALITY),
    ("weighting-sensitive",           "weighting consistency", "ρ ≥ 0.8",    QUALITY),
    ("instrument-driven",             "frame-interval trend",  "|ρ| ≤ 0.6",  QUALITY),
    ("sparse (missing wells)",        "support",               "every well", QUALITY),
    ("redundant",                     "redundancy",            "|ρ| ≤ 0.90", REDUNDANCY),
]

RUN = 1.00        # x spent on one step
NARROW = 0.42     # x over which the stream thins at a split
PEEL = 0.95       # x at which a peeled branch has settled into its stub
GAP = 1.2         # feature-units of offset between neighbouring bands

plt.rcParams.update({"font.size": 10, "text.color": INK})


def tint(colour, f: float):
    """Mix a colour with white: f = 0 keeps it, f = 1 is white."""
    if isinstance(colour, str):
        colour = tuple(int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return tuple(c + (1 - c) * f for c in colour)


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
    xs = np.linspace(x0, x1, 400)
    ax.fill_between(xs, smooth(xs, bottom), smooth(xs, top), color=colour,
                    edgecolor="white" if edge else "none",
                    lw=1.2 if edge else 0, zorder=z)


def funnel(window: str):
    """(steps that rejected something, n_candidates, n_kept, n_compact, skipped)."""
    man = RESULTS / window / f"feature_manifest_{window}.csv"
    if not man.exists():
        sys.exit(f"missing {man} -- run select_features.py first")
    m = pd.read_csv(man)
    counts = m.verdict.value_counts()
    rows, skipped, left = [], [], len(m)
    for verdict, name, gate, colour in STEPS:
        d = int(counts.get(verdict, 0))
        if d == 0:                       # rejected nothing, so it draws nothing
            skipped.append(name)
            continue
        rows.append((name, gate, d, left, left - d, colour))
        left -= d
    kept = int(counts.get("KEEP", 0))
    if left != kept:                     # the verdicts must partition the candidates
        sys.exit(f"{window}: funnel ends at {left} but {kept} are marked KEEP")
    return rows, len(m), kept, int(m.compact.sum()), skipped


def draw(ax, window: str):
    rows, n0, kept, n_compact, skipped = funnel(window)
    x_end = (len(rows) + 1) * RUN

    # the stream: top edge flat, bottom edge rising at each split
    bottom = [(0.0, -float(n0))]
    for i, (_, _, _, v_in, v_out, _) in enumerate(rows):
        x = (i + 1) * RUN
        bottom += [(x, -float(v_in)), (x + NARROW, -float(v_out))]
    ribbon(ax, 0, x_end, [(0.0, 0.0)], bottom, QUALITY, z=4)

    # Each rejected flow keeps the depth it already had inside the stream and
    # runs on as its own band: width is conserved, nothing crosses anything,
    # and the figure is exactly as tall as the 87 it started with.  A small
    # cumulative offset opens a white line between neighbours.
    labels = []
    shades = {}
    for i, (name, gate, drop, v_in, v_out, colour) in enumerate(rows):
        x = (i + 1) * RUN
        off = i * GAP
        k = shades[colour] = shades.get(colour, -1) + 1   # own ramp per family
        ribbon(ax, x, x_end,
               [(x, -float(v_in)), (x + NARROW, -float(v_out) - off)],
               [(x, -float(v_in)), (x + NARROW, -float(v_in) - off)],
               tint(colour, 0.34 + 0.14 * k), z=3, edge=True)
        labels.append((-(v_in + v_out) / 2 - off, f"−{drop}   {name}", gate, colour))

    # de-clutter: a 2-feature band is thinner than its own label, so push
    # overlapping labels apart and run a leader line back to the band
    labels.sort(reverse=True)
    MIN_SEP = n0 * 0.145
    placed = []
    for y, text, gate, colour in labels:
        y_lab = y if not placed else min(y, placed[-1][0] - MIN_SEP)
        placed.append((y_lab, y, text, gate, colour))
    for y_lab, y, text, gate, colour in placed:
        if abs(y_lab - y) > 0.4:
            ax.plot([x_end + 0.02, x_end + 0.13], [y, y_lab], lw=0.7,
                    color=MUTED, zorder=5, solid_capstyle="round")
        ax.annotate(text, (x_end + 0.17, y_lab), va="center",
                    fontsize=10.5, color=INK, zorder=6)
        ax.annotate(gate, (x_end + 0.17, y_lab), xytext=(0, -12),
                    textcoords="offset points", va="center", fontsize=8.5,
                    color=MUTED, zorder=6)

    # counts, written in the stream itself
    ax.annotate(str(n0), (0.12, -n0 / 2), va="center", fontsize=16,
                color="white", fontweight="bold", zorder=7)
    ax.annotate("candidates", (0.12, -n0 / 2), xytext=(0, -18),
                textcoords="offset points", va="center", fontsize=10,
                color="white", zorder=7)
    for i, (_, _, _, _, v_out, _) in enumerate(rows[:-1]):
        ax.annotate(str(v_out), ((i + 1) * RUN + NARROW + 0.07, -v_out / 2),
                    va="center", fontsize=12, color="white",
                    fontweight="bold", zorder=7)

    # the mouth of the funnel
    ax.annotate(str(kept), (x_end + 0.17, -kept / 2), va="center", fontsize=18,
                color=QUALITY, fontweight="bold", zorder=7)
    ax.annotate("features", (x_end + 0.17, -kept / 2), xytext=(0, -18),
                textcoords="offset points", va="center", fontsize=10.5,
                color=INK, zorder=7)

    ax.set_xlim(-0.05, x_end + 2.9)
    ax.set_ylim(-n0 - GAP * len(rows) - 6, 9)
    ax.axis("off")
    return skipped, n0, kept, n_compact


def main() -> None:
    window = next((a.split("=", 1)[1] for a in sys.argv[1:]
                   if a.startswith("--window=")), "t0")
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    skipped, n0, kept, n_compact = draw(ax, window)

    wells = {"t0": "23 wells, 223 movies", "30min": "12 wells, 48 movies"}
    fig.suptitle(f"Feature selection, {window}: {n0} candidates → {kept} features",
                 x=0.02, y=0.995, ha="left", fontsize=13.5, color=INK)
    ax.set_title(f"{wells.get(window, '')} · the virus labels are never read — "
                 f"every test asks whether a number is a measurement",
                 loc="left", fontsize=9.5, color=MUTED, pad=4)

    foot = (f"pruned harder (|ρ| ≤ 0.75), the same survivors give {n_compact} "
            f"features — the set used for anything fitted")
    if skipped:
        foot += ".   Rejected nothing here, so not drawn: " + ", ".join(skipped)
    fig.text(0.02, 0.01, foot, fontsize=8.5, color=MUTED)

    fig.tight_layout(rect=(0, 0.04, 1, 0.965))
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
