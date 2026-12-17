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
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
DOCS = HERE.parents[1] / "docs"

INK, MUTED = "#1a1a1a", "#8a8a8a"
QUALITY, REDUNDANCY, COMPACT, START = "#0072B2", "#D55E00", "#009E73", "#4a4a4a"

# verdict in the manifest -> (short name, the gate, which question it asks)
STEPS = [
    ("unreliable (split-half)",       "split-half by movie",   "ρ ≥ 0.5",    QUALITY),
    ("unreliable (movie resampling)", "movie resampling",      "≥ 0.5",      QUALITY),
    ("weighting-sensitive",           "weighting consistency", "ρ ≥ 0.8",    QUALITY),
    ("instrument-driven",             "frame-interval trend",  "|ρ| ≤ 0.6",  QUALITY),
    ("sparse (missing wells)",        "support",               "every well", QUALITY),
    ("redundant",                     "redundancy",            "|ρ| ≤ 0.90", REDUNDANCY),
]

DX = 1.35         # x between node columns
NW = 0.13         # width of a node bar
GAP = 3.0         # feature-units between the stream and a reject stub
GAP2 = 7.5        # feature-units between the nodes of the last column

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
    main = set(m.loc[m.verdict == "KEEP", "feature"])
    comp = set(m.loc[m.compact, "feature"])
    return rows, len(m), kept, len(comp), len(comp & main), skipped


def node(ax, x, y, h, colour, z=5):
    ax.add_patch(Rectangle((x, y), NW, h, facecolor=colour, edgecolor="none",
                           zorder=z))


def draw(ax, window: str):
    rows, n0, kept, n_compact, both, skipped = funnel(window)
    *quality, red = rows                      # the last split is redundancy
    X = [i * DX for i in range(len(quality) + 2)]
    x_out = X[-1]

    # Everything lands in one right-hand column, stacked in the order the
    # flows already have inside the stream, so no ribbon crosses another and
    # every label sits clear of the diagram.
    slot, order = {}, [("kept", kept), ("compact", n_compact)]
    order += [(r[0], r[2]) for r in [red] + quality[::-1]]
    y = 0.0
    for name, h in order:
        slot[name] = y
        y += h + GAP2
    depth = y

    # ---- the surviving stream: node bar per column, ribbon between ----
    value = [float(n0)] + [float(r[4]) for r in quality]
    for i, (name, gate, drop, v_in, v_out, colour) in enumerate(quality):
        xa, xb = X[i] + NW, X[i + 1]
        ribbon(ax, xa, xb, [(xa, 0.0), (xb, 0.0)],
               [(xa, float(v_out)), (xb, float(v_out))], tint(QUALITY, 0.45))
        # what this gate rejects, running on to its own node at the right
        ribbon(ax, xa, x_out, [(xa, float(v_out)), (x_out, slot[name])],
               [(xa, float(v_in)), (x_out, slot[name] + drop)],
               tint(colour, 0.62), z=2)
    for i, v in enumerate(value):
        node(ax, X[i], 0.0, v, QUALITY if i else START)
        ax.annotate(f"{int(v)}", (X[i] + NW / 2, -8.5), ha="center", va="bottom",
                    fontsize=12 if i else 15.5, color=INK, fontweight="bold",
                    zorder=6)
    for x, text in ((X[0], "candidates"), (X[-2], "measurable")):
        ax.annotate(text, (x + NW / 2, -1.5), ha="center", va="bottom",
                    fontsize=9.5, color=MUTED, zorder=6)

    # ---- the last split: one surviving set per redundancy threshold ----
    _, gate_red, drop_red, v_in, _, _ = red
    xa = X[-2] + NW
    ribbon(ax, xa, x_out, [(xa, 0.0), (x_out, slot["kept"])],
           [(xa, float(kept)), (x_out, slot["kept"] + kept)], tint(QUALITY, 0.45))
    ribbon(ax, xa, x_out, [(xa, float(kept)), (x_out, slot[red[0]])],
           [(xa, float(v_in)), (x_out, slot[red[0]] + drop_red)],
           tint(REDUNDANCY, 0.55), z=2)
    # the compact set is an ALTERNATIVE pruning of the same survivors, not a
    # further step: the same 59 read at a tighter threshold, so it is drawn
    # faintly and labelled as an alternative rather than as a share
    ribbon(ax, xa, x_out, [(xa, 0.0), (x_out, slot["compact"])],
           [(xa, float(n_compact)), (x_out, slot["compact"] + n_compact)],
           tint(COMPACT, 0.62), z=1)

    # ---- the outcome and reject nodes, and their labels ----
    lab = x_out + NW + 0.08
    blocks = [("kept", kept, QUALITY, f"{kept}  features", "main set,  |ρ| ≤ 0.90"),
              ("compact", n_compact, COMPACT, f"{n_compact}  compact",
               f"|ρ| ≤ 0.75 instead — {both} of the {n_compact} are among the {kept}"),
              (red[0], drop_red, tint(REDUNDANCY, 0.3),
               f"−{drop_red}  {red[0]}  ({red[1]})", "")]
    # a rejected flow gets ONE line -- a 2-feature node is thinner than a
    # two-line label, and the threshold fits in a parenthesis
    blocks += [(r[0], r[2], tint(r[5], 0.42), f"−{r[2]}  {r[0]}  ({r[1]})", "")
               for r in quality[::-1]]
    for name, h, colour, title, sub in blocks:
        y0 = slot[name]
        node(ax, x_out, y0, float(h), colour)
        big = name in ("kept", "compact")
        ax.annotate(title, (lab, y0 + h / 2), va="center",
                    fontsize=12.5 if name == "kept" else (11 if big else 9.8),
                    color=colour if big else INK,
                    fontweight="bold" if big else "normal", zorder=6)
        if sub:
            ax.annotate(sub, (lab, y0 + h / 2), xytext=(0, -13),
                        textcoords="offset points", va="center", fontsize=8.3,
                        color=MUTED, zorder=6)

    ax.set_xlim(-0.12, x_out + 3.4)
    ax.set_ylim(-20, depth)
    ax.invert_yaxis()
    ax.axis("off")
    return skipped, n0, kept, n_compact


def main() -> None:
    window = next((a.split("=", 1)[1] for a in sys.argv[1:]
                   if a.startswith("--window=")), "t0")
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    skipped, n0, kept, n_compact = draw(ax, window)

    wells = {"t0": "23 wells, 223 movies", "30min": "12 wells, 48 movies"}
    fig.suptitle(f"Feature selection, {window}: {n0} candidates → {kept} features",
                 x=0.02, y=0.995, ha="left", fontsize=13.5, color=INK)
    ax.set_title(f"{wells.get(window, '')} · the virus labels are never read — "
                 f"every test asks whether a number is a measurement",
                 loc="left", fontsize=9.5, color=MUTED, pad=4)

    if skipped:
        fig.text(0.02, 0.01, "rejected nothing here, so not drawn: "
                 + ", ".join(skipped), fontsize=8.5, color=MUTED)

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
