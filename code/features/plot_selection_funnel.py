"""
The selection funnel: how 87 candidate descriptors become 21 (or 8).

    python3 -I plot_selection_funnel.py                    # t0, PDF
    python3 -I plot_selection_funnel.py --svg              # also the SVG docs/ embeds
    python3 -I plot_selection_funnel.py --windows=t0,30min # both panels

Reads the manifests written by select_features.py -- nothing else, no dataset --
and counts the verdicts.  Each candidate carries the FIRST verdict it fails, so
the counts are a true funnel: they sum to the number of candidates, and no
feature is counted twice.  The script asserts that, rather than trusting it.

Two decisions keep the figure readable at a glance:

  TWO HUES, NOT SIX.  Blue = a quality gate, asking whether a number is a
  MEASUREMENT at all; orange = redundancy, asking only whether a measurement
  DUPLICATES one already kept.  Within each family the shade darkens down the
  funnel.  Nothing rests on colour: every row is named, and solid-vs-pale
  carries survives-vs-removed.

  A GATE THAT REJECTS NOTHING IS NOT DRAWN.  At t0 that removes checks 2
  (instrument) and 3 (support), which were full-width bars saying "nothing
  happened here"; they are named in the footnote, because a gate rejecting
  nothing is a result rather than an omission.  A gate that DOES reject is
  always drawn, which is why support survives in the 30min panel -- dropping
  it there would leave the funnel not adding up.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
DOCS = HERE.parents[1] / "docs"

INK, MUTED, GRID = "#1a1a1a", "#8a8a8a", "#d8d8d8"
QUALITY, REDUNDANCY, START = "#0072B2", "#D55E00", "#595959"

# verdict in the manifest -> (row label, shade of its family, family colour).
# The threshold lives in the label, so no text floats between the bars.
STEPS = [
    # verdict in the manifest, row label, shade, family, name for the footnote
    ("unreliable (split-half)",       "split-half by movie    ρ ≥ 0.5",  0.00, QUALITY,
     "split-half"),
    ("unreliable (movie resampling)", "movie resampling         ≥ 0.5",  0.22, QUALITY,
     "movie resampling"),
    ("weighting-sensitive",           "weighting consistency  ρ ≥ 0.8",  0.44, QUALITY,
     "weighting consistency"),
    ("instrument-driven",             "frame interval        |ρ| ≤ 0.6", 0.60, QUALITY,
     "frame-interval trend"),
    ("sparse (missing wells)",        "defined in every well",           0.72, QUALITY,
     "support"),
    ("redundant",                     "redundancy           |ρ| ≤ 0.90", 0.00, REDUNDANCY,
     "redundancy"),
]

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "legend.fontsize": 8,
    "axes.edgecolor": INK, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": INK, "ytick.color": INK,
})


RGB = tuple[float, float, float]


def tint(colour, f: float) -> RGB:
    """Mix a colour with white: f = 0 keeps it, f = 1 is white."""
    if isinstance(colour, str):
        colour = tuple(int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5))
    r, g, b = colour
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


def funnel(window: str):
    """(rows, n_candidates, n_compact, gates that rejected nothing).

    A row is (label, dropped, remaining_after, colour).
    """
    man = RESULTS / window / f"feature_manifest_{window}.csv"
    if not man.exists():
        sys.exit(f"missing {man} -- run select_features.py first")
    m = pd.read_csv(man)
    counts = m.verdict.value_counts()
    rows, skipped, left = [], [], len(m)
    for verdict, label, shade, family, short in STEPS:
        d = int(counts.get(verdict, 0))
        left -= d
        if d == 0:                        # rejected nothing, so it draws nothing
            skipped.append(short)
            continue
        rows.append((label, d, left, tint(family, shade)))
    kept = int(counts.get("KEEP", 0))
    if left != kept:                      # the verdicts must partition the candidates
        sys.exit(f"{window}: funnel ends at {left} but {kept} are marked KEEP")
    return rows, len(m), int(m.compact.sum()), skipped


def panel(ax, window: str, title: str) -> list[str]:
    rows, n0, n_compact, skipped = funnel(window)
    # the compact set is pruned from the SAME survivors as the main set, not
    # from the main set itself: step 4 re-run at a tighter threshold, which is
    # why it is not a subset of the 21
    pre_red = rows[-2][2]

    labels = ["all candidates"] + [r[0] for r in rows] + \
             ["redundancy, strict   |ρ| ≤ 0.75"]
    remain = [n0] + [r[2] for r in rows] + [n_compact]
    dropped = [0] + [r[1] for r in rows] + [pre_red - n_compact]
    colour = [START] + [r[3] for r in rows] + [tint(REDUNDANCY, 0.3)]

    for i, (rem, drop, c) in enumerate(zip(remain, dropped, colour)):
        ax.barh(i, rem, color=c, height=0.66, zorder=3)
        if drop:
            # the same hue, nearly washed out: "this much left at this step"
            ax.barh(i, drop, left=rem, height=0.66, zorder=3,
                    color=tint(c, 0.78), edgecolor="none")
            ax.annotate(f"−{drop}", (rem + drop, i), xytext=(5, 0),
                        textcoords="offset points", va="center",
                        fontsize=8, color=MUTED)
        ax.annotate(str(rem), (rem, i), xytext=(-6, 0), textcoords="offset points",
                    va="center", ha="right", fontsize=9.5, color="white",
                    fontweight="bold", zorder=4)

    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8.5, family="DejaVu Sans Mono")
    ax.invert_yaxis()
    ax.set_xlim(0, n0 * 1.1)
    ax.set_xticks([])
    ax.set_title(title, loc="left", color=INK, pad=10)
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    return skipped


def main() -> None:
    # t0 is the window the submission is built on, so it is the default figure
    want = next((a.split("=", 1)[1] for a in sys.argv[1:]
                 if a.startswith("--windows=")), "t0").split(",")
    windows = [w for w in want if (RESULTS / w).exists()]
    if not windows:
        sys.exit(f"no manifests for {want} under {RESULTS}")

    fig, axes = plt.subplots(1, len(windows),
                             figsize=(6.2 if len(windows) == 1 else 11.4, 2.9))
    axes = [axes] if len(windows) == 1 else list(axes)
    titles = {"t0": "t0 — 23 wells, 223 movies",
              "30min": "30 min — 12 wells, 48 movies"}
    skipped = {w: panel(ax, w, titles.get(w, w))
               for ax, w in zip(axes, windows)}

    fig.legend(handles=[
        Patch(facecolor=QUALITY, label="is it a measurement?"),
        Patch(facecolor=REDUNDANCY, label="does it duplicate one already kept?"),
    ], loc="lower center", ncol=2, frameon=False, handlelength=1.3,
        bbox_to_anchor=(0.5, -0.04))

    one = len(windows) == 1          # no need to name the window if there is one
    note = "; ".join(", ".join(v) + ("" if one else f" ({k})")
                     for k, v in skipped.items() if v)
    if note:
        fig.text(0.5, -0.12, f"gates that rejected nothing are not drawn: {note}",
                 ha="center", fontsize=7, color=MUTED, style="italic")

    fig.suptitle("87 candidates → 21 features, without ever reading the virus labels",
                 x=0.005, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))

    DOCS.mkdir(exist_ok=True)
    dest = DOCS / "selection_funnel.pdf"
    fig.savefig(dest, bbox_inches="tight")
    print(f"wrote {dest}")
    if "--svg" in sys.argv[1:]:
        svg = dest.with_suffix(".svg")
        fig.savefig(svg, bbox_inches="tight")
        print(f"wrote {svg}")
    plt.close(fig)


if __name__ == "__main__":
    main()
