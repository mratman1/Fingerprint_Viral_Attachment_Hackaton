"""
The selection funnel: how 87 candidate descriptors become 21 (or 8).

    python3 -I plot_selection_funnel.py              # both windows, from results/
    python3 -I plot_selection_funnel.py --svg        # also the SVG docs/features.md embeds

Reads the manifests written by select_features.py -- nothing else, no dataset --
and counts the verdicts.  Each candidate carries the FIRST verdict it fails, so
the counts are a true funnel: they sum to the number of candidates, and no
feature is counted twice.

The figure separates the two things the pipeline does, because they are not the
same kind of decision:

  QUALITY GATES (checks 1a-3) ask whether a number is a MEASUREMENT -- does it
  reproduce, is it free of movie-sampling noise, does it survive a change of
  weighting, is it defined everywhere.  A feature dropped here is not a
  measurement of this dataset at all.

  COMPRESSION (check 4) asks only whether a measurement DUPLICATES one already
  kept.  Nothing is judged unreliable here; the information survives in its
  partner, which is why the dropped bar is drawn hatched rather than solid.

Greyscale-safe by construction: the only colours are inks, and the solid/hatched
distinction carries the quality-vs-compression split on its own.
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
BAR, DROP = "#4a4a4a", "#cfcfcf"

# verdict in the manifest -> (row label, what the gate is)
STEPS = [
    ("unreliable (split-half)",       "1a  split-half by movie",      "rel_split ≥ 0.5"),
    ("unreliable (movie resampling)", "1b  movie resampling",         "rel_movie ≥ 0.5"),
    ("weighting-sensitive",           "1c  level consistency",        "level_rho ≥ 0.8"),
    ("instrument-driven",             "2   instrument",               "|instr_rho| ≤ 0.6"),
    ("sparse (missing wells)",        "3   support",                  "defined in every well"),
    ("redundant",                     "4   redundancy",               "|ρ| ≤ 0.90"),
]

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "legend.fontsize": 7.2,
    "axes.edgecolor": INK, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": INK, "ytick.color": INK,
})


def funnel(window: str) -> tuple[list[tuple[str, str, int, int, bool]], int, int]:
    """(label, gate, dropped, remaining_after, is_compression) per step."""
    man = RESULTS / window / f"feature_manifest_{window}.csv"
    if not man.exists():
        sys.exit(f"missing {man} -- run select_features.py first")
    m = pd.read_csv(man)
    counts = m.verdict.value_counts()
    rows, left = [], len(m)
    for verdict, label, gate in STEPS:
        d = int(counts.get(verdict, 0))
        left -= d
        rows.append((label, gate, d, left, verdict == "redundant"))
    kept = int(counts.get("KEEP", 0))
    if left != kept:                      # the verdicts must partition the candidates
        sys.exit(f"{window}: funnel ends at {left} but {kept} are marked KEEP")
    return rows, len(m), int(m.compact.sum())


def panel(ax, window: str, title: str) -> None:
    rows, n0, n_compact = funnel(window)
    # the compact set is pruned from the SAME survivors as the main set, not
    # from the main set itself: it is step 4 re-run at a tighter threshold, and
    # it is not a subset of the 21
    pre_red = rows[-2][3]
    labels = ["    candidates"] + [r[0] for r in rows] + ["4'  redundancy, strict"]
    gates = [""] + [r[1] for r in rows] + ["|ρ| ≤ 0.75, same survivors"]
    remain = [n0] + [r[3] for r in rows] + [n_compact]
    dropped = [0] + [r[2] for r in rows] + [pre_red - n_compact]
    comp = [False] + [r[4] for r in rows] + [True]

    y = range(len(labels))
    for i, (rem, drop, is_c) in enumerate(zip(remain, dropped, comp)):
        ax.barh(i, rem, color=BAR, height=0.62, zorder=3)
        if drop:
            ax.barh(i, drop, left=rem, height=0.62, zorder=3,
                    color=DROP, edgecolor=MUTED, lw=0.5,
                    hatch="///" if is_c else None)
            ax.annotate(f"−{drop}", (rem + drop, i), xytext=(4, 0),
                        textcoords="offset points", va="center",
                        fontsize=7.2, color=MUTED)
        ax.annotate(str(rem), (rem, i), xytext=(-4, 0), textcoords="offset points",
                    va="center", ha="right", fontsize=7.5, color="white", zorder=4)
        if gates[i]:
            ax.annotate(gates[i], (0, i), xytext=(3, -9), textcoords="offset points",
                        va="center", fontsize=6.3, color=MUTED, zorder=4)

    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(0, n0 * 1.12)
    ax.set_xlabel("features", color=INK)
    ax.set_title(title, loc="left", color=INK)
    ax.xaxis.grid(True, color=GRID, lw=0.4, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)


def main() -> None:
    windows = [w for w in ("t0", "30min") if (RESULTS / w).exists()]
    fig, axes = plt.subplots(1, len(windows), figsize=(4.6 * len(windows), 3.5))
    axes = [axes] if len(windows) == 1 else list(axes)
    titles = {"t0": "t0 window — 23 wells, 223 movies",
              "30min": "30 min window — 12 wells, 48 movies"}
    for ax, w in zip(axes, windows):
        panel(ax, w, titles.get(w, w))

    fig.legend(handles=[
        Patch(facecolor=BAR, label="kept at this step"),
        Patch(facecolor=DROP, edgecolor=MUTED, lw=0.5,
              label="dropped: not a measurement"),
        Patch(facecolor=DROP, edgecolor=MUTED, lw=0.5, hatch="///",
              label="dropped: duplicates a feature already kept"),
    ], loc="lower center", ncol=3, frameon=False, handlelength=1.4,
        bbox_to_anchor=(0.5, -0.01))

    fig.suptitle("Condition-blind feature selection: the virus labels are never read",
                 x=0.005, ha="left", fontsize=9.5, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))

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
