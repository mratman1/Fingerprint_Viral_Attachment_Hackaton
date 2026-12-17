"""Draw what select_features.py does, in three steps.

    python feature_selection_diagram.py

Counts come from feature_manifest_t0.csv, not from this file, so the diagram
cannot drift away from the selection it describes.

The one thing to carry away: every test below asks "is this number a
measurement?", never "does it separate the conditions". The selection never
looks at which virus is in the well, which is what makes it legitimate to ask
about conditions afterwards on the same 23 wells.

Writes out/feature_selection.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# The repo runs these with `python3 -I`, which drops the script's own folder
# from sys.path. Put it back, so `common` resolves -- and only it.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import FAINT, OUT, TEXT, TEXT_2
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
HERE = Path(__file__).resolve().parent


def find_manifest():
    for base in [HERE, *HERE.parents]:
        for rel in [("results", "t0"), ("well-features", "results")]:
            c = base.joinpath(*rel, "feature_manifest_t0.csv")
            if c.exists():
                return c
    raise SystemExit("could not find feature_manifest_t0.csv above " + str(HERE))


def box(ax, x, y, w, h, color, lw=2.2, fc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                linewidth=lw, edgecolor=color, facecolor=fc, zorder=2))


def arrow(ax, x0, y0, x1, y1, color=TEXT_2, lw=2.2, style="-|>"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style,
                                 mutation_scale=22, linewidth=lw, color=color,
                                 zorder=3, shrinkA=0, shrinkB=0))


def main():
    m = pd.read_csv(find_manifest())
    v = m.verdict.value_counts()
    n0 = len(m)
    d1 = int(v.get("unreliable (split-half)", 0) + v.get("unreliable (movie resampling)", 0)
             + v.get("weighting-sensitive", 0) + v.get("sparse (missing wells)", 0))
    d2 = int(v.get("instrument-driven", 0))
    d3 = int(v.get("redundant", 0))
    n1, n2, n3 = n0 - d1, n0 - d1 - d2, n0 - d1 - d2 - d3
    n_compact = int(m.compact.sum()) if "compact" in m else 0

    steps = [
        (BLUE, "1.  Is it a measurement?",
         "Can the number agree with itself?\nNothing here involves the virus.",
         [("split-half by movie", "split each well's movies in two, recompute,\n"
                                  "correlate the halves across wells (20 splits,\n"
                                  "median). rho >= 0.50",
           int(v.get("unreliable (split-half)", 0))),
          ("movie resampling", "share of the between-well spread that is NOT\n"
                               "movie sampling noise. rel >= 0.50",
           int(v.get("unreliable (movie resampling)", 0))),
          ("level consistency", "pool all segments vs average within each track\n"
                                "first; the two rankings must agree. rho >= 0.80",
           int(v.get("weighting-sensitive", 0)))],
         n0, n1, d1),
        (ORANGE, "2.  Is it the instrument?",
         "Does it track an acquisition setting\nrather than the biology?",
         [("frame interval", "Spearman against frame interval WITHIN each\n"
                             "cell line x replicate group, signs must agree\n"
                             "across groups. |rho| <= 0.60", d2),
          ("missing wells", "a feature absent in any well is dropped", 0)],
         n1, n2, d2),
        (GREEN, "3.  Is it new?",
         "Does it repeat something already kept?",
         [("greedy redundancy", "walk survivors most-reliable-first, drop any\n"
                                "whose |Spearman| with an already-kept feature\n"
                                "exceeds the threshold. |rho| <= 0.90", d3),
          ("the partner is recorded", "nothing is dropped silently:\n"
                                      "redundant_with names what absorbed it", 0)],
         n2, n3, d3),
    ]

    fig, ax = plt.subplots(figsize=(17, 9.5))
    ax.set_xlim(0, 3); ax.set_ylim(-0.26, 1.72); ax.axis("off")

    ax.text(0.02, 1.66, "How the 21 features were chosen", fontsize=21,
            color=TEXT, va="top", fontweight="bold")
    ax.text(0.02, 1.565,
            "select_features.py, condition-blind: no test below looks at which "
            "virus is in the well, so asking about conditions afterwards on the "
            "same 23 wells is still fair.",
            fontsize=12.5, color=TEXT_2, va="top")

    for i, (c, title, sub, tests, nin, nout, dropped) in enumerate(steps):
        x = 0.02 + i * 0.99
        box(ax, x, 0.32, 0.93, 1.12, c)
        ax.text(x + 0.035, 1.37, title, fontsize=16, color=c, va="top",
                fontweight="bold")
        ax.text(x + 0.035, 1.285, sub, fontsize=11.5, color=TEXT_2, va="top")

        y = 1.14
        for name, body, nd in tests:
            ax.text(x + 0.035, y, name, fontsize=12.5, color=TEXT, va="top",
                    fontweight="bold")
            ax.text(x + 0.035, y - 0.055, body, fontsize=10.2, color=TEXT_2,
                    va="top", linespacing=1.45)
            if nd:
                ax.text(x + 0.895, y, f"-{nd}", fontsize=13, color=c, va="top",
                        ha="right", fontweight="bold")
            y -= 0.055 + 0.052 * (body.count("\n") + 1) + 0.055
        ax.text(x + 0.035, 0.355, f"{nin}  →  {nout}      "
                f"({dropped} dropped)", fontsize=13, color=c, va="bottom")

    # the funnel along the bottom
    ybar = 0.15
    for i, (lab, n, c) in enumerate([
            (f"{n0} candidate\nobservables", n0, TEXT_2),
            (f"{n1} survive", n1, BLUE), (f"{n2} survive", n2, ORANGE),
            (f"{n3} features kept", n3, GREEN)]):
        xx = 0.06 + i * 0.96
        ax.text(xx, ybar, lab, fontsize=13.5, color=c, ha="center", va="center",
                fontweight="bold" if i in (0, 3) else "normal")
        if i < 3:
            arrow(ax, xx + 0.30, ybar, xx + 0.66, ybar, color=FAINT, lw=3)

    ax.text(0.02, -0.03,
            f"Also reported, never used as a filter: a stability score, the "
            f"share of 243 threshold settings that keep the feature — and "
            f"rho_density, the correlation with particle density\n"
            f"(a mediator, not an artefact, so nothing is rejected for it). "
            f"Rerunning step 3 at |rho| <= 0.75 instead of 0.90 gives the "
            f"{n_compact}-feature compact set, which is NOT a subset of the {n3}.",
            fontsize=11, color=TEXT_2, va="top", linespacing=1.7)

    out = OUT
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "feature_selection.png", facecolor="white", dpi=200,
                bbox_inches="tight")
    plt.close(fig)
    print(f"{n0} candidates -> {n1} -> {n2} -> {n3} kept ({n_compact} compact)")
    print(f"wrote {out / 'feature_selection.png'}")


if __name__ == "__main__":
    main()
