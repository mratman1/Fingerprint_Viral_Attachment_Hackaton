"""Pieces every script here needs: the palette, the well table, the figure furniture.

Nothing in this file decides anything about the analysis. It exists so that
pca.py, lda.py, separation.py, clustering.py and trajectory_msd.py agree on
what a Wuhan well looks like and read the same two CSVs the same way, instead
of each carrying its own copy.

The one modelling choice that does live here is `lda_model()`, because three
scripts fit the same shrinkage LDA and they must fit the *same* one for their
numbers to be comparable.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# --- palette --------------------------------------------------------------
TEXT, TEXT_2, FAINT = "#191919", "#666666", "#d4d4d4"
VIRUS = {"Wuhan": "#257de0", "Omicron": "#f47230", "NL63": "#00b894"}
MARKER = {"Calu-3": "o", "LLC": "^"}
POS, NEG = "#e03131", "#2566d8"      # red = pushes up, blue = pushes down

SEED = 0

# <repo>/results/feature_analysis/<n>_features/ -- pass --out to keep variants
# apart, e.g. --out ../../results/feature_analysis/c5
OUT = Path(__file__).resolve().parents[2] / "results" / "feature_analysis"


# --- the well table -------------------------------------------------------
def default_meta(features):
    """The metadata table that belongs to a feature table, beside it.

    features_t0_per_well.csv            -> metadata_t0_per_well.csv
    features_30min_compact_per_well.csv -> metadata_30min_per_well.csv

    so the same default works for either window and for either feature set,
    instead of naming the t0 file and silently mismatching at 30min.
    """
    features = Path(features)
    return features.parent / (features.name
                              .replace("features_", "metadata_")
                              .replace("compact_", ""))


def add_common_args(p, classes=False):
    """The arguments every script takes, so their command lines match."""
    p.add_argument("features", type=Path,
                   help="per-well feature table (well_id + one column per feature)")
    p.add_argument("--meta", type=Path, default=None,
                   help="per-well metadata; default: the matching metadata "
                        "table beside the feature table")
    p.add_argument("--out", type=Path, default=OUT,
                   help="where figures go. Each run lands in a subfolder named "
                        "after the number of features it read, e.g. "
                        "21_features, so the 21- and 8-feature runs never "
                        "overwrite each other")
    if classes:
        p.add_argument("--classes", choices=["7", "5"], default="7",
                       help="7: every arm separate. 5: NL63 active and inactive merged")
    return p


def load(features, meta=None, classes="7"):
    """Features and metadata for the same wells, in the same order.

    `combo` is the label the analyses use: cell line + virus arm. At
    classes="5" the active and inactivated NL63 arms are merged, which is the
    honest grouping if you do not expect inactivation to change the motion.
    """
    f = pd.read_csv(features).set_index("well_id").sort_index()
    m = pd.read_csv(meta or default_meta(features))
    m = m.set_index("well_id").sort_index()
    if not f.index.equals(m.index):
        raise SystemExit("feature and metadata wells do not match")
    m["combo"] = m.cell_line + " — " + m.condition
    if str(classes) == "5":
        m["combo"] = (m.combo.str.replace(" active", "", regex=False)
                      .str.replace(" inactive", "", regex=False))
    return f, m


def virus_of(condition):
    """Wuhan / Omicron / NL63, from a condition string."""
    return next(v for v in VIRUS if v.lower() in condition.lower())


def out_dir(base, n_features):
    """21_features and 8_features never overwrite each other."""
    d = Path(base) / f"{n_features}_features"
    d.mkdir(parents=True, exist_ok=True)
    return d


def zscore(X):
    """Every feature arrives with the same weight; without this the axes would
    just follow whichever feature happens to have the largest units."""
    return (X - X.mean(0)) / X.std(0, ddof=1)


def eta2(values, labels):
    """Share of an axis's spread that sits between conditions, not within them.

    The chance level is (k-1)/(n-1) -- with 23 wells and 7 conditions that is
    0.27, so an eta2 below a quarter means nothing at all.
    """
    values = np.asarray(values, float)
    grand = values.mean()
    between = sum(len(g) * (g.mean() - grand) ** 2
                  for _, g in pd.Series(values).groupby(np.asarray(labels)))
    return between / ((values - grand) ** 2).sum()


def lda_model():
    """Shrinkage LDA, the one model all three LDA-using scripts share.

    With more features than wells the within-class covariance is singular.
    Ledoit-Wolf shrinkage pulls it towards a diagonal by an amount chosen from
    the data, which is what keeps the fit from simply memorising the wells.
    """
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(),
                         LinearDiscriminantAnalysis(solver="eigen",
                                                    shrinkage="auto"))


# --- figure furniture -----------------------------------------------------
def style(ax):
    """Recessive axes: two spines, black ticks, no box."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("black")
    ax.tick_params(colors="black", labelcolor=TEXT, labelsize=9)


def groups_of(m):
    """Virus gives the colour, cell line the marker, inactivation the fill."""
    return [m.condition.map(virus_of), m.cell_line,
            m.condition.str.contains("inactive")]


def well_scatter(ax, m, Z, i, j, xlabel, ylabel, s=95, origin=True, equal=True):
    """One point per well, coloured by virus and shaped by cell line.

    origin/equal are on for projected spaces (PCA, LDA), where the origin is
    meaningful and the two axes share a unit; off for raw feature pairs, where
    neither is true.
    """
    for (virus, cell, inactive), g in m.assign(x=Z[:, i], y=Z[:, j]).groupby(groups_of(m)):
        c = VIRUS[virus]
        ax.scatter(g.x, g.y, marker=MARKER[cell], s=s,
                   facecolor="white" if inactive else c, edgecolor=c,
                   linewidth=1.8, zorder=3)
    if origin:
        ax.axhline(0, color=FAINT, lw=0.8, zorder=0)
        ax.axvline(0, color=FAINT, lw=0.8, zorder=0)
    ax.set_xlabel(xlabel, color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    if equal:
        ax.set_aspect("equal", adjustable="datalim")
    style(ax)


def legend_handles(m, inactivated=True, cluster_line=False):
    """Only the keys the figure actually uses.

    inactivated=False for figures that fill every marker regardless, where a
    hollow-marker key would promise a distinction the picture does not draw.
    """
    seen = {virus_of(c) for c in m.condition}
    h = [Line2D([], [], ls="", marker="o", ms=9, color=c, label=v)
         for v, c in VIRUS.items() if v in seen]
    h += [Line2D([], [], ls="", marker=mk, ms=9, color=TEXT_2, label=c)
          for c, mk in MARKER.items() if (m.cell_line == c).any()]
    if inactivated and m.condition.str.contains("inactive").any():
        h += [Line2D([], [], ls="", marker="o", ms=9, mfc="white", mec=TEXT_2,
                     mew=1.8, color="none", label="inactivated")]
    if cluster_line:
        h += [Line2D([], [], color=TEXT_2, lw=1,
                     label="k-means cluster (label-blind)")]
    return h


def bar_panel(ax, s, xlabel, by_abs, top=None):
    """One axis of a loadings figure.

    by_abs=False  sorted by signed value: shows the structure of the axis,
                  which features sit at one end and which at the other.
    by_abs=True   sorted by size, largest at the top: shows which feature
                  dominates. Bars carry no sign, so colour carries it instead.
    """
    s = s.reindex(s.abs().sort_values().index) if by_abs else s.sort_values()
    if top:
        s = s.tail(top) if by_abs else s
    ax.barh(range(len(s)), s.abs() if by_abs else s.values,
            color=[POS if v > 0 else NEG for v in s.values],
            height=0.72, edgecolor="none")
    ax.set_yticks(range(len(s)))
    ax.set_yticklabels(s.index, fontsize=11)
    ax.set_xlabel(xlabel, color=TEXT, fontsize=13)
    ax.set_ylim(-0.7, len(s) - 0.3)
    ax.tick_params(colors="black", labelcolor=TEXT, labelsize=11, length=4)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(FAINT)
    if by_abs:
        ax.set_xlim(left=0)
    else:
        ax.axvline(0, color=TEXT_2, lw=1)


def sign_key():
    return [Patch(facecolor=POS, label="positive contribution"),
            Patch(facecolor=NEG, label="negative contribution")]


def save(fig, out, name, title=None, title_size=12):
    """Write the figure, with the running title all these figures share."""
    if title:
        fig.suptitle(title, fontsize=title_size, color=TEXT, x=0.005, ha="left")
    fig.savefig(Path(out) / name, facecolor="white", dpi=200, bbox_inches="tight")
    plt.close(fig)
