"""LDA of the per-well feature table: axes built to separate the conditions.

    python lda.py features_t0_per_well.csv
    python lda.py features_t0_per_well.csv --classes 5

Unlike PCA, LDA is given the labels, so the picture it draws is guaranteed to
look good and is worth nothing on its own. Everything here exists to say what
it is worth:

  * leave-one-well-out accuracy -- the model is refitted 23 times, each time
    without the well it then has to place, so no well helps predict itself;
  * the same thing with the condition labels shuffled, a few hundred times,
    which is what "looking separated" is worth when there is nothing there.

Wells are the unit throughout, never movies: movies from one well are not
independent of each other, and treating them as such inflates everything.

--classes 5 merges active and UV-inactivated NL63. Nothing about UV should
change how spike binds, so if the two arms are genuinely alike, asking the
model to split them is asking it to fit noise.

Writes to out/:
    lda_scores.png     wells on LD1/LD2 and LD1/LD3, plus the permutation nulls
    lda_loadings.png   what each discriminant axis is made of
"""
import argparse
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TEXT, TEXT_2, FAINT = "#191919", "#666666", "#d4d4d4"
VIRUS = {"Wuhan": "#257de0", "Omicron": "#f47230", "NL63": "#00b894"}
MARKER = {"Calu-3": "o", "LLC": "^"}
N_PERM = 200
SEED = 0

# LLC NL63 has only 2 wells, so in its leave-one-out folds that class is down to
# a single well and sklearn says so once per fold. The shrinkage handles it; the
# warning is just noise here.
warnings.filterwarnings("ignore", message="Only one sample available")


# <repo>/results/distinguishability/; pass --out to keep runs apart, e.g.
# --out ../../results/distinguishability/lda_t0_21
OUT_DEFAULT = Path(__file__).resolve().parents[2] / "results" / "distinguishability"


def default_meta(features: Path) -> Path:
    """The metadata table that belongs to a feature table, beside it.

    features_t0_per_well.csv         -> metadata_t0_per_well.csv
    features_30min_compact_per_well.csv -> metadata_30min_per_well.csv

    so the same default works for either window and for either feature set,
    instead of naming the t0 file and silently mismatching at 30min.
    """
    return features.parent / (features.name
                              .replace("features_", "metadata_")
                              .replace("compact_", ""))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("features", type=Path,
                   help="per-well feature table (well_id + one column per feature)")
    p.add_argument("--meta", type=Path, default=None,
                   help="per-well metadata; default: the metadata table beside the "
                        "beside the feature table")
    p.add_argument("--classes", choices=["7", "5"], default="7",
                   help="7: every arm separate. 5: NL63 active and inactive merged")
    p.add_argument("--out", type=Path, default=OUT_DEFAULT)
    p.add_argument("--permutations", type=int, default=N_PERM)
    return p.parse_args()


def load(features, meta, classes):
    f = pd.read_csv(features).set_index("well_id").sort_index()
    meta = meta or default_meta(features)
    m = pd.read_csv(meta).set_index("well_id").sort_index()
    if not f.index.equals(m.index):
        raise SystemExit("feature and metadata wells do not match")
    m["combo"] = m.cell_line + " — " + m.condition
    if classes == "5":
        m["combo"] = (m.combo.str.replace(" active", "", regex=False)
                      .str.replace(" inactive", "", regex=False))
    return f, m


def virus_of(condition):
    return next(v for v in VIRUS if v.lower() in condition.lower())


def model():
    """Shrinkage LDA.

    With 25 features and 23 wells the within-class covariance cannot be
    estimated properly -- it is singular. Ledoit-Wolf shrinkage pulls it
    towards a diagonal by an amount chosen from the data, which is what keeps
    the fit from simply memorising the wells.
    """
    return make_pipeline(StandardScaler(),
                         LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto"))


def loo_accuracy(X, y):
    pred = cross_val_predict(model(), X, y, cv=LeaveOneOut())
    return (pred == y).mean(), pred


def fitted_F(X, y):
    """Between-over-within spread on LD1 of a model fitted to all the wells.

    This is the number the eye reads off the picture, and the permutation null
    below is there to show how large it gets from nothing at all.
    """
    Z = model().fit(X, y).transform(X)[:, 0]
    k, n = len(np.unique(y)), len(y)
    grand = Z.mean()
    between = sum(len(g) * (g.mean() - grand) ** 2
                  for _, g in pd.Series(Z).groupby(pd.Series(y).values))
    within = sum(((g - g.mean()) ** 2).sum()
                 for _, g in pd.Series(Z).groupby(pd.Series(y).values))
    return (between / (k - 1)) / (within / (n - k))


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("black")
    ax.tick_params(colors="black", labelcolor=TEXT, labelsize=9)


def groups_of(m):
    return [m.condition.map(virus_of), m.cell_line,
            m.condition.str.contains("inactive")]


def scatter(ax, m, Z, i, j, var):
    for (virus, cell, inactive), g in m.assign(x=Z[:, i], y=Z[:, j]).groupby(groups_of(m)):
        c = VIRUS[virus]
        ax.scatter(g.x, g.y, marker=MARKER[cell], s=95,
                   facecolor="white" if inactive else c, edgecolor=c,
                   linewidth=1.8, zorder=3)
    ax.axhline(0, color=FAINT, lw=0.8, zorder=0)
    ax.axvline(0, color=FAINT, lw=0.8, zorder=0)
    ax.set_xlabel(f"LD{i + 1} ({var[i]:.0%} of between-condition spread)", color=TEXT)
    ax.set_ylabel(f"LD{j + 1} ({var[j]:.0%})", color=TEXT)
    ax.set_aspect("equal", adjustable="datalim")
    style(ax)


def legend_handles(m):
    seen = {virus_of(c) for c in m.condition}
    h = [Line2D([], [], ls="", marker="o", ms=9, color=c, label=v)
         for v, c in VIRUS.items() if v in seen]
    h += [Line2D([], [], ls="", marker=mk, ms=9, color=TEXT_2, label=c)
          for c, mk in MARKER.items() if (m.cell_line == c).any()]
    if m.condition.str.contains("inactive").any():
        h += [Line2D([], [], ls="", marker="o", ms=9, mfc="white", mec=TEXT_2,
                     mew=1.8, color="none", label="inactivated")]
    return h


def main():
    a = parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    f, m = load(a.features, a.meta, a.classes)
    cols = list(f.columns)
    X = f.values.astype(float)
    y = m.combo.to_numpy(dtype=object)
    n, k = len(y), len(np.unique(y))

    acc, pred = loo_accuracy(X, y)
    F = fitted_F(X, y)
    rng = np.random.default_rng(SEED)
    perm = [rng.permutation(y) for _ in range(a.permutations)]
    null = np.array([loo_accuracy(X, yy)[0] for yy in perm])
    nullF = np.array([fitted_F(X, yy) for yy in perm])
    p = (1 + (null >= acc).sum()) / (1 + a.permutations)
    pF = (1 + (nullF >= F).sum()) / (1 + a.permutations)
    chance = pd.Series(y).value_counts(normalize=True).max()

    print(f"{n} wells, {len(cols)} features, {k} conditions")
    print(f"{'leave-one-well-out accuracy':28s} {acc:.3f}   null {null.mean():.3f} mean, "
          f"{null.max():.3f} max   p = {p:.3f}")
    print(f"{'fitted F on LD1':28s} {F:.1f}     null {np.median(nullF):.1f} median, "
          f"{nullF.max():.1f} max   p = {pF:.3f}")
    print(f"{'largest-class baseline':28s} {chance:.3f}   "
          f"({a.permutations} relabelings)")

    fit = model().fit(X, y)
    lda = fit.named_steps["lineardiscriminantanalysis"]
    Z = fit.transform(X)
    # eigen+shrinkage leaves these unnormalised, and they can exceed 1
    var = lda.explained_variance_ratio_ / lda.explained_variance_ratio_.sum()
    scal = lda.scalings_[:, :Z.shape[1]]

    fig = plt.figure(figsize=(15, 6.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.7, 1, 1], hspace=0.35, wspace=0.3)
    big = fig.add_subplot(gs[:, 0])
    scatter(big, m, Z, 0, 1, var)
    big.legend(handles=legend_handles(m), frameon=False, fontsize=8,
               labelcolor=TEXT, loc="best")
    for ax, (i, j) in zip([fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])],
                          [(0, 2), (1, 2)]):
        scatter(ax, m, Z, i, j, var)

    ax = fig.add_subplot(gs[0, 2])
    ax.hist(null, bins=np.arange(0, 1.02, 1 / n), color=FAINT, edgecolor="white",
            lw=0.5, label=f"{a.permutations} random relabelings")
    ax.axvline(acc, color="#f47230", lw=2, label=f"real labels ({acc:.2f})")
    ax.axvline(chance, color=TEXT_2, lw=1, ls=(0, (4, 3)),
               label=f"largest class ({chance:.2f})")
    ax.set_xlabel("leave-one-well-out accuracy", color=TEXT)
    ax.set_ylabel("relabelings", color=TEXT)
    ax.set_title(f"held out: p = {p:.3f}", fontsize=10, loc="left", color=TEXT)
    ax.legend(frameon=False, fontsize=7, labelcolor=TEXT)
    style(ax)

    ax = fig.add_subplot(gs[1, 2])
    ax.hist(np.log10(nullF), bins=18, color=FAINT, edgecolor="white", lw=0.5,
            label=f"{a.permutations} random relabelings")
    ax.axvline(np.log10(F), color="#f47230", lw=2, label=f"real labels ({F:.0f})")
    ax.set_xlabel("log10 fitted F on LD1", color=TEXT)
    ax.set_ylabel("relabelings", color=TEXT)
    ax.set_title(f"fitted: p = {pF:.3f}", fontsize=10, loc="left", color=TEXT)
    ax.legend(frameon=False, fontsize=7, labelcolor=TEXT)
    style(ax)

    fig.suptitle("LDA: the separation you see is fitted — the histograms are "
                 "what it is worth", fontsize=12, color=TEXT, x=0.005, ha="left")
    fig.savefig(a.out / "lda_scores.png", facecolor="white", dpi=200,
                bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 6.5))
    for ax, i in zip(axes, range(3)):
        s = pd.Series(scal[:, i], index=cols).sort_values()
        ax.barh(range(len(s)), s.values,
                color=["#f47230" if x < 0 else "#257de0" for x in s.values],
                edgecolor="black", lw=0.5)
        ax.set_yticks(range(len(s)))
        ax.set_yticklabels(s.index, fontsize=7)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel(f"weight on LD{i + 1} ({var[i]:.0%})", color=TEXT)
        style(ax)
    fig.suptitle("What the discriminant axes are made of (z-scored features). "
                 "A weight is not an importance: correlated features share and "
                 "cancel.", fontsize=12, color=TEXT, x=0.005, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(a.out / "lda_loadings.png", facecolor="white", dpi=200,
                bbox_inches="tight")
    plt.close(fig)

    print("\nconfusion, leave-one-well-out (rows true, columns predicted):")
    print(pd.crosstab(pd.Series(y, name="true"),
                      pd.Series(pred, name="predicted")).to_string())
    print(f"\nwrote lda_scores.png, lda_loadings.png to {a.out}")


if __name__ == "__main__":
    main()
