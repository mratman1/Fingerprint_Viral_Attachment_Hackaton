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

--classes 5 merges active and inactivated NL63 -- the organisers do not
document the inactivation treatment. If the two arms are genuinely alike,
asking the model to split them is asking it to fit noise.

Writes to out/:
    lda_scores.png     wells on LD1/LD2 and LD1/LD3, plus the permutation nulls
    lda_loadings.png   what each discriminant axis is made of
"""
import argparse
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneOut, cross_val_predict

# The repo runs these with `python3 -I`, which drops the script's own folder
# from sys.path. Put it back, so `common` resolves -- and only it.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (FAINT, SEED, TEXT, TEXT_2, add_common_args, bar_panel,
                    lda_model, legend_handles, load, out_dir, save, sign_key,
                    style, well_scatter)

N_PERM = 200

# LLC NL63 has only 2 wells, so in its leave-one-out folds that class is down to
# a single well and sklearn says so once per fold. The shrinkage handles it; the
# warning is just noise here.
warnings.filterwarnings("ignore", message="Only one sample available")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p, classes=True)
    p.add_argument("--permutations", type=int, default=N_PERM)
    return p.parse_args()


def loo_accuracy(X, y):
    pred = cross_val_predict(lda_model(), X, y, cv=LeaveOneOut())
    return (pred == y).mean(), pred


def fitted_F(X, y):
    """Between-over-within spread on LD1 of a model fitted to all the wells.

    This is the number the eye reads off the picture, and the permutation null
    below is there to show how large it gets from nothing at all.
    """
    Z = lda_model().fit(X, y).transform(X)[:, 0]
    k, n = len(np.unique(y)), len(y)
    grand = Z.mean()
    between = sum(len(g) * (g.mean() - grand) ** 2
                  for _, g in pd.Series(Z).groupby(pd.Series(y).values))
    within = sum(((g - g.mean()) ** 2).sum()
                 for _, g in pd.Series(Z).groupby(pd.Series(y).values))
    return (between / (k - 1)) / (within / (n - k))


def feature_importance(X, y, cols):
    """What each feature is actually worth, measured by refitting without it.

    A discriminant weight is not an importance: two features that say the same
    thing split the weight between them, or take large opposite weights that
    cancel, and either way the number says nothing about what you would lose by
    not measuring one. So nothing here reads the weights. Three questions
    instead, all in leave-one-well-out accuracy, all honest:

      alone       the feature on its own. How much does it carry?
      drop one    remove it, refit, how much accuracy is lost? A feature with a
                  near-duplicate scores ~0 here however large its weight,
                  because its partner covers for it -- which is the truth.
      drop group  remove its whole correlated family. This is what "drop one"
                  cannot see, and it is usually the number you want: how much
                  unique information that kind of measurement contributes.

    Families are complete-linkage clusters of 1 - |Spearman| cut at 0.25, i.e.
    everything correlated at |rho| >= 0.75 ends up together.
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    from scipy.stats import spearmanr

    base = loo_accuracy(X, y)[0]
    keep = list(range(len(cols)))
    alone = np.array([loo_accuracy(X[:, [j]], y)[0] for j in keep])
    drop1 = np.array([base - loo_accuracy(X[:, [c for c in keep if c != j]], y)[0]
                      for j in keep])

    rho = np.abs(spearmanr(X).statistic)
    np.fill_diagonal(rho, 1.0)
    d = np.clip(1 - rho, 0, None)
    grp = fcluster(linkage(squareform(d, checks=False), "complete"), 0.25, "distance")
    dropg = np.zeros(len(cols))
    for g in np.unique(grp):
        rest = [c for c in keep if grp[c] != g]
        lost = base - (loo_accuracy(X[:, rest], y)[0] if rest else 0.0)
        dropg[grp == g] = lost

    return pd.DataFrame({"feature": cols, "alone": alone, "drop_one": drop1,
                         "family": grp, "family_size": [int((grp == g).sum())
                                                        for g in grp],
                         "drop_family": dropg}), base


def main():
    a = parse_args()
    f, m = load(a.features, a.meta, a.classes)
    cols = list(f.columns)
    out = out_dir(a.out, len(cols))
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

    fit = lda_model().fit(X, y)
    lda = fit.named_steps["lineardiscriminantanalysis"]
    Z = fit.transform(X)
    # eigen+shrinkage leaves these unnormalised, and they can exceed 1
    var = lda.explained_variance_ratio_ / lda.explained_variance_ratio_.sum()
    scal = lda.scalings_[:, :Z.shape[1]]

    fig = plt.figure(figsize=(15, 6.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.7, 1, 1], hspace=0.35, wspace=0.3)
    big = fig.add_subplot(gs[:, 0])
    ld = lambda i, long=False: (f"LD{i + 1} ({var[i]:.0%}"
                                + (" of between-condition spread)" if long else ")"))
    well_scatter(big, m, Z, 0, 1, ld(0, True), ld(1))
    big.legend(handles=legend_handles(m), frameon=False, fontsize=8,
               labelcolor=TEXT, loc="best")
    for ax, (i, j) in zip([fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])],
                          [(0, 2), (1, 2)]):
        well_scatter(ax, m, Z, i, j, ld(i, True), ld(j))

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

    save(fig, out, "lda_scores.png",
         "LDA: the separation you see is fitted — the histograms are "
         "what it is worth")

    for by_abs, name, head in [
            (False, "lda_loadings.png",
             "What each discriminant axis is made of \u2014 a weight is not an "
             "importance: correlated features share and cancel"),
            (True, "lda_weights_ranked.png",
             "Which feature carries most weight on each axis \u2014 same numbers, "
             "ranked by size. Weight is not importance; see lda_importance.png")]:
        fig, axes = plt.subplots(1, 3, figsize=(17, 7.5))
        for ax, i in zip(axes, range(3)):
            bar_panel(ax, pd.Series(scal[:, i], index=cols),
                      f"weight on LD{i + 1}  ({var[i]:.0%} of the "
                      f"between-condition spread)", by_abs)
        fig.suptitle(head, fontsize=15, color=TEXT, x=0.005, ha="left")
        fig.legend(handles=sign_key(), frameon=False, fontsize=12,
                   labelcolor=TEXT, loc="upper right",
                   bbox_to_anchor=(0.998, 1.0), ncol=2)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        save(fig, out, name)

    imp, base = feature_importance(X, y, cols)
    print(f"\nfeature importance by refitting (base accuracy {base:.3f}):")
    print(imp.sort_values("drop_family", ascending=False)
          .round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(17, 7.5))
    for ax, (col, lab) in zip(axes, [
            ("alone", "accuracy using this feature alone"),
            ("drop_one", "accuracy lost when it is removed"),
            ("drop_family", "accuracy lost when its whole\ncorrelated family is removed")]):
        bar_panel(ax, imp.set_index("feature")[col], lab, by_abs=False)
    axes[0].axvline(chance, color=TEXT_2, lw=1.2, ls=(0, (4, 3)))
    axes[0].annotate(f"chance {chance:.2f}", (chance, len(imp) - 0.6),
                     fontsize=10, color=TEXT_2, ha="center", va="bottom")
    fig.suptitle(f"What each feature is worth, measured by refitting without it "
                 f"\u2014 all {len(cols)} features together reach {base:.3f}",
                 fontsize=15, color=TEXT, x=0.005, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, out, "lda_importance.png")

    print("\nconfusion, leave-one-well-out (rows true, columns predicted):")
    print(pd.crosstab(pd.Series(y, name="true"),
                      pd.Series(pred, name="predicted")).to_string())
    print(f"\nwrote lda_scores.png, lda_loadings.png, lda_weights_ranked.png,"
          f" lda_importance.png to {out}")


if __name__ == "__main__":
    main()
