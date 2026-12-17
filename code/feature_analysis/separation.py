"""Search every pair of features for the one that separates the conditions best.

    python separation.py features_t0_per_well.csv
    python separation.py features_t0_per_well.csv --classes 5

The metric is the between-condition variance divided by the within-condition
variance, with wells as the unit: a pair scores well when replicate wells of
one condition sit close together and different conditions sit far apart. That
is the one-way F ratio,

    F = [ SS_between / (k-1) ] / [ SS_within / (n-k) ]

and its square root is the plainer "separation ratio", how many within-condition
standard deviations apart the conditions are. Features are z-scored first so
neither one dominates through its units alone.

THREE RANKINGS, and the difference matters
------------------------------------------
`loo_accuracy` (the default, --rank accuracy) is the criterion that matches
what the question means: hold each well out, fit on the other 22, and see
whether the model puts it back in its own condition. A pair only scores if the
conditions occupy separate REGIONS of the plane.

`F` is the variance ratio exactly as stated. Beware of it on its own. Because
z-scoring fixes each feature's total variance, F for a pair is a strictly
increasing function of the two features' individual between-sums -- so ranking
pairs by it is identical to ranking single features and taking the top two. It
cannot reward two features that are mediocre alone but complementary, and it
cannot punish two that are strong but redundant. On this dataset its winner
(seg_logD_CI_mean + trk_straight_mean, F = 16.1) is the WORST of the three: the
two features order the conditions the same way, so the cloud is one stretched
diagonal and the conditions overlap along it. The accuracy winner has a much
lower F (9.7) and places 78% of wells correctly against that pair's 48%.

`F_best_combo` is between the two: the same ratio, but for the best linear
combination of the pair rather than for its own two axes (the largest
eigenvalue of W^-1 B, which is what LDA maximises). It sees complementarity,
but it still optimises a single direction, so it rewards pairs that separate
the conditions along one line even when more than one line is needed.

All three come with a permutation test that repeats the whole 300-pair search
on shuffled labels and keeps the best score each time. That is the number a
winner has to beat: searching 300 pairs and reporting the maximum is itself a
way to find structure in noise.

Writes out/separation.png and prints the ranked tables.
"""
import argparse
import itertools
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# The repo runs these with `python3 -I`, which drops the script's own folder
# from sys.path. Put it back, so `common` resolves -- and only it.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (FAINT, SEED, TEXT, add_common_args, legend_handles, load,
                    out_dir, save, style, well_scatter, zscore)

N_PERM = 2000


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p, classes=True)
    p.add_argument("--top", type=int, default=12, help="rows to print and plot")
    p.add_argument("--rank", choices=["accuracy", "F", "combo"], default="accuracy",
                   help="accuracy (default): leave-one-well-out, the criterion "
                        "that matches what 'separates the conditions' means. "
                        "F: between/within variance over the pair's own two "
                        "axes. combo: the same ratio for the best linear "
                        "combination of the two")
    p.add_argument("--permutations", type=int, default=N_PERM)
    return p.parse_args()


def scatter_matrices(Z, codes, k):
    """Between- and within-condition scatter, over all features at once.

    B and W are the usual sums of squares and cross-products: B from how far
    each condition's mean sits from the grand mean, weighted by how many wells
    it has, W from how far each well sits from its own condition's mean.
    Slicing a 2x2 block out of them is what makes the 300-pair search instant.
    """
    grand = Z.mean(0)
    B = np.zeros((Z.shape[1],) * 2)
    W = np.zeros_like(B)
    for c in range(k):
        g = Z[codes == c]
        d = g.mean(0) - grand
        B += len(g) * np.outer(d, d)
        r = g - g.mean(0)
        W += r.T @ r
    return B, W


def loo_accuracy(Z, codes, k, pairs, shrink=0.3):
    """Leave-one-well-out accuracy for every pair at once.

    This is the criterion that answers the question directly: hold a well out,
    fit on the rest, and see whether the model puts it back in its own
    condition. Unlike the variance ratios it is not fooled by two features that
    merely order the conditions the same way -- a pair only scores if the
    conditions occupy separate REGIONS of the plane, which is what "separates"
    is supposed to mean.

    Wells whose condition has a single member here would leave that class with
    no training example, so they are skipped; the same wells are skipped for
    every pair, so the comparison stays fair.
    """
    n = len(Z)
    counts = np.bincount(codes, minlength=k)
    rows = [i for i in range(n) if counts[codes[i]] >= 2]
    hits = np.zeros(len(pairs))
    for i in rows:
        tr = np.ones(n, bool)
        tr[i] = False
        Zt, ct = Z[tr], codes[tr]
        mus = np.array([Zt[ct == c].mean(0) for c in range(k)])
        R = Zt - mus[ct]
        S = R.T @ R / (len(Zt) - k)
        Ss = S[pairs[:, :, None], pairs[:, None, :]]
        tr2 = np.trace(Ss, axis1=1, axis2=2)[:, None, None]
        Si = np.linalg.inv((1 - shrink) * Ss + shrink * tr2 / 2 * np.eye(2))
        dif = Z[i][pairs][:, None, :] - mus[:, pairs].transpose(1, 0, 2)
        d = np.einsum("ckp,cpq,ckq->ck", dif, Si, dif)
        hits += d.argmin(1) == codes[i]
    return hits / len(rows)


def pair_scores(B, W, pairs, n, k):
    """Both rankings for every pair, from the two scatter matrices.

    F        -- the metric as asked: (trace B) / (trace W) over the pair's own
                two axes, scaled to an F ratio.
    F_combo  -- the same ratio for the best linear combination of the pair,
                i.e. the larger eigenvalue of W^-1 B. Sees the diagonal.
    """
    i, j = pairs[:, 0], pairs[:, 1]
    scale = (n - k) / (k - 1)
    trB = B[i, i] + B[j, j]
    trW = W[i, i] + W[j, j]
    F = scale * trB / trW

    Bs = B[pairs[:, :, None], pairs[:, None, :]]
    Ws = W[pairs[:, :, None], pairs[:, None, :]]
    Ws = Ws + 1e-9 * np.trace(Ws, axis1=1, axis2=2)[:, None, None] * np.eye(2)
    M = np.linalg.solve(Ws, Bs)
    tr = M[:, 0, 0] + M[:, 1, 1]
    det = M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1] * M[:, 1, 0]
    lam = (tr + np.sqrt(np.maximum(tr ** 2 - 4 * det, 0))) / 2
    return F, scale * lam


def pair_panel(ax, m, f, pair, title, legend=False):
    """The two features in their own units, one point per well, no projection."""
    V = f[list(pair)].values
    well_scatter(ax, m, V, 0, 1, pair[0], pair[1], s=110,
                 origin=False, equal=False)
    ax.xaxis.label.set_size(9)
    ax.yaxis.label.set_size(9)
    ax.set_title(title, fontsize=10, loc="left", color=TEXT)
    if legend:
        ax.legend(handles=legend_handles(m), frameon=False, fontsize=8,
                  labelcolor=TEXT, loc="best")


def main():
    a = parse_args()
    f, m = load(a.features, a.meta, a.classes)
    cols = list(f.columns)
    out = out_dir(a.out, len(cols))
    Z = zscore(f.values.astype(float))   # label-free, so no leak into the test
    classes = list(pd.unique(m.combo))
    codes = np.array([classes.index(v) for v in m.combo])
    n, k, p = len(codes), len(classes), len(cols)
    pairs = np.array(list(itertools.combinations(range(p), 2)))

    B, W = scatter_matrices(Z, codes, k)
    F, Fc = pair_scores(B, W, pairs, n, k)
    acc = loo_accuracy(Z, codes, k, pairs)

    # the null: repeat the entire 300-pair search on shuffled labels and keep
    # the best score each time, because searching 300 pairs and reporting the
    # winner is itself a way to find structure in noise
    rng = np.random.default_rng(SEED)
    maxF = np.empty(a.permutations)
    maxFc = np.empty(a.permutations)
    maxA = np.empty(a.permutations)
    for b in range(a.permutations):
        cp = rng.permutation(codes)
        Bp, Wp = scatter_matrices(Z, cp, k)
        fp, fcp = pair_scores(Bp, Wp, pairs, n, k)
        maxF[b], maxFc[b] = fp.max(), fcp.max()
        maxA[b] = loo_accuracy(Z, cp, k, pairs).max()

    tab = pd.DataFrame({
        "feature_1": [cols[i] for i in pairs[:, 0]],
        "feature_2": [cols[j] for j in pairs[:, 1]],
        "F": F, "separation_ratio": np.sqrt(F),
        "eta2": F * (k - 1) / (F * (k - 1) + (n - k)),
        "F_best_combo": Fc, "loo_accuracy": acc,
    })
    tab["p_vs_search"] = [(1 + (maxF >= v).sum()) / (1 + a.permutations) for v in F]
    tab["p_combo_vs_search"] = [(1 + (maxFc >= v).sum()) / (1 + a.permutations)
                                for v in Fc]
    tab["p_acc_vs_search"] = [(1 + (maxA >= v).sum()) / (1 + a.permutations)
                              for v in acc]

    sF = ((n - k) / (k - 1)) * np.diag(B) / np.diag(W)
    single = pd.Series(sF, index=cols).sort_values(ascending=False)

    byF = tab.sort_values("F", ascending=False).reset_index(drop=True)
    byC = tab.sort_values("F_best_combo", ascending=False).reset_index(drop=True)
    # accuracy over 23 wells takes few distinct values, so many pairs tie;
    # the combination ratio breaks the ties
    byA = tab.sort_values(["loo_accuracy", "F_best_combo"],
                          ascending=False).reset_index(drop=True)
    best = {"accuracy": byA, "F": byF, "combo": byC}[a.rank]

    print(f"{n} wells, {p} features, {k} conditions, {len(pairs)} pairs, "
          f"{a.permutations} permutations")
    print(f"chance level for eta2: {(k - 1) / (n - 1):.3f}\n")

    print("single features, by between/within F:")
    for name, v in single.head(5).items():
        print(f"  {v:7.2f}  ratio {np.sqrt(v):5.2f}   {name}")

    print(f"\ntop {a.top} pairs by leave-one-well-out accuracy "
          f"({'RANKED BY THIS' if a.rank == 'accuracy' else 'for reference'}):")
    print(byA.head(a.top)[["feature_1", "feature_2", "loo_accuracy", "F",
                           "F_best_combo", "p_acc_vs_search"]]
          .round(3).to_string(index=False))

    print(f"\ntop {a.top} pairs by F = between/within variance over the pair's "
          f"own two axes:")
    print(byF.head(a.top)[["feature_1", "feature_2", "F", "separation_ratio",
                           "eta2", "loo_accuracy", "p_vs_search"]]
          .round(3).to_string(index=False))

    print(f"\ntop {a.top} pairs by F of the best combination of the two:")
    print(byC.head(a.top)[["feature_1", "feature_2", "F_best_combo", "F",
                           "loo_accuracy", "p_combo_vs_search"]]
          .round(3).to_string(index=False))

    wA = (byA.feature_1[0], byA.feature_2[0])
    w1 = (byF.feature_1[0], byF.feature_2[0])
    w2 = (byC.feature_1[0], byC.feature_2[0])
    print(f"\nbest pair by accuracy        : {wA[0]} + {wA[1]}")
    print(f"   leave-one-well-out {byA.loo_accuracy[0]:.3f}, "
          f"p = {byA.p_acc_vs_search[0]:.4f}, F {byA.F[0]:.2f}, "
          f"combination F {byA.F_best_combo[0]:.2f}")
    print(f"best pair by between/within F: {w1[0]} + {w1[1]}")
    print(f"   F {byF.F[0]:.2f}, separation ratio {byF.separation_ratio[0]:.2f}, "
          f"eta2 {byF.eta2[0]:.3f}, but accuracy only {byF.loo_accuracy[0]:.3f}")
    print(f"   (always the top two single features: "
          f"{single.index[0]}, {single.index[1]} -- see the note at the top)")
    print(f"best pair by combination F   : {w2[0]} + {w2[1]}")
    print(f"   combination F {byC.F_best_combo[0]:.2f}, "
          f"accuracy {byC.loo_accuracy[0]:.3f}")

    fig = plt.figure(figsize=(14.5, 11.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.3], hspace=0.22, wspace=0.2)

    wB = (best.feature_1[0], best.feature_2[0])
    pair_panel(fig.add_subplot(gs[0, 0]), m, f, wB,
               f"Best pair by {a.rank}: {best.loo_accuracy[0]:.0%} of wells placed "
               f"correctly when held out (F = {best.F[0]:.1f})", legend=True)

    ax = fig.add_subplot(gs[1, :])
    top = best.head(a.top).iloc[::-1]
    lab = [f"{r.feature_1}\n+ {r.feature_2}" for r in top.itertuples()]
    bar = {"accuracy": top.loo_accuracy, "F": top.separation_ratio,
           "combo": top.F_best_combo}[a.rank]
    cut = {"accuracy": np.percentile(maxA, 95),
           "F": np.sqrt(np.percentile(maxF, 95)),
           "combo": np.percentile(maxFc, 95)}[a.rank]
    ax.barh(range(len(top)), bar, color="#257de0", edgecolor="black", lw=0.5)
    ax.axvline(cut, color="#f47230", lw=1.5, ls=(0, (4, 3)))
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(lab, fontsize=8)
    ax.set_ylim(-0.7, len(top) - 0.2)
    ax.set_xlabel({"accuracy": "leave-one-well-out accuracy",
                   "F": "separation ratio  \u221aF  (between-condition SD / "
                        "within-condition SD)",
                   "combo": "F of the best combination of the two"}[a.rank],
                  color=TEXT, fontsize=9)
    ax.annotate("95th percentile of the same\nsearch on shuffled labels",
                (cut, len(top) - 0.35),
                fontsize=7.5, color="#f47230", ha="center", va="bottom")
    style(ax)

    ax = fig.add_subplot(gs[0, 1])
    nullv = {"accuracy": maxA, "F": maxF, "combo": maxFc}[a.rank]
    obs = {"accuracy": best.loo_accuracy[0], "F": byF.F[0],
           "combo": byC.F_best_combo[0]}[a.rank]
    pv = {"accuracy": best.p_acc_vs_search[0], "F": byF.p_vs_search[0],
          "combo": byC.p_combo_vs_search[0]}[a.rank]
    ax.hist(nullv, bins=40, color=FAINT, edgecolor="white", lw=0.5,
            label=f"best of {len(pairs)} pairs, {a.permutations} shuffles")
    ax.axvline(obs, color="#f47230", lw=2, label=f"real labels ({obs:.3g})")
    ax.set_xlabel(f"best {a.rank} found in a search over all {len(pairs)} pairs",
                  color=TEXT, fontsize=9)
    ax.set_ylabel("shuffles", color=TEXT)
    ax.set_title(f"the search itself finds this much in noise \u2014 "
                 f"p = {pv:.4f}", fontsize=10, loc="left", color=TEXT)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    style(ax)

    save(fig, out, "separation.png",
         f"Best feature pair, ranked by {a.rank} — {k} conditions, "
         f"{n} wells, {len(pairs)} pairs searched", title_size=12.5)
    print(f"\nwrote separation.png to {out}")


if __name__ == "__main__":
    main()
