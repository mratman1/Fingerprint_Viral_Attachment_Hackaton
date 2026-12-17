"""Does the data fall into 5 clusters, and which representation shows it best?

    python clustering.py ../../results/t0/features_t0_per_well.csv

Five conditions once the two NL63 arms are merged (the inactivation treatment
is undocumented, and the two arms behave alike). So: run k-means with k=5 in each representation
WITHOUT showing it the labels, then ask how well the clusters it finds line up
with the real conditions.

    ARI   adjusted Rand index: agreement between the two partitions, corrected
          so that chance scores 0. 1 is a perfect match.
    NMI   normalised mutual information, 0 to 1. Less punishing than ARI when
          one true group is split in two.
    sil   silhouette of the TRUE labels in that space: how much closer a well
          sits to its own condition than to the nearest other one. -1 to 1.
    CH    Calinski-Harabasz, the between-over-within variance ratio of the true
          labels in that space. Bigger is more separated; scale-free it is not,
          so compare it only between rows here.

THE CATCH, AND WHAT IS DONE ABOUT IT
------------------------------------
LDA is built from the labels, so scoring its space on how well it recovers them
is circular, and it will win by construction. The row that matters is
"LDA 2D (out-of-fold)": every well is projected by a model fitted on the other
22 wells only, so no well helped build the axes it is scored on. The in-sample
row is printed beside it to show the size of the lie -- it is not evidence.

PCA and the feature pair never see the labels at all, so their rows need no
such treatment.

Writes out/<n>_features/clustering.png and prints the table.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score,
                             calinski_harabasz_score,
                             normalized_mutual_info_score, silhouette_score)

# The repo runs these with `python3 -I`, which drops the script's own folder
# from sys.path. Put it back, so `common` resolves -- and only it.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (FAINT, MARKER, SEED, TEXT, TEXT_2, VIRUS, add_common_args,
                    lda_model, legend_handles, load, out_dir, save, virus_of,
                    zscore)

K = 5
N_PERM = 2000


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument("--pair", nargs=2, default=None,
                   help="the two features to compare against; default: the pair "
                        "separation.py picks")
    return p.parse_args()


def lda_fit(Z, y):
    return lda_model().fit(Z, y)


def lda_out_of_fold(X, y, n_axes=2):
    """Project every well with a model that never saw it.

    Each fold's discriminant axes are only defined up to sign, so they are
    flipped to agree with a reference fit on all the wells before the held-out
    well is projected. Sign is all that is corrected; if an axis genuinely
    rotates between folds, that instability is real and stays in the picture.
    """
    ref = lda_fit(X, y).named_steps["lineardiscriminantanalysis"].scalings_
    out = np.zeros((len(X), n_axes))
    for t in range(len(X)):
        tr = np.ones(len(X), bool)
        tr[t] = False
        fit = lda_fit(X[tr], y[tr])
        sc = fit.named_steps["lineardiscriminantanalysis"].scalings_
        z = fit.transform(X[t][None, :])[0, :n_axes]
        for j in range(n_axes):
            if np.dot(sc[:, j], ref[:, j]) < 0:
                z[j] = -z[j]
        out[t] = z
    return out


def score(E, y, rng):
    """k-means with k=5, label-blind, then compare with the truth."""
    lab = KMeans(K, n_init=50, random_state=SEED).fit_predict(E)
    ari = adjusted_rand_score(y, lab)
    nmi = normalized_mutual_info_score(y, lab)
    # NMI is NOT chance-corrected: on 23 wells split at random into these 5
    # class sizes it already reads 0.29 on average and 0.41 at the 95th
    # percentile.  AMI is the same quantity with that baseline removed, so it
    # is the one to compare across spaces; NMI is kept only for continuity.
    ami = adjusted_mutual_info_score(y, lab)
    null = np.array([adjusted_rand_score(rng.permutation(y), lab)
                     for _ in range(N_PERM)])
    return {
        "ARI": ari, "AMI": ami, "NMI": nmi,
        "p_ARI": (1 + (null >= ari).sum()) / (1 + N_PERM),
        "sil": silhouette_score(E, y), "CH": calinski_harabasz_score(E, y),
        "n_clusters_found": len(set(lab)),
    }, lab, np.percentile(null, 95)


def main():
    a = parse_args()
    f, m = load(a.features, a.meta, classes="5")
    cols = list(f.columns)
    Z = zscore(f.values.astype(float))
    y = m.combo.to_numpy(dtype=object)
    out = out_dir(a.out, len(cols))

    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    pcs = U * S
    pair = a.pair or ["seg_logD_CI_mean", "rgT_logRg_T5_var"]
    missing = [c for c in pair if c not in cols]
    if missing:
        raise SystemExit(f"pair not in this table: {missing}")
    pz = Z[:, [cols.index(c) for c in pair]]

    spaces = [
        (f"all {len(cols)} features", Z, False),
        ("PCA 2D (PC1-2)", pcs[:, :2], True),
        ("PCA 3D (PC1-3)", pcs[:, :3], False),
        ("LDA 2D (out-of-fold)", lda_out_of_fold(Z, y), True),
        ("LDA 2D (in-sample, circular)", lda_fit(Z, y).transform(Z)[:, :2], False),
        (f"pair: {pair[0]}\n      + {pair[1]}", pz, True),
    ]

    rng = np.random.default_rng(SEED)
    rows, panels = [], []
    for name, E, show in spaces:
        sc, lab, cut = score(E, y, rng)
        rows.append({"space": name.replace("\n      ", " "), "dims": E.shape[1], **sc})
        if show:
            panels.append((name, E, lab, sc))

    r = pd.DataFrame(rows)
    print(f"{len(m)} wells, {len(cols)} features, {len(set(y))} conditions, "
          f"k-means k={K}, {N_PERM} label shuffles\n")
    show = r.copy()
    show["p_ARI"] = [f"<{1/(1+N_PERM):.4f}" if v <= 1/(1+N_PERM)
                     else f"{v:.4f}" for v in r.p_ARI]
    print(show.round(3).to_string(index=False))
    print("\nARI of 1.0 would mean the 5 clusters are exactly the 5 conditions.")

    fig = plt.figure(figsize=(16, 8.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.95], hspace=0.2, wspace=0.18)

    for k, (name, E, lab, sc) in enumerate(panels):
        ax = fig.add_subplot(gs[0, k])
        for cl in range(K):
            P = E[lab == cl][:, :2]
            if len(P) >= 3:
                h = ConvexHull(P)
                ax.fill(P[h.vertices, 0], P[h.vertices, 1], facecolor=FAINT,
                        edgecolor=TEXT_2, lw=1, alpha=0.45, zorder=1)
            elif len(P) == 2:
                ax.plot(P[:, 0], P[:, 1], color=TEXT_2, lw=1, zorder=1)
        for i in range(len(E)):
            c = VIRUS[virus_of(m.combo.iloc[i])]
            ax.scatter(E[i, 0], E[i, 1], marker=MARKER[m.cell_line.iloc[i]], s=110,
                       facecolor=c, edgecolor=c, linewidth=1.8, zorder=3)
        ax.set_title(f"{name}\nARI {sc['ARI']:.2f}   NMI {sc['NMI']:.2f}   "
                     f"silhouette {sc['sil']:.2f}", fontsize=11, loc="left",
                     color=TEXT)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(FAINT)
    fig.axes[0].legend(handles=legend_handles(m, inactivated=False, cluster_line=True), frameon=False,
                       fontsize=8.5, labelcolor=TEXT, loc="best")

    ax = fig.add_subplot(gs[1, :])
    o = r.sort_values("ARI")
    yy = np.arange(len(o))
    ax.barh(yy - 0.19, o.ARI, height=0.36, color="#257de0", label="ARI")
    ax.barh(yy + 0.19, o.NMI, height=0.36, color="#9ec9f5", label="NMI")
    for i, (v, p) in enumerate(zip(o.ARI, o.p_ARI)):
        ptxt = "p<0.001" if p < 0.001 else f"p={p:.3f}"
        ax.text(max(v, 0) + 0.012, yy[i] - 0.19, f"{v:.2f}  {ptxt}",
                va="center", fontsize=9.5, color=TEXT)
    ax.set_yticks(yy)
    ax.set_yticklabels(o.space, fontsize=11)
    ax.set_xlabel("agreement between the 5 label-blind clusters and the 5 real "
                  "conditions", color=TEXT, fontsize=12)
    ax.set_xlim(min(0, o.ARI.min()) - 0.02, 1.0)
    ax.legend(frameon=False, fontsize=10, labelcolor=TEXT, loc="lower right")
    ax.tick_params(colors="black", labelcolor=TEXT, labelsize=10)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(FAINT)

    save(fig, out, "clustering.png",
         f"Do the wells fall into {K} clusters on their own? "
         f"k-means k={K}, never shown the labels", title_size=14)
    print(f"\nwrote clustering.png to {out}")


if __name__ == "__main__":
    main()
