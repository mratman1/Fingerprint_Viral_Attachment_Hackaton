"""
plot_t0_results.py
==================

Summary figures for the t0 condition analysis. Place next to
t0_condition_tests.py (it reuses its loaders and transforms).

    python plot_t0_results.py \
        --features features_t0_per_well.csv --meta metadata_t0_per_well.csv \
        --results  unadjusted/                       # condition_anova.csv, contrasts_pooled.csv
        [--lmm-contrasts movie_lmm_out/lmm_contrasts.csv]           # movie-level LMM, unadjusted
        [--density-contrasts movie_lmm_density/contrasts_density_corrected.csv]
        --out figures

Figures
-------
fig1_effect_heatmap.png     standardized effect (difference / residual SD) for every
                            feature x pairwise contrast; dot = permutation FDR < 0.05
fig2_condition_vs_batch.png partial eta^2 of condition vs imaging session per feature
fig3_wells_key_features.png per-well values of six key features (colour = virus,
                            hollow = NL63 inactive, shape = imaging session)
fig4_pca.png                PCA of the 25-feature fingerprint after removing session
                            effects, with the features that load most on PC1 / PC2
fig5_forest_density.png     fold changes (movie-level LMM) before and after the
                            within-well density correction (needs the two optional files)
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t0_condition_tests import load_tables, transform, order, design, OLS, REF_COND, REF_BATCH  # noqa: E402

# ---- style (reference palette: categorical slots 1-3, blue<->red diverging) ----
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
VIRUS_COLOR = {"Wuhan": BLUE, "OmicronBA1": ORANGE, "NL63_active": AQUA, "NL63_inactive": AQUA}
HOLLOW = {"NL63_inactive"}
COND_ORDER = ["Wuhan", "OmicronBA1", "NL63_active", "NL63_inactive"]
COND_LABEL = {"Wuhan": "Wuhan", "OmicronBA1": "Omicron BA.1", "NL63_active": "NL63 active",
              "NL63_inactive": "NL63 inactive"}
BATCH_MARKER = {"Calu3_D1": "o", "Calu3_D2": "s", "LLC_D1": "^"}
BATCH_LABEL = {"Calu3_D1": "Calu-3 D1", "Calu3_D2": "Calu-3 D2", "LLC_D1": "LLC D1"}
DIVERGING = LinearSegmentedColormap.from_list(
    "bluered", ["#0f4a96", "#338ced", "#9dc8f7", "#efefef", "#f5a3a3", "#ec4647", "#a32526"])
BLOCK_ORDER = ["seg", "run", "trk", "rgT"]

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 200,
})


def contrast_label(c):
    a, b = [s.strip() for s in c.split(" - ")]
    return f"{COND_LABEL.get(a, a)} vs {COND_LABEL.get(b, b)}"


def feature_order(feats):
    return sorted(feats, key=lambda f: (BLOCK_ORDER.index(f.split("_")[0]) if f.split("_")[0] in BLOCK_ORDER else 9,
                                        feats.index(f)))


def residual_sd(d, feats):
    conds, batches = order(d.cond, REF_COND), order(d.batch, REF_BATCH)
    m = OLS(design(d, conds, batches, []))
    out = {}
    for f in feats:
        y, _ = transform(f, d[f])
        _, _, rss = m.fit(y[:, None])
        out[f] = float(np.sqrt(rss[0] / m.df))
    return out


# --------------------------------------------------------------------------- #
def fig_heatmap(cp, sd, feats, out):
    contrasts = list(dict.fromkeys(cp.contrast))
    M = np.full((len(feats), len(contrasts)), np.nan)
    S = np.zeros_like(M, dtype=bool)
    for i, f in enumerate(feats):
        for j, c in enumerate(contrasts):
            r = cp[(cp.feature == f) & (cp.contrast == c)]
            if len(r):
                M[i, j] = r.estimate.iloc[0] / sd[f]
                S[i, j] = r.p_perm_fdr.iloc[0] < 0.05
    lim = 3.0
    fig, ax = plt.subplots(figsize=(7.2, 9.0))
    im = ax.imshow(np.clip(M, -lim, lim), cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    yy, xx = np.where(S)
    ax.scatter(xx, yy, s=14, c=INK, marker="o", linewidths=0)
    ax.set_xticks(range(len(contrasts)))
    ax.set_xticklabels([contrast_label(c).replace(" vs ", "\nvs\n") for c in contrasts], fontsize=7.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels(feats, fontsize=8)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(contrasts)), minor=True)
    ax.set_yticks(np.arange(-.5, len(feats)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    # block separators
    blocks = [f.split("_")[0] for f in feats]
    for i in range(1, len(feats)):
        if blocks[i] != blocks[i - 1]:
            ax.axhline(i - 0.5, color=INK2, linewidth=1)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.035, pad=0.03, aspect=35)
    cb.set_label("standardized effect (first minus second condition, in residual SDs)", color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK2, length=0)
    fig.text(0.02, 0.995, "Which features separate which conditions", fontsize=11, fontweight="bold",
             va="top")
    fig.text(0.02, 0.975, "Well-level OLS, y ~ condition + session. Dot = permutation FDR < 0.05. "
             "Red = first condition higher.", color=INK2, va="top", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(os.path.join(out, "fig1_effect_heatmap.png"))
    plt.close(fig)


def fig_eta(an, feats, out):
    a = an.set_index("feature").loc[feats[::-1]]
    y = np.arange(len(a))
    fig, ax = plt.subplots(figsize=(6.4, 7.6))
    for yi, (c, b) in zip(y, zip(a.partial_eta2_cond, a.partial_eta2_batch)):
        ax.plot([c, b], [yi, yi], color=GRID, linewidth=2, zorder=1)
    ax.scatter(a.partial_eta2_cond, y, s=46, color=BLUE, edgecolor="white", linewidth=1, zorder=3,
               label="condition")
    ax.scatter(a.partial_eta2_batch, y, s=46, color=ORANGE, edgecolor="white", linewidth=1, zorder=3,
               label="imaging session")
    sig = a.p_cond_perm_fdr < 0.05
    ax.set_yticks(y)
    ax.set_yticklabels(a.index, fontsize=8)
    for t, s in zip(ax.get_yticklabels(), sig):
        t.set_color(INK if s else INK2)
        t.set_fontweight("bold" if s else "normal")
    ax.set_xlim(0, 1)
    ax.set_xlabel("partial η² (share of the remaining between-well variance explained)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.set_title("Condition vs imaging session, per feature")
    fig.text(0.02, 0.005, "Bold = condition effect at permutation FDR < 0.05.", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(os.path.join(out, "fig2_condition_vs_batch.png"))
    plt.close(fig)


def scatter_wells(ax, x, y, conds, batches):
    for xi, yi, c, b in zip(x, y, conds, batches):
        col = VIRUS_COLOR.get(c, INK2)
        ax.scatter(xi, yi, s=44, marker=BATCH_MARKER.get(b, "o"),
                   facecolor="white" if c in HOLLOW else col, edgecolor=col if c in HOLLOW else "white",
                   linewidth=1.4 if c in HOLLOW else 1, zorder=3)


def batch_legend_handles():
    return [Line2D([], [], marker=m, linestyle="", markersize=7, markerfacecolor=INK2, markeredgecolor="white",
                   label=BATCH_LABEL[b]) for b, m in BATCH_MARKER.items()]


def virus_legend_handles():
    return [Line2D([], [], marker="o", linestyle="", markersize=7,
                   markerfacecolor="white" if c in HOLLOW else VIRUS_COLOR[c],
                   markeredgecolor=VIRUS_COLOR[c] if c in HOLLOW else "white",
                   markeredgewidth=1.4 if c in HOLLOW else 1.0,
                   label=COND_LABEL[c]) for c in COND_ORDER]


def fig_wells(d, key, an, out):
    conds = [c for c in COND_ORDER if c in set(d.cond)]
    off = {"Calu3_D1": -0.18, "Calu3_D2": 0.0, "LLC_D1": 0.18}
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.2))
    for ax, f in zip(axes.flat, key):
        y, kind = transform(f, d[f])
        x = np.array([conds.index(c) for c in d.cond]) + np.array([off.get(b, 0) for b in d.batch])
        scatter_wells(ax, x, y, d.cond, d.batch)
        for i, c in enumerate(conds):
            m = y[d.cond.to_numpy() == c].mean()
            ax.plot([i - 0.3, i + 0.3], [m, m], color=INK, linewidth=1.5, zorder=2)
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels([COND_LABEL[c].replace(" ", "\n", 1) for c in conds], fontsize=8)
        ax.tick_params(axis="x", length=0)
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        r = an.set_index("feature").loc[f]
        ax.set_title(f, fontsize=9, pad=16)
        ax.text(0.0, 1.02, f"condition FDR = {r.p_cond_perm_fdr:.1g}, partial η² = {r.partial_eta2_cond:.2f}",
                transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom", ha="left")
        if kind == "logit":
            ax.set_ylabel("logit")
    fig.legend(handles=virus_legend_handles() + batch_legend_handles(), loc="lower center", ncol=7,
               frameon=False, fontsize=8)
    fig.suptitle("Per-well values of key features (bar = condition mean)", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(os.path.join(out, "fig3_wells_key_features.png"))
    plt.close(fig)


def fig_pca(d, feats, out):
    conds, batches = order(d.cond, REF_COND), order(d.batch, REF_BATCH)
    Z = np.column_stack([transform(f, d[f])[0] for f in feats])
    Z = (Z - Z.mean(0)) / Z.std(0, ddof=1)
    X = design(d, conds, batches, [])
    B, _, _ = OLS(X).fit(Z)
    nb = len(batches) - 1
    Zc = Z - X[:, -nb:] @ B[-nb:]          # remove session effects, keep condition
    Zc = Zc - Zc.mean(0)
    U, s, Vt = np.linalg.svd(Zc, full_matrices=False)
    pcs = U * s
    ev = s ** 2 / (s ** 2).sum()
    fig = plt.figure(figsize=(10.4, 5.0))
    ax = fig.add_axes([0.06, 0.16, 0.48, 0.72])
    scatter_wells(ax, pcs[:, 0], pcs[:, 1], d.cond, d.batch)
    groups = {"Wuhan": ["Wuhan"], "Omicron BA.1": ["OmicronBA1"],
              "NL63 (active + inactive)": ["NL63_active", "NL63_inactive"]}
    for lab, cs in groups.items():
        m = d.cond.isin(cs).to_numpy()
        if m.any():
            ax.text(pcs[m, 0].mean(), pcs[m, 1].mean() + 0.45, lab, fontsize=8, color=INK,
                    ha="center", va="bottom", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=4)
    ax.axhline(0, color=GRID, linewidth=0.8, zorder=0)
    ax.axvline(0, color=GRID, linewidth=0.8, zorder=0)
    ax.set_xlabel(f"PC1 ({ev[0]:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({ev[1]:.0%} of variance)")
    ax.set_title("Fingerprint PCA, session effects removed")
    ax.legend(handles=virus_legend_handles() + batch_legend_handles(), loc="upper center",
              bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False, fontsize=7.5)
    for k, pos in enumerate([[0.66, 0.56, 0.32, 0.32], [0.66, 0.12, 0.32, 0.32]]):
        a2 = fig.add_axes(pos)
        load = pd.Series(Vt[k], index=feats)
        top = load.reindex(load.abs().sort_values(ascending=False).index[:7])[::-1]
        a2.barh(range(len(top)), top.values, height=0.6, color=[BLUE if v > 0 else ORANGE for v in top.values])
        a2.set_yticks(range(len(top)))
        a2.set_yticklabels(top.index, fontsize=7)
        a2.axvline(0, color=AXIS, linewidth=0.8)
        a2.tick_params(axis="y", length=0)
        a2.tick_params(axis="x", labelsize=7)
        a2.set_title(f"Top PC{k + 1} loadings", fontsize=9)
    fig.savefig(os.path.join(out, "fig4_pca.png"))
    plt.close(fig)
    return ev


def fig_forest(lmm, dens, out):
    feats = ["seg_logD_CI_mean", "seg_logD_free_med", "seg_logRg_free_mean",
             "run_logdur_CI_med", "run_logdur_free_mean", "trk_logdur_mean"]
    contrasts = ["Wuhan - NL63_active", "Wuhan - OmicronBA1", "NL63_active - OmicronBA1"]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 4.6), sharey=True)
    y = np.arange(len(feats))[::-1]
    for ax, c in zip(axes, contrasts):
        for yi, f in zip(y, feats):
            u = lmm[(lmm.feature == f) & (lmm.contrast == c)].iloc[0]
            v = dens[(dens.feature == f) & (dens.contrast == c)].iloc[0]
            ax.plot(np.exp([u.ci_lo, u.ci_hi]), [yi + 0.14] * 2, color=BLUE, linewidth=2)
            ax.scatter(np.exp(u.estimate), yi + 0.14, s=40, color=BLUE, edgecolor="white", linewidth=1, zorder=3)
            ax.plot(np.exp([v.ci_lo_corrected, v.ci_hi_corrected]), [yi - 0.14] * 2, color=ORANGE, linewidth=2)
            ax.scatter(np.exp(v.estimate_corrected), yi - 0.14, s=40, color=ORANGE, edgecolor="white",
                       linewidth=1, zorder=3)
        ax.axvline(1, color=AXIS, linewidth=1, zorder=0)
        ax.set_xscale("log")
        ax.set_xticks([0.4, 0.6, 0.8, 1, 1.25, 1.6])
        ax.set_xticklabels(["0.4", "0.6", "0.8", "1", "1.25", "1.6"])
        ax.minorticks_off()
        ax.set_xlim(0.3, 1.9)
        ax.xaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_title(contrast_label(c), fontsize=9)
        ax.set_xlabel("fold change (first / second)")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(feats, fontsize=8)
    handles = [Line2D([], [], color=BLUE, marker="o", markeredgecolor="white", label="movie LMM"),
               Line2D([], [], color=ORANGE, marker="o", markeredgecolor="white",
                      label="movie LMM, density-corrected")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.suptitle("Key effects before and after the within-well density correction (95% CI)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(os.path.join(out, "fig5_forest_density.png"))
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--results", required=True, help="folder with condition_anova.csv and contrasts_pooled.csv")
    ap.add_argument("--lmm-contrasts")
    ap.add_argument("--density-contrasts")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    d, feats = load_tables(a.features, a.meta)
    an = pd.read_csv(os.path.join(a.results, "condition_anova.csv"))
    cp = pd.read_csv(os.path.join(a.results, "contrasts_pooled.csv"))
    feats = feature_order([f for f in feats if f in set(an.feature)])

    fig_heatmap(cp, residual_sd(d, feats), feats, a.out)
    fig_eta(an, feats, a.out)
    key = ["seg_logD_CI_mean", "run_logdur_CI_med", "trk_logdur_mean",
           "seg_logD_free_med", "seg_alpha_free_mean", "trk_straight_mean"]
    fig_wells(d, [k for k in key if k in feats], an, a.out)
    ev = fig_pca(d, feats, a.out)
    print(f"PCA variance explained: PC1 {ev[0]:.2f}, PC2 {ev[1]:.2f}")
    if a.lmm_contrasts and a.density_contrasts:
        fig_forest(pd.read_csv(a.lmm_contrasts), pd.read_csv(a.density_contrasts), a.out)
    print(f"figures written to {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
