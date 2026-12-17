"""
t0_condition_tests.py
=====================

Well-level statistics for t0 fingerprints (one row per well), using ALL wells
(Calu-3 and LLC).

Usage
-----
New feature tables (features + metadata [+ covariates] [+ manifest]):

    python t0_condition_tests.py \
        --features features_t0_per_well.csv \
        --meta     metadata_t0_per_well.csv \
        --covs     covariates_t0_per_well.csv \
        --manifest feature_manifest_t0.csv \
        --out      t0_stats_out

    # sensitivity analysis: adjust for one or more covariates
    python t0_condition_tests.py ... --adjust cov_logdens --out t0_stats_out_adj_dens

Legacy single table (`Well_Sample` = <cell>_<day>_W<n>_<condition>):

    python t0_condition_tests.py --csv measures_virus.csv

Other options: --nperm 10000 (permutations), --seed 0.

Model
-----
batch = imaging session = <cell line>_<replicate>  (LLC_D1, Calu3_D1, Calu3_D2).
Cell line is nested in batch (LLC was imaged in one session only), so the
LLC-vs-Calu-3 difference cannot be separated from that session's batch effect.
Calu-3 D2 vs D1 is a pure batch effect.

Per feature, OLS (ordinary least squares linear regression):

    y ~ condition + batch [+ adjust covariates]

Batch is a fixed effect: with 3 sessions a random-effect variance cannot be
estimated, so a mixed model at well level adds nothing. (A mixed model is
useful one level down, e.g. movie-level features with a random intercept per
well; see the notes in the thread.)

Transforms: features whose name contains "frac" or starts with "occ_" are
logit-transformed; legacy D_eff* / *duration* columns are log-transformed;
features already on a log scale (name contains "log") are left as they are and
their contrasts are reported as fold changes exp(difference), assuming natural
log.

Outputs (in --out)
------------------
covariate_diagnostics.csv  for every cov_* column: share of its variance
                           explained by condition + batch, and by batch alone.
                           A covariate mostly explained by condition is
                           collinear with it (VIF = 1 / (1 - R2)); adjusting for
                           it removes condition signal and inflates errors.
condition_anova.csv        per feature: condition F-test (parametric and
                           permutation p), partial eta^2, Holm and BH-FDR
                           adjusted p across features, batch F-test, covariate
                           slopes (if --adjust), and interaction tests
                           cond x batch and cond x cell (shared conditions).
contrasts_pooled.csv       all pairwise condition contrasts, estimate + 95% CI,
                           back-transformed effect, parametric / permutation p,
                           Holm and BH-FDR per contrast across features.
contrasts_by_cell.csv      the same per cell line (Calu-3: y ~ cond + day;
                           LLC: y ~ cond).
batch_effects.csv          session effects, labelled pure batch or
                           cell line + batch.
permanova.csv              whole-fingerprint test (z-scored features, Euclidean),
                           condition | batch [+ covariates].

Permutations use Freedman-Lane: residuals of the reduced model
(y ~ batch [+ covariates]) are shuffled within batch and added back to the
reduced-model fit. Without covariates this is the same as shuffling condition
labels within each session. With 2-3 wells per condition per session, treat
p-values as exploratory and look at effect sizes and consistency across
sessions.
"""

import argparse
import itertools
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

REF_COND = "Wuhan"
REF_BATCH = "Calu3_D1"
COND_MAP = {
    "Wuhan (ancestral)": "Wuhan",
    "Omicron BA.1": "OmicronBA1",
    "NL63 active": "NL63_active",
    "NL63 inactive": "NL63_inactive",
}
META_COLS = ["well_id", "cell", "day", "cond", "batch"]


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def load_legacy(path):
    d = pd.read_csv(path)
    parts = d["Well_Sample"].str.split("_", n=3, expand=True)
    d["well_id"] = parts[0] + "_" + parts[1] + "_" + parts[2]
    d["cell"], d["day"] = parts[0], parts[1]
    d["cond"] = parts[3].str.replace("-", "_", regex=False)
    d["batch"] = d["cell"] + "_" + d["day"]
    feats = [
        c for c in d.columns
        if c not in META_COLS + ["Well_Sample"]
        and np.issubdtype(d[c].dtype, np.number)
        and not (c.endswith("_lo") or c.endswith("_hi") or c.startswith("n_"))
    ]
    return d, feats


def load_tables(features, meta, covs=None, manifest=None):
    F = pd.read_csv(features)
    M = pd.read_csv(meta)
    feats = [c for c in F.columns if c != "well_id"]
    if manifest:
        man = pd.read_csv(manifest)
        keep = set(man.loc[man["verdict"] == "KEEP", "feature"])
        dropped = [f for f in feats if f not in keep]
        if dropped:
            print("not KEEP in manifest, skipped:", ", ".join(dropped))
        feats = [f for f in feats if f in keep]
    d = M.merge(F, on="well_id")
    if covs:
        Cv = pd.read_csv(covs)
        Cv = Cv[["well_id"] + [c for c in Cv.columns if c.startswith("cov_") and c not in d.columns]]
        d = d.merge(Cv, on="well_id")
    d["cell"] = d["cell_line"].str.replace("-", "", regex=False)
    d["day"] = d["replicate"]
    d["cond"] = d["condition"].map(COND_MAP).fillna(
        d["condition"].str.replace(r"[^A-Za-z0-9]+", "_", regex=True).str.strip("_")
    )
    d["batch"] = d["cell"] + "_" + d["day"]
    return d, feats


# --------------------------------------------------------------------------- #
# transforms
# --------------------------------------------------------------------------- #
def transform(name, x):
    x = np.asarray(x, dtype=float)
    if "frac" in name or name.startswith("occ_"):
        p = np.clip(x, 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p)), "logit"
    if name.startswith("D_eff") or "duration" in name:
        return np.log(x), "log"
    if "log" in name:
        return x, "already_log"
    return x, "none"


def effect(est, lo, hi, kind):
    if kind in ("log", "already_log"):
        return "fold_change", np.exp(est), np.exp(lo), np.exp(hi)
    if kind == "logit":
        return "odds_ratio", np.exp(est), np.exp(lo), np.exp(hi)
    return "difference", est, lo, hi


def feature_matrix(d, feats):
    Y, kinds = [], []
    for f in feats:
        y, k = transform(f, d[f])
        Y.append(y)
        kinds.append(k)
    return np.column_stack(Y), kinds


# --------------------------------------------------------------------------- #
# linear algebra helpers
# --------------------------------------------------------------------------- #
def order(values, ref):
    v = sorted(set(values))
    if ref in v:
        v.remove(ref)
        v = [ref] + v
    return v


def design(d, conds, batches, adjust, with_cond=True):
    """Intercept, treatment-coded condition (ref conds[0]), batch (ref batches[0]),
    centred covariates."""
    n = len(d)
    cols = [np.ones(n)]
    if with_cond:
        cols += [(d["cond"].to_numpy() == c).astype(float) for c in conds[1:]]
    cols += [(d["batch"].to_numpy() == b).astype(float) for b in batches[1:]]
    for c in adjust:
        x = d[c].to_numpy(float)
        cols.append(x - x.mean())
    return np.column_stack(cols)


class OLS:
    def __init__(self, X):
        self.X = X
        self.XtX_inv = np.linalg.pinv(X.T @ X)
        self.H = self.XtX_inv @ X.T
        self.df = X.shape[0] - np.linalg.matrix_rank(X)

    def fit(self, Y):
        B = self.H @ Y
        R = Y - self.X @ B
        return B, R, (R ** 2).sum(0)


def contrast_vectors(conds, n_params):
    vecs, names = [], []
    for a, b in itertools.combinations(conds, 2):
        v = np.zeros(n_params)
        if a != conds[0]:
            v[conds.index(a)] += 1
        if b != conds[0]:
            v[conds.index(b)] -= 1
        vecs.append(v)
        names.append(f"{a} - {b}")
    return vecs, names


def within_batch_perms(batch, nperm, rng):
    idx_by_b = [np.where(batch == b)[0] for b in np.unique(batch)]
    for _ in range(nperm):
        p = np.arange(len(batch))
        for idx in idx_by_b:
            p[idx] = rng.permutation(idx)
        yield p


# --------------------------------------------------------------------------- #
# analyses
# --------------------------------------------------------------------------- #
def covariate_diagnostics(d):
    rows = []
    for c in [c for c in d.columns if c.startswith("cov_")]:
        dd = d.dropna(subset=[c])
        if dd[c].nunique() < 2:
            continue
        r2_cb = smf.ols(f"{c} ~ C(cond) + C(batch)", dd).fit().rsquared
        r2_b = smf.ols(f"{c} ~ C(batch)", dd).fit().rsquared if dd.batch.nunique() > 1 else 0.0
        rows.append(dict(covariate=c, n_wells=len(dd), R2_cond_plus_batch=r2_cb, R2_batch_only=r2_b,
                         VIF_vs_cond_batch=1 / max(1 - r2_cb, 1e-9)))
    out = pd.DataFrame(rows)
    return out.sort_values("R2_cond_plus_batch", ascending=False) if len(out) else out


def contrasts(d, feats, adjust, nperm, rng, label):
    conds = order(d["cond"], REF_COND)
    batches = order(d["batch"], REF_BATCH)
    Y, kinds = feature_matrix(d, feats)
    full = OLS(design(d, conds, batches, adjust))
    red = OLS(design(d, conds, batches, adjust, with_cond=False))
    vecs, names = contrast_vectors(conds, full.X.shape[1])
    V = np.array(vecs)
    c_var = np.einsum("ij,jk,ik->i", V, full.XtX_inv, V)

    def tstats(Ymat):
        B, _, rss = full.fit(Ymat)
        return (V @ B) / np.sqrt(np.outer(c_var, rss / full.df)), B, rss

    t_obs, B, rss = tstats(Y)
    B0, R0, _ = red.fit(Y)
    fit0 = red.X @ B0
    exceed = np.zeros_like(t_obs)
    for p in within_batch_perms(d["batch"].to_numpy(), nperm, rng):
        tp, _, _ = tstats(fit0 + R0[p])
        exceed += np.abs(tp) >= np.abs(t_obs) - 1e-12
    p_perm = (exceed + 1) / (nperm + 1)

    tcrit = stats.t.ppf(0.975, full.df)
    rows = []
    for i, nm in enumerate(names):
        for j, f in enumerate(feats):
            est = V[i] @ B[:, j]
            se = np.sqrt(c_var[i] * rss[j] / full.df)
            lo, hi = est - tcrit * se, est + tcrit * se
            et, e, elo, ehi = effect(est, lo, hi, kinds[j])
            rows.append(dict(subset=label, contrast=nm, feature=f, transform=kinds[j],
                             estimate=est, ci_lo=lo, ci_hi=hi, effect_type=et, effect=e,
                             effect_lo=elo, effect_hi=ehi, t=t_obs[i, j], df_resid=full.df,
                             p=2 * stats.t.sf(abs(t_obs[i, j]), full.df), p_perm=p_perm[i, j]))
    out = pd.DataFrame(rows)
    for col in ["p_holm", "p_fdr", "p_perm_holm", "p_perm_fdr"]:
        out[col] = np.nan
    for _, g in out.groupby("contrast"):
        out.loc[g.index, "p_holm"] = multipletests(g["p"], method="holm")[1]
        out.loc[g.index, "p_fdr"] = multipletests(g["p"], method="fdr_bh")[1]
        out.loc[g.index, "p_perm_holm"] = multipletests(g["p_perm"], method="holm")[1]
        out.loc[g.index, "p_perm_fdr"] = multipletests(g["p_perm"], method="fdr_bh")[1]
    return out


def condition_anova(d, feats, adjust, nperm, rng):
    conds = order(d["cond"], REF_COND)
    batches = order(d["batch"], REF_BATCH)
    Y, kinds = feature_matrix(d, feats)
    full = OLS(design(d, conds, batches, adjust))
    red = OLS(design(d, conds, batches, adjust, with_cond=False))
    k = red.df - full.df

    def F(Ymat):
        _, _, r1 = full.fit(Ymat)
        _, _, r0 = red.fit(Ymat)
        return ((r0 - r1) / k) / (r1 / full.df)

    F_obs = F(Y)
    B0, R0, _ = red.fit(Y)
    fit0 = red.X @ B0
    exceed = np.zeros_like(F_obs)
    for p in within_batch_perms(d["batch"].to_numpy(), nperm, rng):
        exceed += F(fit0 + R0[p]) >= F_obs - 1e-12
    p_perm = (exceed + 1) / (nperm + 1)

    cells = d["cell"].unique()
    shared = set.intersection(*[set(d.loc[d.cell == c, "cond"]) for c in cells]) if len(cells) > 1 else set()
    cov_terms = "".join(f" + {c}" for c in adjust)
    rows = []
    for j, f in enumerate(feats):
        dd = d[["cond", "batch", "cell"] + list(adjust)].copy()
        dd["y"] = Y[:, j]
        m = smf.ols(f"y ~ C(cond) + C(batch){cov_terms}", dd).fit()
        a = anova_lm(m, typ=2)
        ss_c, ss_b, ss_r = a.loc["C(cond)", "sum_sq"], a.loc["C(batch)", "sum_sq"], a.loc["Residual", "sum_sq"]
        row = dict(feature=f, transform=kinds[j], F_cond=a.loc["C(cond)", "F"],
                   p_cond=a.loc["C(cond)", "PR(>F)"], p_cond_perm=p_perm[j],
                   partial_eta2_cond=ss_c / (ss_c + ss_r), F_batch=a.loc["C(batch)", "F"],
                   p_batch=a.loc["C(batch)", "PR(>F)"], partial_eta2_batch=ss_b / (ss_b + ss_r))
        for c in adjust:
            row[f"slope_{c}"] = m.params[c]
            row[f"p_{c}"] = m.pvalues[c]
        mi = smf.ols(f"y ~ C(cond) * C(batch){cov_terms}", dd).fit()
        row["p_int_cond_x_batch"] = anova_lm(m, mi)["Pr(>F)"].iloc[1]
        if len(shared) > 1:
            ds = dd[dd.cond.isin(shared)]
            ms0 = smf.ols(f"y ~ C(cond) + C(batch){cov_terms}", ds).fit()
            ms1 = smf.ols(f"y ~ C(cond) + C(batch) + C(cond):C(cell){cov_terms}", ds).fit()
            row["p_int_cond_x_cell"] = anova_lm(ms0, ms1)["Pr(>F)"].iloc[1]
        rows.append(row)
    out = pd.DataFrame(rows)
    out["p_cond_holm"] = multipletests(out["p_cond"], method="holm")[1]
    out["p_cond_fdr"] = multipletests(out["p_cond"], method="fdr_bh")[1]
    out["p_cond_perm_holm"] = multipletests(out["p_cond_perm"], method="holm")[1]
    out["p_cond_perm_fdr"] = multipletests(out["p_cond_perm"], method="fdr_bh")[1]
    return out


def batch_effects(d, feats, adjust):
    conds = order(d["cond"], REF_COND)
    cov_terms = "".join(f" + {c}" for c in adjust)
    ref_cell = REF_BATCH.split("_")[0]
    rows = []
    Y, kinds = feature_matrix(d, feats)
    for j, f in enumerate(feats):
        dd = d[["cond", "batch"] + list(adjust)].copy()
        dd["y"] = Y[:, j]
        m = smf.ols(f"y ~ C(cond, Treatment('{conds[0]}')) + C(batch, Treatment('{REF_BATCH}')){cov_terms}", dd).fit()
        ci = m.conf_int()
        for p in [p for p in m.params.index if "C(batch" in p]:
            b = p.split("[T.")[1].rstrip("]")
            et, e, elo, ehi = effect(m.params[p], ci.loc[p, 0], ci.loc[p, 1], kinds[j])
            rows.append(dict(feature=f, transform=kinds[j], comparison=f"{b} vs {REF_BATCH}",
                             interpretation="pure batch (same cell line)" if b.split("_")[0] == ref_cell
                             else "cell line + batch (inseparable)",
                             estimate=m.params[p], ci_lo=ci.loc[p, 0], ci_hi=ci.loc[p, 1],
                             effect_type=et, effect=e, effect_lo=elo, effect_hi=ehi, p=m.pvalues[p]))
    return pd.DataFrame(rows)


def permanova(d, feats, adjust, nperm, rng):
    conds = order(d["cond"], REF_COND)
    batches = order(d["batch"], REF_BATCH)
    Z, _ = feature_matrix(d, feats)
    Z = (Z - Z.mean(0)) / Z.std(0, ddof=1)
    full = OLS(design(d, conds, batches, adjust))
    red = OLS(design(d, conds, batches, adjust, with_cond=False))
    k = red.df - full.df

    def F(Zm):
        _, _, r1 = full.fit(Zm)
        _, _, r0 = red.fit(Zm)
        return ((r0.sum() - r1.sum()) / k) / (r1.sum() / full.df), (r0.sum() - r1.sum())

    F_obs, ss_cond = F(Z)
    B0, R0, _ = red.fit(Z)
    fit0 = red.X @ B0
    exceed = sum(F(fit0 + R0[p])[0] >= F_obs - 1e-12 for p in within_batch_perms(d["batch"].to_numpy(), nperm, rng))
    label = "condition | batch" + "".join(f" + {c}" for c in adjust)
    return pd.DataFrame([dict(test=label, pseudo_F=F_obs, R2_cond=ss_cond / ((Z - Z.mean(0)) ** 2).sum(),
                              n_features=len(feats), n_perm=nperm, p_perm=(exceed + 1) / (nperm + 1))])


# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", help="legacy single table with a Well_Sample column")
    ap.add_argument("--features")
    ap.add_argument("--meta")
    ap.add_argument("--covs")
    ap.add_argument("--manifest")
    ap.add_argument("--adjust", nargs="*", default=[], help="covariate columns to add to the model")
    ap.add_argument("--out", default="t0_stats_out")
    ap.add_argument("--nperm", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    if a.csv:
        d, feats = load_legacy(a.csv)
    elif a.features and a.meta:
        d, feats = load_tables(a.features, a.meta, a.covs, a.manifest)
    else:
        ap.error("give --csv, or --features and --meta")

    for c in a.adjust:
        if c not in d.columns:
            ap.error(f"covariate {c} not found (did you pass --covs?)")
    if a.adjust:
        n0 = len(d)
        d = d.dropna(subset=a.adjust).reset_index(drop=True)
        if len(d) < n0:
            print(f"dropped {n0 - len(d)} wells with missing {a.adjust}")

    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    print(f"{len(d)} wells, {len(feats)} features, adjust = {a.adjust or 'none'}")
    print(pd.crosstab(d["cond"], d["batch"]).to_string(), "\n")

    cd = covariate_diagnostics(d)
    if len(cd):
        cd.to_csv(os.path.join(a.out, "covariate_diagnostics.csv"), index=False)
    an = condition_anova(d, feats, a.adjust, a.nperm, rng)
    an.to_csv(os.path.join(a.out, "condition_anova.csv"), index=False)
    cp = contrasts(d, feats, a.adjust, a.nperm, rng, "all")
    cp.to_csv(os.path.join(a.out, "contrasts_pooled.csv"), index=False)
    bc = pd.concat([contrasts(d[d.cell == c].reset_index(drop=True), feats, a.adjust, a.nperm, rng, c)
                    for c in sorted(d.cell.unique())], ignore_index=True)
    bc.to_csv(os.path.join(a.out, "contrasts_by_cell.csv"), index=False)
    be = batch_effects(d, feats, a.adjust)
    be.to_csv(os.path.join(a.out, "batch_effects.csv"), index=False)
    pm = permanova(d, feats, a.adjust, a.nperm, rng)
    pm.to_csv(os.path.join(a.out, "permanova.csv"), index=False)

    pd.set_option("display.width", 220)
    fmt = lambda df: df.to_string(index=False, float_format=lambda x: f"{x:.3g}")
    if len(cd):
        print("== Covariates: how much is explained by condition + batch ==")
        print(fmt(cd), "\n")
    cols = ["feature", "partial_eta2_cond", "p_cond", "p_cond_perm", "p_cond_perm_fdr",
            "partial_eta2_batch", "p_batch"] + [c for c in an.columns if c.startswith("p_cov")] + \
           [c for c in an.columns if c.startswith("p_int")]
    print("== Condition effect per feature ==")
    print(fmt(an[cols]), "\n")
    print("== Pooled contrasts with permutation FDR < 0.05 ==")
    sig = cp[cp.p_perm_fdr < 0.05]
    print(fmt(sig[["contrast", "feature", "effect_type", "effect", "effect_lo", "effect_hi", "p_perm", "p_perm_fdr"]])
          if len(sig) else "none", "\n")
    print("== PERMANOVA ==")
    print(fmt(pm), "\n")
    print(f"tables written to {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
