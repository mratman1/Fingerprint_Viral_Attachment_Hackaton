"""
Which of make_features.py's candidate observables are actually measurable?

    python3 -I select_features.py <dataset_root> [--window=t0] [--splits=20]

Writes  ../../results/<window>/feature_manifest_<window>.csv  -- one row per
candidate, every diagnostic that went into the decision -- and prints a ready-to-paste
KEEP tuple for make_features.py.

-------------------------------------------------------------------------------
THE RULE: SELECTION IS CONDITION-BLIND
-------------------------------------------------------------------------------
Not one of the tests below looks at which virus is in the well.  They ask only
"is this number a measurement?", never "does it separate the conditions".

That is deliberate.  If features were chosen because they separate conditions
and the same 23 wells were then used to ask whether conditions separate, the
answer would be guaranteed by the selection, and with no held-out wells there
is no way to pay that back.  Condition-aware analysis belongs downstream, in
test_signal.py, run on the CSV this produces.

-------------------------------------------------------------------------------
THE TESTS
-------------------------------------------------------------------------------
Each well holds 9-18 movies (fields of view).  The movie is the unit that makes
the first two tests possible, and it is why make_features.py produces no
movie-level feature: the movie level is spent on quality control.

1a  SPLIT-HALF BY MOVIE.  Split each well's movies in two, compute the feature
    on each half, and correlate the two halves across the 23 wells (Spearman).
    Repeated --splits times; the MEDIAN is reported, because a single split can
    hand a pure-noise feature a high correlation by luck and 93 candidates give
    luck plenty of chances.  This is the direct noise floor: a feature that
    cannot agree with itself on the same well cannot be read at all.
    Splitting MOVIES rather than tracks is the harder and more honest test --
    it includes field-to-field variation, which is variation anyone re-running
    the experiment would face.

1b  MOVIE-RESAMPLING RELIABILITY.  Compute each feature per movie, then split
    its variance into between-well and within-well parts:

        rel = (var_between_wells - mean_within_well_var / n_movies)
              / var_between_wells

    i.e. the share of the observed spread between wells that is NOT movie
    sampling noise.  A feature pooled over 100 000 segments looks precise, but
    if its value swings between the 10 fields of view, the honest n is 10.
    1a measures the same thing empirically and 1b parametrically; a feature
    should pass both.

1c  LEVEL CONSISTENCY.  Compute every feature twice: pooling all segments of
    the well (a virion with 8 segments counts 8 times), and averaging within
    each track first (every virion counts once).  Correlate the two rankings
    across wells.  Weighting is an arbitrary choice; a feature that changes
    its ranking of the wells when you change it is reporting the choice.

2   INSTRUMENT.  Spearman against the frame interval, computed WITHIN each
    cell line x replicate group and required to agree in sign across groups.
    Pooling would read the cell-line difference instead, and a group whose
    frame-interval spread is under 5% is skipped as uninformative rather than
    scored.  Exposure is constant at 20 ms in every Calu-3 well, so it is
    reported once and not tested per feature.

3   REDUNDANCY.  Greedy: walk the survivors most-reliable-first and drop any
    whose |Spearman| with an already-kept feature exceeds the threshold.  The
    partner is recorded, so nothing is lost silently.

4   THRESHOLD STABILITY.  Tests 1-3 need five cut values, and those are
    conventions.  The whole selection is therefore re-run over a grid around
    them (STAB_GRID below, 243 settings) and each feature is scored by the
    fraction of settings that keep it.  This is a REPORTED COLUMN, not a
    filter: a feature at 1.00 survives every reasonable reading of the rules,
    while a low score says its membership was decided by where a cut was put.
    Near-duplicate pairs typically score ~0.33 each, because which one the
    greedy keeps turns on a third-decimal difference in rel_split.

ANNOTATION, NOT A TEST: rho_density, the within-replicate correlation with
particle density.  Density is a MEDIATOR -- at a tenth of the dose Wuhan still
reaches ~4.5x the spots per frame of the other conditions, and that is mostly
~3x longer residence rather than ~4.5x more binding events -- so a feature is
never rejected for being density-loaded; that would delete the biology along
with any artefact.  It is reported so a downstream PCA can be checked against
it.

Usage:
    python3 -I select_features.py <dataset_root> [--window=t0] [--splits=20]
        [--rel-min 0.5] [--relmov-min 0.5] [--level-min 0.8]
        [--instr-max 0.6] [--red-max 0.9] [--max-missing 0]
        [--seed 0] [--rebuild] [--outdir=./results]
"""
from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
# python3 -I drops the script's own directory from sys.path.  Put THIS
# directory back -- never the dataset folder, which is untrusted.
sys.path.insert(0, str(HERE))
import make_features as mf      # noqa: E402

CACHE = HERE.parents[1] / "cache"                 # git-ignored unit tables
RESULTS = HERE.parents[1] / "results"   # <repo>/results/<window>/, --outdir overrides

# a group needs at least this much relative spread in the frame interval
# before a correlation against it means anything
FI_SPREAD_MIN = 1.05
MIN_GROUP = 5                      # wells needed for a within-group Spearman
# Left at 5 after testing 4: lowering it changes nothing, because spearman()
# itself refuses fewer than 5 finite pairs and a rank correlation on 4 points
# can take only a handful of values anyway.  CONSEQUENCE AT 30min: its 12
# wells fall into three groups of four (Calu-3 D1, Calu-3 D2, LLC D1), so
# check 2 and the density annotation return NaN for EVERY feature and the
# NaN-safe gate skips them.  The 30min selection therefore rests on checks
# 1a/1b/1c, redundancy and support only -- nothing there has been SHOWN free
# of a frame-interval trend, it has simply not been testable.  At t0, where
# the check does work, it rejected nothing (max |instr_rho| 0.43 against a
# 0.6 gate), which is weak reassurance and not a substitute.

# Test 4: the grid the selection is replayed over to score threshold
# stability.  One entry per --flag, in the order select() takes them.
STAB_GRID = {
    "rel-min":    (0.4, 0.5, 0.6),
    "relmov-min": (0.4, 0.5, 0.6),
    "level-min":  (0.75, 0.80, 0.85),
    "instr-max":  (0.5, 0.6, 0.7),
    "red-max":    (0.85, 0.90, 0.95),
}


# --------------------------------------------------------------------------
def spearman(a, b) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5:
        return np.nan
    ra = pd.Series(a[m]).rank().to_numpy()
    rb = pd.Series(b[m]).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def grouped_rho(F: pd.DataFrame, feat: str, ref: str,
                groups: list[pd.Index], spread_min: float | None = None,
                ) -> tuple[float, str]:
    """Spearman of feat vs ref within each group; agreement required.

    Returns the SMALLEST |rho| among groups that agree in sign -- the
    conservative reading -- or 0.0 when the groups disagree, because a trend
    that flips between replicates is not a systematic one.
    """
    rhos, skipped = [], 0
    for idx in groups:
        g = F.loc[idx]
        if len(g) < MIN_GROUP:
            continue
        r = g[ref].to_numpy(float)
        r = r[np.isfinite(r)]
        if spread_min is not None and (len(r) == 0 or r.min() <= 0
                                       or r.max() / r.min() < spread_min):
            skipped += 1
            continue
        v = spearman(g[feat], g[ref])
        if np.isfinite(v):
            rhos.append(v)
    if not rhos:
        return np.nan, f"no usable group ({skipped} too narrow)"
    if len(rhos) >= 2 and len({np.sign(x) for x in rhos}) > 1:
        return 0.0, "sign flips between groups"
    return min(rhos, key=abs), f"{len(rhos)} group(s) agree"


# --------------------------------------------------------------------------
def load_units(root: Path, window: str, rebuild: bool):
    CACHE.mkdir(exist_ok=True)
    paths = {k: CACHE / f"units_{window}_{k}.parquet" for k in ("seg", "run", "trk")}
    if not rebuild and all(p.exists() for p in paths.values()):
        print(f"reading cached unit tables from {CACHE}/  (--rebuild to redo)")
        S = pd.read_parquet(paths["seg"])
        R = pd.read_parquet(paths["run"])
        T = pd.read_parquet(paths["trk"])
    else:
        S, R, T = mf.build_units(root, window)
        S.to_parquet(paths["seg"])
        R.reset_index().to_parquet(paths["run"])
        T.to_parquet(paths["trk"])
    if "run_id" in R.columns:
        R = R.set_index("run_id")
    return S, R, T


def collapse_idx(S, R, T, **kw) -> pd.DataFrame:
    return mf.collapse(S, R, T, **kw).set_index("well_id")


# --------------------------------------------------------------------------
def main() -> None:
    args = sys.argv[1:]

    def opt(name, default, cast=float):
        if f"--{name}" in args:
            return cast(args[args.index(f"--{name}") + 1])
        return default

    root = Path(next((a for a in args if not a.startswith("--")
                      and not a.replace(".", "").replace("-", "").isdigit()),
                     "../../SARS2_surface_dynamics_hackathon")).resolve()
    window = mf.set_window(next((a.split("=", 1)[1] for a in args
                                if a.startswith("--window=")), "t0"))
    splits = int(next((a.split("=", 1)[1] for a in args if a.startswith("--splits=")), 20))
    rebuild = "--rebuild" in args
    seed = int(opt("seed", 0, int))
    REL_MIN = opt("rel-min", 0.5)
    RELMOV_MIN = opt("relmov-min", 0.5)
    LEVEL_MIN = opt("level-min", 0.8)
    INSTR_MAX = opt("instr-max", 0.6)
    RED_MAX = opt("red-max", 0.9)
    COMPACT_RED = opt("compact-red-max", 0.75)
    MAX_MISSING = int(opt("max-missing", 0, int))
    outdir = Path(next((a.split("=", 1)[1] for a in args
                        if a.startswith("--outdir=")), RESULTS / window))

    t_start = time.time()
    S, R, T = load_units(root, window, rebuild)

    F = collapse_idx(S, R, T)
    C = mf.covariates(root, R, T, window=window).set_index("well_id")
    feats = [c for c in F.columns
             if c not in mf.NONFEAT
             and not c.startswith(("cov_", "n_seg_", "n_run_", "n_exit_", "n_trk"))]
    print(f"\n{len(feats)} candidate features, {len(F)} wells\n")

    M = pd.DataFrame(index=pd.Index(feats, name="feature"))
    M["block"] = [f.split("_")[0] for f in feats]
    M["n_missing"] = [int(F[f].isna().sum()) for f in feats]

    # ---- 1c level consistency (cheap, do it first) -----------------------
    Ftrk = collapse_idx(S, R, T, weighting="track")
    M["level_rho"] = [spearman(F[f], Ftrk.reindex(F.index)[f]) for f in feats]

    # ---- 1a split-half by movie ------------------------------------------
    rng = np.random.default_rng(seed)
    mov_of_well = {w: np.asarray(g) for w, g in
                   T.groupby("well_id").movie_id.unique().items()}
    acc = {f: [] for f in feats}
    for rep in range(splits):
        A, B = [], []
        for w, mv in mov_of_well.items():
            p = rng.permutation(mv)
            h = len(p) // 2
            A.extend(p[:h])
            B.extend(p[h:])
        sA, sB = set(A), set(B)
        FA = collapse_idx(S[S.movie_id.isin(sA)], R[R.movie_id.isin(sA)],
                          T[T.movie_id.isin(sA)], min_support=0)
        FB = collapse_idx(S[S.movie_id.isin(sB)], R[R.movie_id.isin(sB)],
                          T[T.movie_id.isin(sB)], min_support=0)
        FB = FB.reindex(FA.index)
        for f in feats:
            if f in FA.columns and f in FB.columns:
                acc[f].append(spearman(FA[f], FB[f]))
        if (rep + 1) % 5 == 0:
            print(f"  split-half {rep+1}/{splits}  {time.time()-t_start:5.1f}s",
                  flush=True)
    M["rel_split"] = [float(np.nanmedian(acc[f])) if np.isfinite(acc[f]).any()
                      else np.nan for f in feats]

    # ---- 1b movie-resampling reliability ---------------------------------
    FM = collapse_idx(S.assign(well_id=S.movie_id),
                      R.assign(well_id=R.movie_id),
                      T.assign(well_id=T.movie_id), min_support=0)
    FM["_w"] = T.drop_duplicates("movie_id").set_index("movie_id").well_id.reindex(FM.index)
    rel_mov = []
    for f in feats:
        if f not in FM.columns:
            rel_mov.append(np.nan)
            continue
        g = FM.groupby("_w")[f]
        mw, vw, nw = g.mean(), g.var(), g.count()
        vb = float(mw.var())
        noise = float((vw / nw.replace(0, np.nan)).mean())
        rel_mov.append(max(vb - noise, 0.0) / vb if vb and np.isfinite(noise) else np.nan)
    M["rel_movie"] = rel_mov

    # ---- 2 instrument, and the density annotation ------------------------
    FC = F.join(C[[c for c in C.columns if c.startswith("cov_")]
                  + ["cell_line", "replicate"]])
    groups = [g.index for _, g in FC.groupby(["cell_line", "replicate"])]
    instr, note, dens = [], [], []
    for f in feats:
        r, n = grouped_rho(FC, f, "cov_frame_interval_s", groups, FI_SPREAD_MIN)
        instr.append(r)
        note.append(n)
        dens.append(grouped_rho(FC, f, "cov_logdens", groups)[0])
    M["instr_rho"] = instr
    M["instr_note"] = note
    M["rho_density"] = dens

    # ---- verdicts, then 3 redundancy on the survivors --------------------
    # Every pairwise |rho| once: the greedy pruning below needs it, and so
    # does the stability sweep, which replays the pruning 243 times.
    cols = [F[f].to_numpy(float) for f in feats]
    RHO = np.full((len(feats), len(feats)), np.nan)
    for i in range(len(feats)):
        for j in range(i + 1, len(feats)):
            RHO[i, j] = RHO[j, i] = abs(spearman(cols[i], cols[j]))
    at = {f: i for i, f in enumerate(feats)}

    def select(rel, relmov, lev, instr, red, maxmiss):
        """Five thresholds in, (kept, verdicts, partners, rhos) out.
        Side-effect free, so test 4 can call it a few hundred times."""
        def first_fail(f):
            r = M.loc[f]
            if not np.isfinite(r.rel_split) or r.rel_split < rel:
                return "unreliable (split-half)"
            if not np.isfinite(r.rel_movie) or r.rel_movie < relmov:
                return "unreliable (movie resampling)"
            if np.isfinite(r.level_rho) and r.level_rho < lev:
                return "weighting-sensitive"
            if np.isfinite(r.instr_rho) and abs(r.instr_rho) > instr:
                return "instrument-driven"
            if r.n_missing > maxmiss:
                return "sparse (missing wells)"
            return ""

        verdict = {f: first_fail(f) for f in feats}
        surv = sorted((f for f in feats if not verdict[f]),
                      key=lambda f: -M.loc[f, "rel_split"])
        kept: list[str] = []
        partner_of, rho_of = {}, {}
        for f in surv:
            worst, partner = 0.0, ""
            for k in kept:
                r = RHO[at[f], at[k]]
                if np.isfinite(r) and r > worst:
                    worst, partner = r, k
            partner_of[f], rho_of[f] = partner, worst
            if worst > red:
                verdict[f] = "redundant"
            else:
                kept.append(f)
        return kept, verdict, partner_of, rho_of

    kept, verdict, red_with, red_rho = select(
        REL_MIN, RELMOV_MIN, LEVEL_MIN, INSTR_MAX, RED_MAX, MAX_MISSING)
    M["verdict"] = [verdict[f] for f in feats]
    M["redundant_with"] = [red_with.get(f, "") for f in feats]
    M["max_abs_rho_kept"] = [red_rho.get(f, np.nan) for f in feats]
    M.loc[list(kept), "verdict"] = "KEEP"

    # ---- 4 threshold stability -------------------------------------------
    combos = list(itertools.product(*STAB_GRID.values()))
    hits = {f: 0 for f in feats}
    sizes = []
    for c in combos:
        k = select(c[0], c[1], c[2], c[3], c[4], MAX_MISSING)[0]
        sizes.append(len(k))
        for f in k:
            hits[f] += 1
    M["stability"] = [hits[f] / len(combos) for f in feats]
    core = [f for f in kept if M.loc[f, "stability"] == 1.0]

    # ---- the compact set --------------------------------------------------
    # Same gates, a stricter redundancy threshold.  23 wells cannot support 21
    # features in a model, so a second, better-conditioned set is shipped
    # beside the first.  It is NOT a subset: the greedy walk drops a hub and
    # then admits features the hub would have absorbed, so a tighter threshold
    # can swap one member of a near-duplicate pair for the other.
    compact, _, comp_with, comp_rho = select(
        REL_MIN, RELMOV_MIN, LEVEL_MIN, INSTR_MAX, COMPACT_RED, MAX_MISSING)
    M["compact"] = [f in set(compact) for f in feats]
    M["compact_redundant_with"] = [
        comp_with.get(f, "") if f not in set(compact) else "" for f in feats]

    # ---- report -----------------------------------------------------------
    outdir.mkdir(parents=True, exist_ok=True)
    dest = outdir / f"feature_manifest_{window}.csv"
    M.round(4).to_csv(dest)

    print(f"\n{'='*74}\nverdicts\n{'='*74}")
    print(M.verdict.value_counts().to_string())
    print(f"\n{'='*74}\nKEEP ({len(kept)})\n{'='*74}")
    show = ["block", "rel_split", "rel_movie", "level_rho", "instr_rho",
            "rho_density", "max_abs_rho_kept", "stability"]
    print(M.loc[kept, show].round(3).to_string())
    print(f"\nthreshold stability over {len(combos)} settings: "
          f"kept-set size {min(sizes)}-{max(sizes)}")
    print(f"  stability == 1.00 (kept under every setting): {len(core)} of {len(kept)}")
    for f in sorted(kept, key=lambda f: M.loc[f, "stability"]):
        s = M.loc[f, "stability"]
        if s < 0.6:
            print(f"  WEAK {s:.2f}  {f}  (membership depends on the thresholds)")
    print(f"\nwrote {dest}")
    print("\npaste into make_features.py:\n")
    print("KEEP: tuple[str, ...] = (")
    for f in kept:
        print(f'    "{f}",')
    print(")")
    print(f"\nKEEP_COMPACT ({len(compact)} features, --red-max {COMPACT_RED}):\n")
    print("KEEP_COMPACT: tuple[str, ...] = (")
    for f in compact:
        print(f'    "{f}",')
    print(")")
    extra = [f for f in compact if f not in set(kept)]
    if extra:
        print(f"\n  note: the compact set is NOT a subset -- {extra} "
              f"replace near-duplicates kept in the main set")
    print(f"\n{time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
