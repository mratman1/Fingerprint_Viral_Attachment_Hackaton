"""
Per-well feature vector for the SARS-CoV-2 / HCoV-NL63 surface-dynamics dataset.

ONE FILE, ONE COMMAND.  It reads nothing but the read-only dataset folder --
no caches, no outputs of other scripts -- so a colleague with the same data
folder regenerates an identical CSV with:

    python3 -I make_features.py <dataset_root> [--window=t0|30min]

Writes four tables into ../../results/<window>/ (override with --outdir), all
keyed on well_id and all one row per well:

    features_<window>_per_well.csv         the selected observables, nothing else
    features_<window>_compact_per_well.csv the stricter 8-feature set, for fitting
    metadata_<window>_per_well.csv         what each well IS, plus the two density
                                           columns (see cov_* note below)
    covariates_<window>_per_well.csv       acquisition settings, QC rates and the
                                           support counts behind each feature

and provenance_<window>.json beside them: the pipeline_id to quote, the value
of every hand-chosen constant, and the columns this run selected.

-------------------------------------------------------------------------------
WHAT A FEATURE IS HERE
-------------------------------------------------------------------------------
The data are nested:  well > movie (field of view) > track (one virion) >
segment (a stretch where DC-MSS says the motion type is constant).  Every
feature is ONE number per well, so something has to be collapsed.  Two levels
are used, and only two:

  seg_*   collapsed over the SEGMENTS of the well, split by motion class
  run_*   collapsed over the RUNS of the well: consecutive segments sharing a
          merged class are ONE run.  Dwell times live here, not in seg_*, and
          they are KAPLAN-MEIER, not averages -- 84% of runs are censored.
  br_*    branching probability: given that a run of class A was observed to
          end, the share of those exits that went to class B
  trk_*   collapsed over the TRACKS of the well
  rgT_*   collapsed over the TRACKS of the well (classification-free Rg at a
          fixed observation time)

For each quantity: mean, median and variance (suffixes _mean / _med / _var).
The exception is the run_* dwell features: a Kaplan-Meier curve is already a
well-level estimate, so there is no per-unit value left to take moments of.
They carry their horizon instead (run_rmst_CI_T5 = RMST out to tau = 5 s).
Quantities that span decades (D, durations, Rg, speed) are logged FIRST, so
`_var` is a scale-free spread and `_med` is the log of the median.

The MOVIE level deliberately produces no feature.  It is the unit used by
select_features.py to decide whether a feature is measurable at all
(split-half by movie, design effect, level consistency).  See that script.

-------------------------------------------------------------------------------
WHY SOME QUANTITIES GET ONLY A MEAN
-------------------------------------------------------------------------------
A per-track class fraction is near-binary (most tracks are a single segment),
so its median is 0 or 1 in every well and its variance is p(1-p) -- both are
deterministic functions of the mean.  Same for segments-per-track (median 1
everywhere) and the switch rate (exactly 0 for most tracks).  Those get a mean
and nothing else.

-------------------------------------------------------------------------------
WHAT IS DELIBERATELY ABSENT
-------------------------------------------------------------------------------
  conf_radius          two conventions switched on class_dcmss, and the
                       confined->immobile rule is not reproducible from the
                       stored columns.  Never use it.
  a "confinement radius"  no DC-MSS class saturates in this dataset: free and
                       directed follow <Rg^2> = (2/3)DT (a diffusion length),
                       confined is non-monotonic.  A single Rg is meaningless
                       without its T, which is why rgT_* fixes T instead.
  theta                gyration-tensor orientation: circular, so mean and
                       variance are undefined, and it is lab-frame anyway.
  escape rates k       a rate is 1/<dwell>, and run_rmst_* carries the same
                       physics without assuming the dwell is exponential.
                       The rate says only HOW FAST a state is left; br_* says
                       WHERE TO, which is orthogonal information and is kept.

CAVEATS ON br_*: only ~20% of runs are ever observed to end -- the rest finish
with the track -- so branching is measured on long-lived runs and inherits the
track-length (hence density) confound; cov_frac_runs_censored records it.  And
the `unclassified` destination takes 44% of C+I exits but 3% of free and 0.3%
of directed exits: an asymmetry that large is DC-MSS failing on short, dim,
low-mobility stretches, so treat br_*_to_unclassified as a detection
diagnostic rather than as biology.
  gen_D_moment0..6     mss_slope already summarises the moment spectrum.
  n_points             segment duration in frames: the instrument-flavoured
                       twin of duration_s, which varies with frame interval.

cov_* columns are COVARIATES, not features: acquisition settings, dose, and
particle density.  They are in the file so anyone can check whether a result
is really detection rather than biology; they must not enter a PCA.  Density
in particular is a MEDIATOR (Wuhan binds ~5x more at 1/10 the dose, and dense
movies are harder to track), so it is reported, never adjusted for by default.

-------------------------------------------------------------------------------
QC APPLIED (same rules as the rest of the project)
-------------------------------------------------------------------------------
  * movies with qc_pass == False are dropped (one has a placeholder 1.0 s
    frame interval; every quantity here is a function of time)
  * "degenerate" tracks are dropped: an exactly frozen coordinate axis, or
    Rg below 10 nm, or under 10% distinct positions.  These are edge-clipped
    detections that TrackMate never localised, not particles that moved
    little.  The criterion is "the fit did not respond", never "it moved
    little" -- the immobile fraction is an observable and must not be
    silently trimmed.
  * segments shorter than 5 points get no gyration tensor
  * segments labelled `unclassified` contribute to track-level quantities but
    form no class block of their own

Usage:
    python3 -I make_features.py <dataset_root> [--window=t0|30min] [--all]
                                [--outdir=PATH] [--movies=N]

    --all      write every candidate feature, not just the selected ones
    --movies=N debug: only the first N movies
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"     # <repo>/results/<window>/, override --outdir
DATASET_DEFAULT = HERE.parents[1] / "SARS2_surface_dynamics_hackathon"

# --------------------------------------------------------------------------
# constants
# --------------------------------------------------------------------------
CI_LABELS = ("immobile", "confined")      # merged into one class, see CLAUDE.md
CLASSES = ("CI", "free", "directed")

SPEED_LAG_S = 0.12        # lag for the step speed, in SECONDS (frame interval varies)
RG_T_S = (0.1, 0.425, 1.0, 5.0)           # fixed observation times for rgT_*
RG_LOW_UM = 0.10          # Rg(1 s) below this = the low-mobility population.
                          # The two populations are >1 decade apart, so the
                          # exact cut is not critical; it is reported in the log.
SIGMA_UM = 0.020          # localisation s.d. per axis, from the 1/dt scaling
                          # of the apparent speed of >=99%-immobile tracks
RG_IMPOSSIBLE = SIGMA_UM / 2       # 10 nm: no fit of a real spot reaches here
FRAC_DISTINCT_MIN = 0.10
MIN_SEG_POINTS = 5        # below this a gyration tensor is meaningless
MIN_SUPPORT = 20          # a (well, class) block with fewer units -> NaN
FOV_UM2 = 132.5 * 141.7   # field of view, from the recurring spot-coordinate
                          # maxima; used only to put cov_logflux in a density unit

# segment-level quantities -> is it logged before taking moments?
# NOTE: duration is NOT here.  A dwell time is a property of a RUN of one
# merged class, not of a DC-MSS segment: 70% of adjacent segment pairs share
# their merged class, because DC-MSS cuts constantly at immobile<->confined
# boundaries, which under the C+I convention is not a state change at all.
# Dwell time therefore lives in the run block below.
SEG_Q = {"logD": True, "alpha": False, "mss": False,
         "logRg": True, "aniso": False}

# --- dwell time, as survival analysis -------------------------------------
# A run's duration is NOT a dwell time: 84% of them are right-censored (the
# track ends, or the state becomes `unclassified`, before any exit is seen),
# and the censoring is heaviest exactly where particles stay longest.  The
# mean of observed durations is therefore biased DOWN by an amount that
# differs between wells, and tracks longer in denser wells, which is the
# condition.  So the dwell features are Kaplan-Meier instead.
#
# The summary is RESTRICTED MEAN SURVIVAL TIME: the area under the KM curve
# out to a horizon tau, i.e. the expected time spent in the state within the
# first tau seconds.  The KM median would be the obvious choice but is
# undefined wherever the curve never reaches 0.5, which here is most wells.
#
# tau is per class because the classes live on different timescales and a
# shared horizon would be either useless for `directed` or unreachable for
# it.  Each value is the largest round number at which every well still has
# >= MIN_SUPPORT runs at risk (CI 23, free 34, directed 37 in the thinnest
# well); check_constants.py perturbs them.  Note what this does NOT do: it
# does not ask the horizon to be one where the feature separates wells.  A
# shorter tau for `directed` looks better behaved and is worthless -- no
# directed run is seen to end before ~0.3 s, because DC-MSS needs several
# frames to call one, so the curve is flat and the RMST is the horizon
# itself in every well.
TRUNC_FRAME = 0           # a track starting at or before this was already running

# tau is re-derived per WINDOW, by that same rule, because the two windows do
# not hold the same amount of data.  At 30min `directed` has no valid tau at
# all -- the thinnest well has 6 runs at risk at 0.5 s and none at 1 s -- so
# the value below is merely the largest round horizon estimable anywhere, and
# the support floor then NaNs the column in the thin wells, after which the
# sparse gate drops it.  Directed dwell is not measurable at 30min.
RMST_TAU_S_BY_WINDOW = {
    "t0":    {"CI": 5.0, "free": 2.0, "directed": 0.4},
    "30min": {"CI": 2.0, "free": 2.0, "directed": 0.5},
}

# `unclassified` NEVER yields a class-resolved measure.  It is not a motion
# state, it is DC-MSS declining to call one -- overwhelmingly on short, dim,
# low-mobility stretches (it takes 44% of C+I exits but 3% of free and 0.3%
# of directed ones).  Any "..._unclassified" number would be a detector
# diagnostic wearing a physics label.  Unclassified segments DO contribute to
# global, track-level quantities (trk_logD, trk_logspeed, trk_logdur): there
# the particle's motion still counts, we just have no name for it.
DESTS = CLASSES

TRK_Q3 = ("logD", "logdur", "logspeed", "straight")       # mean, med, var
TRK_Q1 = ("nseg", "srate", "fracCI", "fracfree", "fracdir")   # mean only

# pandas aggregation name -> column suffix
SHORT = {"mean": "mean", "median": "med", "var": "var"}
MOMS = list(SHORT)

# columns that are never features
NONFEAT = ("well_id", "cell_line", "virus", "variant", "virus_state",
           "replicate", "well_number", "folder", "condition")
# the three output tables.  Everything not named here and not a feature goes
# to the covariate table, so a new column can never be silently lost.
META_EXTRA = ("cov_inoculum_uL", "cov_logdens", "cov_logflux")


def _tlab(T: float) -> str:
    """0.425 -> 'T0p425'.  Keeps '.' out of column names."""
    return "T" + f"{T:g}".replace(".", "p")


RGT_COLS = tuple(f"rgT_logRg_{_tlab(T)}" for T in RG_T_S)

# --------------------------------------------------------------------------
# The selected feature set, PER WINDOW.  Empty = nothing selected yet; --all
# is then implied.  select_features.py prints a ready-to-paste replacement
# for the tuple of the window it was run on, together with
# results/<window>/feature_manifest_<window>.csv, which records exactly why
# each candidate was kept or dropped.
#
# The two windows are selected from scratch, not frozen from t0: freezing the
# t0 list at 30min would ship columns that do not pass that window's own
# checks.  Only 6 of the 20 names agree, which is a statement about which
# member of a correlated family wins, not about reproducibility -- see
# docs/METHODS.md.
# --------------------------------------------------------------------------
# frozen 2026-12-16 from results/t0/feature_manifest_t0.csv
KEEP_T0: tuple[str, ...] = (
    "trk_straight_mean",
    "run_rmst_directed_T0p4",
    "seg_logD_CI_mean",
    "rgT_fraclow_T1_mean",
    "trk_logdur_med",
    "seg_logD_free_med",
    "seg_mss_CI_var",
    "trk_straight_var",
    "seg_logRg_free_mean",
    "trk_fracfree_mean",
    "rgT_logRg_T1_var",
    "rgT_logRg_T0p1_med",
    "rgT_logRg_T5_mean",
    "rgT_logRg_T5_var",
    "run_rmst_CI_T5",
    "seg_aniso_CI_med",
    "rgT_logRg_T5_med",
    "seg_mss_free_mean",
    "seg_logRg_free_med",
    "seg_alpha_free_mean",
    "seg_mss_free_var",
)

# frozen 2026-12-16 from results/30min/feature_manifest_30min.csv
KEEP_30MIN: tuple[str, ...] = (
    "seg_logD_free_med",
    "trk_logdur_mean",
    "trk_nseg_mean",
    "rgT_logRg_T1_mean",
    "trk_straight_med",
    "seg_alpha_free_mean",
    "trk_fracfree_mean",
    "seg_alpha_CI_med",
    "trk_logD_var",
    "seg_alpha_free_var",
    "trk_fracCI_mean",
    "run_surv_CI_T2",
    "rgT_logRg_T1_var",
    "seg_logRg_free_var",
    "rgT_logRg_T5_mean",
    "seg_aniso_CI_med",
    "seg_aniso_free_mean",
    "seg_alpha_CI_mean",
    "seg_aniso_free_med",
    "trk_fracdir_mean",
)

# A second, stricter set: the same quality gates with the redundancy
# threshold at 0.75 instead of 0.9.  21 features on 23 wells is p ~ n,
# which no model can be fitted on; these 8 are mutually correlated at
# |rho| <= 0.73 and leave a workable wells-to-features ratio.  It is NOT
# a subset of KEEP: the greedy walk drops a hub and then admits features
# the hub would have absorbed, which here swaps trk_logdur_med for
# trk_logdur_mean.  Regenerate both with select_features.py, whose
# --compact-red-max carries that 0.75.
KEEP_COMPACT_T0: tuple[str, ...] = (
    "trk_straight_mean",
    "run_rmst_directed_T0p4",
    "seg_logD_CI_mean",
    "rgT_fraclow_T1_mean",
    "trk_logdur_mean",
    "seg_logD_free_med",
    "rgT_logRg_T5_var",
    "seg_mss_free_mean",
)

KEEP_COMPACT_30MIN: tuple[str, ...] = (
    "seg_logD_free_med",
    "trk_logdur_mean",
    "trk_straight_med",
    "rgT_logRg_T1_med",
    "seg_alpha_CI_med",
    "rgT_logRg_T1_var",
    "rgT_logRg_T5_mean",
    "trk_fracdir_mean",
)

KEEP_BY_WINDOW = {"t0": KEEP_T0, "30min": KEEP_30MIN}
KEEP_COMPACT_BY_WINDOW = {"t0": KEEP_COMPACT_T0, "30min": KEEP_COMPACT_30MIN}
WINDOWS = tuple(KEEP_BY_WINDOW)

# The three window-dependent constants, resolved for the default window.
# Everything downstream reads these module-level names, so set_window() is
# the single place the window enters.
WINDOW = "t0"
RMST_TAU_S = RMST_TAU_S_BY_WINDOW[WINDOW]
KEEP = KEEP_T0
KEEP_COMPACT = KEEP_COMPACT_T0


def set_window(window: str) -> str:
    """Point the window-dependent constants at `window`, and return it.

    Call this before anything else in a run.  The t0 and 30min pipelines were
    two copies of this file until they were merged; the ONLY things that ever
    differed are the three constants rebound here (and the perturbation range
    in check_constants.py, which follows RMST_TAU_S).  Everything else -- the
    feature definitions, the five selection checks, the thresholds -- is
    shared, so a fix made once is made for both windows.
    """
    global WINDOW, RMST_TAU_S, KEEP, KEEP_COMPACT
    if window not in KEEP_BY_WINDOW:
        raise SystemExit(f"unknown --window={window!r}; "
                         f"known windows: {', '.join(WINDOWS)}")
    WINDOW = window
    RMST_TAU_S = RMST_TAU_S_BY_WINDOW[window]
    KEEP = KEEP_BY_WINDOW[window]
    KEEP_COMPACT = KEEP_COMPACT_BY_WINDOW[window]
    return window


# ==========================================================================
# stage 1 -- one pass over the raw spot files
# ==========================================================================
def build_units(root: Path, window: str = "t0", limit: int | None = None,
                verbose: bool = True):
    """Return (segments, tracks): one row per unit, quantities already computed.

    This is the only expensive step.  Everything downstream is a groupby, so
    callers that need many collapses (select_features.py) call this once.
    """
    root = Path(root)
    mov = pd.read_csv(root / "metadata" / "movies.csv")
    wells = pd.read_csv(root / "metadata" / "wells.csv")

    bad_movies = set(mov.loc[~mov.qc_pass.astype(bool), "movie_id"])
    mov = mov[mov.acq_window == window]
    mov = mov[~mov.movie_id.isin(bad_movies)]
    if verbose:
        print(f"[{window}] {len(mov)} movies after qc_pass "
              f"({len(bad_movies)} excluded dataset-wide)", flush=True)

    seg = pd.read_parquet(root / "tables" / "segments_all.parquet", columns=[
        "track_id", "seg_idx", "movie_id", "well_id", "analysis", "acq_window",
        "start_frame", "end_frame", "duration_s", "class_final",
        "mss_slope", "scaling_power_moment2", "D"])
    # segments_all holds TWO DC-MSS runs; "Land" is a different analysis.
    seg = seg[(seg.analysis == "All") & (seg.movie_id.isin(set(mov.movie_id)))].copy()

    trk = pd.read_parquet(root / "tables" / "tracks_all.parquet", columns=[
        "track_id", "movie_id", "well_id", "duration_s", "n_gaps", "n_spots",
        "switch_Srate_all", "n_segments_all",
        "frac_confined", "frac_immobile", "frac_free", "frac_directed"])
    trk = trk[trk.movie_id.isin(set(mov.movie_id))].copy()

    dt_of = dict(zip(mov.movie_id, mov.frame_interval_s.astype(float)))
    well_of = dict(zip(mov.movie_id, mov.well_id))
    movie_ids = sorted(set(seg.movie_id))
    if limit:
        movie_ids = movie_ids[:limit]

    seg_by_movie = {k: v for k, v in seg.groupby("movie_id", sort=False)}

    seg_rows: list[tuple] = []
    trk_rows: list[tuple] = []
    degen: list = []
    t_start = time.time()

    for k, mid in enumerate(movie_ids, 1):
        dt = dt_of[mid]
        hit = list((root / "wells").glob(f"{well_of[mid]}_*/spots/{mid}.parquet"))
        if not hit:
            continue
        sp = pd.read_parquet(hit[0], columns=["track_id", "frame", "x", "y"])
        sp = sp.sort_values(["track_id", "frame"])

        sub = seg_by_movie.get(mid)
        seg_by_track = ({kk: vv for kk, vv in sub.groupby("track_id", sort=False)}
                        if sub is not None else {})

        # window length in FRAMES for each target duration, for this movie's dt
        plan = []
        for T in RG_T_S:
            n = max(3, int(round(T / dt)))
            plan.append((_tlab(T), n))

        nlag = max(1, int(round(SPEED_LAG_S / dt)))

        for tid, t in sp.groupby("track_id", sort=False):
            fr = t.frame.to_numpy()
            xr = t.x.to_numpy(np.float64)
            yr = t.y.to_numpy(np.float64)
            N = len(xr)
            if N < 2:
                continue

            # ---- QC: did the localisation respond at all? ------------------
            vx = xr.var(ddof=1)
            vy = yr.var(ddof=1)
            rg_all = float(np.sqrt(max(vx + vy, 0.0)))
            nd = len(np.unique(np.column_stack([xr, yr]), axis=0))
            if (vx == 0.0 or vy == 0.0 or rg_all < RG_IMPOSSIBLE
                    or nd / N < FRAC_DISTINCT_MIN):
                degen.append(tid)
                continue

            x = xr - xr.mean()
            y = yr - yr.mean()

            # ---- per segment: gyration tensor ------------------------------
            for r in (seg_by_track[tid].itertuples() if tid in seg_by_track else ()):
                lo = np.searchsorted(fr, r.start_frame, "left")
                hi = np.searchsorted(fr, r.end_frame, "right")
                n = hi - lo
                if n < MIN_SEG_POINTS:
                    continue
                xs = x[lo:hi] - x[lo:hi].mean()
                ys = y[lo:hi] - y[lo:hi].mean()
                cxx = float(xs @ xs) / (n - 1)
                cyy = float(ys @ ys) / (n - 1)
                cxy = float(xs @ ys) / (n - 1)
                tr = cxx + cyy
                disc = max(tr * tr / 4 - (cxx * cyy - cxy * cxy), 0.0) ** 0.5
                l1 = tr / 2 + disc
                l2 = max(tr / 2 - disc, 0.0)
                seg_rows.append((r.track_id, r.seg_idx, mid, r.well_id,
                                 r.class_final, r.duration_s, r.D,
                                 r.scaling_power_moment2, r.mss_slope,
                                 tr, l2 / l1 if l1 > 0 else np.nan))

            # ---- per track: straightness, step speed, Rg(T) ----------------
            net = float(np.hypot(xr[-1] - xr[0], yr[-1] - yr[0]))
            straight = net / rg_all if rg_all > 0 else np.nan

            speed = np.nan
            if N > nlag:
                ok = (fr[nlag:] - fr[:-nlag]) == nlag
                if ok.any():
                    d = np.hypot(xr[nlag:] - xr[:-nlag], yr[nlag:] - yr[:-nlag])[ok]
                    speed = float(d.mean()) / (nlag * dt)

            rgT = [np.nan] * len(plan)
            if N >= 3:
                cx = np.concatenate(([0.0], np.cumsum(x)))
                cy = np.concatenate(([0.0], np.cumsum(y)))
                cxx_ = np.concatenate(([0.0], np.cumsum(x * x)))
                cyy_ = np.concatenate(([0.0], np.cumsum(y * y)))
                for j, (_, n) in enumerate(plan):
                    if N < n:
                        continue
                    ok = (fr[n - 1:] - fr[:N - n + 1]) == (n - 1)   # contiguous only
                    if not ok.any():
                        continue
                    Sx = (cx[n:] - cx[:-n])[ok]
                    Sy = (cy[n:] - cy[:-n])[ok]
                    Sxx = (cxx_[n:] - cxx_[:-n])[ok]
                    Syy = (cyy_[n:] - cyy_[:-n])[ok]
                    rg2 = ((Sxx - Sx * Sx / n) + (Syy - Sy * Sy / n)) / (n - 1)
                    np.maximum(rg2, 0.0, out=rg2)
                    rgT[j] = float(np.sqrt(rg2.mean()))

            trk_rows.append((tid, mid, well_of[mid], straight, speed, *rgT))

        if verbose and (k % 25 == 0 or k == len(movie_ids)):
            print(f"  {k}/{len(movie_ids)} movies  {time.time()-t_start:6.1f}s  "
                  f"segs={len(seg_rows)}  trks={len(trk_rows)}", flush=True)

    # ---------------- assemble the run table ------------------------------
    # Built from the FULL segment list, not from seg_rows: seg_rows drops
    # segments under MIN_SEG_POINTS, and a gap there would split one run in
    # two and invent a transition that never happened.
    bad_tracks = set(degen)
    if limit:
        seg = seg[seg.movie_id.isin(set(movie_ids))]
    sg = seg[~seg.track_id.isin(bad_tracks)].sort_values(["track_id", "seg_idx"])
    k = np.where(sg.class_final.isin(CI_LABELS), "CI", sg.class_final)
    tid_a = sg.track_id.to_numpy()
    newrun = np.empty(len(sg), bool)
    newrun[0] = True
    newrun[1:] = (k[1:] != k[:-1]) | (tid_a[1:] != tid_a[:-1])
    sg = sg.assign(klass=k, run_id=newrun.cumsum())
    R = sg.groupby("run_id", sort=True).agg(
        track_id=("track_id", "first"), movie_id=("movie_id", "first"),
        well_id=("well_id", "first"), klass=("klass", "first"),
        dur=("duration_s", "sum"), n_seg=("klass", "size"),
        start_frame=("start_frame", "min"))
    # a run that ends the track was never observed to exit: right-censored,
    # so it contributes to the dwell distribution but not to branching.
    R["to"] = np.where(R.track_id.to_numpy() == R.track_id.shift(-1).to_numpy(),
                       R.klass.shift(-1).to_numpy(), None)
    R["logdur"] = np.log10(R.dur.to_numpy(np.float64))

    # ---- survival bookkeeping for the dwell-time estimator ---------------
    # EVENT: the run was seen to end in a known class.  A run that ends with
    # its track, or that exits into `unclassified`, is right-CENSORED -- we
    # stopped watching, we did not watch it leave.
    R["event"] = R["to"].isin(CLASSES).to_numpy()
    # LEFT TRUNCATION: a run needs an observed ENTRY to be a dwell time at
    # all.  The first run of a track has one only if the track began after
    # the movie did; a track starting at frame TRUNC_FRAME or earlier was
    # already under way, and its first run is a residual, not a dwell.  Only
    # 9% of tracks start that early, so this costs ~6% of runs rather than
    # the ~75% that dropping every first run would.
    is_first = ~pd.Series(R.track_id.to_numpy()).duplicated().to_numpy()
    t_start = R.groupby("track_id", sort=False).start_frame.transform("min")
    R["entry_seen"] = (~is_first) | (t_start.to_numpy() > TRUNC_FRAME)

    # ---------------- assemble the segment table --------------------------
    S = pd.DataFrame(seg_rows, columns=[
        "track_id", "seg_idx", "movie_id", "well_id", "class_final",
        "duration_s", "D", "alpha", "mss", "Rg2", "aniso"])
    S["klass"] = np.where(S.class_final.isin(CI_LABELS), "CI", S.class_final)
    with np.errstate(divide="ignore", invalid="ignore"):
        S["logD"] = np.where(S.D > 0, np.log10(S.D.to_numpy(np.float64)), np.nan)
        S["logRg"] = np.where(S.Rg2 > 0,
                              0.5 * np.log10(S.Rg2.to_numpy(np.float64)), np.nan)

    # ---------------- assemble the track table ----------------------------
    Traw = pd.DataFrame(trk_rows, columns=[
        "track_id", "movie_id", "well_id", "straight", "speed", *RGT_COLS])

    # track diffusivity: time-weighted mean of its segments' D (all classes,
    # unclassified included -- it is the track's overall diffusivity).
    d = S[["track_id", "D", "duration_s"]].dropna()
    d = d[d.D > 0]
    d["wD"] = d.D * d.duration_s
    g = d.groupby("track_id")[["wD", "duration_s"]].sum()
    trk_D = (g.wD / g.duration_s).rename("D_trk")

    T = (Traw.merge(trk[["track_id", "duration_s", "switch_Srate_all",
                         "n_segments_all", "frac_confined", "frac_immobile",
                         "frac_free", "frac_directed"]],
                    on="track_id", how="inner")
              .merge(trk_D, on="track_id", how="left"))

    with np.errstate(divide="ignore", invalid="ignore"):
        T["logD"] = np.where(T.D_trk > 0, np.log10(T.D_trk.to_numpy(np.float64)), np.nan)
        T["logdur"] = np.log10(T.duration_s.to_numpy(np.float64))
        T["logspeed"] = np.where(T.speed > 0, np.log10(T.speed.to_numpy(np.float64)), np.nan)
        for c in RGT_COLS:
            v = T[c].to_numpy(np.float64)
            T[c] = np.where(v > 0, np.log10(v), np.nan)

    T["nseg"] = T.n_segments_all
    T["srate"] = T.switch_Srate_all
    T["fracCI"] = T.frac_confined + T.frac_immobile
    T["fracfree"] = T.frac_free
    T["fracdir"] = T.frac_directed
    # the low-Rg population, at FIXED T=1 s.  Defining it by track duration
    # instead would just be a lifetime readout, which is the confound we are
    # escaping by fixing T in the first place.
    T["rgT_fraclow_T1"] = (T["rgT_logRg_T1"] < np.log10(RG_LOW_UM)).astype(float)
    T.loc[T["rgT_logRg_T1"].isna(), "rgT_fraclow_T1"] = np.nan

    if verbose:
        n1 = T["rgT_logRg_T1"].notna().sum()
        print(f"\nunits: {len(S)} segments, {len(R)} runs, {len(T)} tracks, "
              f"{S.well_id.nunique()} wells; {len(degen)} degenerate tracks dropped")
        print(f"runs observed to exit: {R['to'].notna().sum()} "
              f"({R['to'].notna().mean():.1%}); the rest end with the track")
        print(f"dwell-time runs (entry observed): {int(R.entry_seen.sum())} "
              f"({R.entry_seen.mean():.1%}); of those "
              f"{R.event[R.entry_seen].mean():.1%} seen to exit, the rest "
              f"right-censored")
        print(f"tracks reaching T=1 s: {n1} ({n1/max(len(T),1):.1%}); "
              f"of those, Rg(1 s) < {RG_LOW_UM*1000:.0f} nm: "
              f"{T['rgT_fraclow_T1'].mean():.1%}")
        print("segments per class: "
              + ", ".join(f"{c}={int((S.klass == c).sum())}" for c in CLASSES)
              + f", unclassified={int((S.klass == 'unclassified').sum())}",
              flush=True)
    return S, R, T


# ==========================================================================
# stage 2 -- collapse units to one row per well
# ==========================================================================
def km_rmst(dur: np.ndarray, event: np.ndarray,
            tau: float) -> tuple[float, float]:
    """Kaplan-Meier restricted mean survival time, and S(tau).

    dur    observed time in the state, seconds
    event  True if the run was SEEN to end, False if right-censored
    tau    horizon; the integral is taken over [0, tau]

    Returns (RMST, S(tau)).  RMST is the area under the KM curve, computed
    as a sum of rectangles between consecutive event times -- S is a step
    function, so that is exact, not a quadrature.  Censored observations
    enter only through the risk set, which is the whole point: a run still
    in the state when the track ends is evidence FOR a long dwell, and
    averaging its truncated duration as if it were complete is what biases
    the naive mean.

    With no events, S stays 1 and RMST is tau: "nothing was seen to leave
    within tau".  That is the correct estimate, not a missing value.
    """
    if len(dur) == 0:
        return np.nan, np.nan
    order = np.argsort(dur, kind="stable")
    d, e = dur[order], event[order]
    # risk set just before each observation, in sorted order
    times = d[e]                       # event times only
    if len(times) == 0:
        return float(tau), 1.0
    uniq = np.unique(times[times <= tau])
    s, prev_t, area = 1.0, 0.0, 0.0
    for t in uniq:
        at_risk = int(np.count_nonzero(d >= t))
        n_ev = int(np.count_nonzero((d == t) & e))
        area += s * (t - prev_t)
        if at_risk > 0:
            s *= 1.0 - n_ev / at_risk
        prev_t = t
    area += s * (tau - prev_t)         # flat tail out to the horizon
    return float(area), float(s)


def collapse(S: pd.DataFrame, R: pd.DataFrame, T: pd.DataFrame,
             weighting: str = "segment",
             min_support: int = MIN_SUPPORT) -> pd.DataFrame:
    """One row per well.

    weighting : 'segment' pools every segment of the well, so a virion with 8
                segments counts 8 times.  'track' averages within each track
                first, so every virion counts once.  The two are compared by
                select_features.py (level consistency); the released CSV uses
                'segment'.
    """
    quants = list(SEG_Q)
    parts: list[pd.DataFrame] = []

    # ---- segment block, per class ----------------------------------------
    Sc = S[S.klass.isin(CLASSES)]
    base = Sc
    if weighting == "track":
        base = (Sc.groupby(["well_id", "klass", "track_id"], observed=True)[quants]
                  .mean().reset_index())
    elif weighting != "segment":
        raise ValueError(f"weighting must be 'segment' or 'track', got {weighting!r}")

    for cls in CLASSES:
        b = base[base.klass == cls]
        a = b.groupby("well_id", observed=True)[quants].agg(MOMS)
        a.columns = [f"seg_{q}_{cls}_{SHORT[m]}" for q, m in a.columns]
        a[f"n_seg_{cls}"] = b.groupby("well_id", observed=True).size()
        if min_support:
            thin = a[f"n_seg_{cls}"] < min_support
            a.loc[thin, [c for c in a.columns if not c.startswith("n_seg")]] = np.nan
        parts.append(a)

    # ---- run block: dwell time per merged class, Kaplan-Meier -------------
    # Only runs with an observed ENTRY are dwell times; see build_units.
    rbase = R[R.entry_seen]
    if weighting == "track":
        # No weighting choice exists for a KM curve, so the level-consistency
        # check gets the nearest honest analogue: one run per track, which
        # asks whether tracks contributing many runs are driving the answer.
        rbase = rbase[~rbase.track_id.duplicated()]
    for cls in CLASSES:
        b = rbase[rbase.klass == cls]
        tau = RMST_TAU_S[cls]
        g = b.groupby("well_id", observed=True)
        a = pd.DataFrame(index=g.size().index)
        km = g.apply(lambda d: pd.Series(
            km_rmst(d.dur.to_numpy(float), d.event.to_numpy(bool), tau),
            index=["rmst", "surv"]), include_groups=False)
        # The horizon goes IN THE NAME, as it does for Rg(T): an RMST is
        # defined relative to tau, so a bare `run_rmst_CI` would be as
        # meaningless as an Rg with no observation time.
        a[f"run_rmst_{cls}_{_tlab(tau)}"] = km["rmst"]
        a[f"run_surv_{cls}_{_tlab(tau)}"] = km["surv"]
        a[f"n_run_{cls}"] = g.size()
        if min_support:
            thin = a[f"n_run_{cls}"] < min_support
            a.loc[thin, [c for c in a.columns if not c.startswith("n_run")]] = np.nan
        parts.append(a)

    # ---- branching: where an exit from class A went -----------------------
    # Conditioned on an exit being OBSERVED AND CLASSIFIED.  Two things are
    # therefore censoring, not destinations: a run that ends with its track
    # (we never saw it leave), and a run that exits into `unclassified` (we
    # saw it leave but not to where).  Competing risks, as in
    # compute_kinetics.py.  The shares then sum to 1 over the real classes,
    # so check 3 will keep one of each complementary pair.
    E = R[R["to"].isin(CLASSES)]
    for src in CLASSES:
        b = E[E.klass == src]
        n = b.groupby("well_id", observed=True).size().rename(f"n_exit_{src}")
        a = pd.DataFrame(index=n.index)
        for dst in DESTS:
            if dst == src:
                continue
            bb = b.assign(h=(b["to"] == dst).astype(float))
            if weighting == "track":
                bb = (bb.groupby(["well_id", "track_id"], observed=True)
                        .h.mean().reset_index())
            a[f"br_{src}_to_{dst}_mean"] = bb.groupby("well_id", observed=True).h.mean()
        a[f"n_exit_{src}"] = n
        if min_support:
            thin = a[f"n_exit_{src}"] < min_support
            a.loc[thin, [c for c in a.columns if c.startswith("br_")]] = np.nan
        parts.append(a)

    # ---- track block ------------------------------------------------------
    rgt = list(RGT_COLS)
    a3 = T.groupby("well_id")[list(TRK_Q3)].agg(MOMS)
    a3.columns = [f"trk_{q}_{SHORT[m]}" for q, m in a3.columns]
    parts.append(a3)

    a_rg = T.groupby("well_id")[rgt].agg(MOMS)
    a_rg.columns = [f"{q}_{SHORT[m]}" for q, m in a_rg.columns]
    parts.append(a_rg)

    a1 = T.groupby("well_id")[list(TRK_Q1)].mean()
    a1.columns = [f"trk_{c}_mean" for c in a1.columns]
    parts.append(a1)

    a1b = T.groupby("well_id")[["rgT_fraclow_T1"]].mean()
    a1b.columns = ["rgT_fraclow_T1_mean"]
    parts.append(a1b)

    # ---- support counts ---------------------------------------------------
    sup = pd.DataFrame({"n_trk": T.groupby("well_id").size()})
    for c in rgt:
        sup["n_" + c.replace("rgT_logRg_", "trk_")] = (
            T.groupby("well_id")[c].count())
    parts.append(sup)

    out = pd.concat(parts, axis=1).sort_index()
    out.index.name = "well_id"
    return out.reset_index()


# ==========================================================================
# stage 3 -- covariates and metadata
# ==========================================================================
def covariates(root: Path, R: pd.DataFrame, T: pd.DataFrame,
               window: str = "t0") -> pd.DataFrame:
    root = Path(root)
    mov = pd.read_csv(root / "metadata" / "movies.csv")
    wells = pd.read_csv(root / "metadata" / "wells.csv")
    trk = pd.read_parquet(root / "tables" / "tracks_all.parquet",
                          columns=["track_id", "n_gaps", "duration_s"])

    bad = set(mov.loc[~mov.qc_pass.astype(bool), "movie_id"])
    m = mov[(mov.acq_window == window) & (~mov.movie_id.isin(bad))].copy()
    # TWO density-like quantities, because they are not the same measurement.
    # spots-per-frame counts particle-FRAMES, so it rises both when more
    # particles are bound and when each stays visible longer -- and it is
    # mostly the latter (Wuhan is 4.5x in spots/frame but only ~1.3x in
    # distinct particles, the difference being ~3x longer residence in the
    # HiLo slab).  Distinct track starts per area per time is the particle-
    # NUMBER half.  Neither is a motion observable, so both are covariates.
    m["dens"] = m.n_spots / m.last_frame_with_track       # particle-frames per frame
    m["flux"] = (m.n_tracks / (FOV_UM2 * 1e-6)            # track starts per mm^2 per s
                 / (m.last_frame_with_track * m.frame_interval_s))

    g = m.groupby("well_id")
    cov = pd.DataFrame({
        "cov_logdens": np.log10(g.dens.mean()),
        "cov_logflux": np.log10(g.flux.mean()),
        "cov_frame_interval_s": g.frame_interval_s.mean(),
        "cov_frame_interval_cv": g.frame_interval_s.std() / g.frame_interval_s.mean(),
        "cov_exposure_ms": g.exposure_ms.mean(),
        "cov_n_movies": g.size(),
    })
    cov["cov_frame_interval_cv"] = cov.cov_frame_interval_cv.fillna(0.0)

    gp = T[["track_id", "well_id"]].merge(trk, on="track_id", how="left")
    gg = gp.groupby("well_id")[["n_gaps", "duration_s"]].sum()
    cov["cov_ngaps_per_s"] = gg.n_gaps / gg.duration_s
    cov["cov_n_tracks"] = T.groupby("well_id").size()
    # share of runs that end with their track, i.e. were never seen to exit.
    # br_* is estimated on the complement, so this bounds how selected it is.
    cov["cov_frac_runs_censored"] = R.groupby("well_id")["to"].apply(
        lambda v: float(v.isna().mean()))
    # the discarded branch, kept as a DIAGNOSTIC: of the exits we did see,
    # the share DC-MSS could not label.  A detector-quality number, not a
    # motion observable -- which is why it is a cov_ and not a feature.
    _e = R[R["to"].notna()]
    cov["cov_frac_exits_unclassified"] = _e.groupby("well_id")["to"].apply(
        lambda v: float((v == "unclassified").mean()))

    w = wells.set_index("well_id")
    cov["cov_inoculum_uL"] = w.inoculum_uL
    meta = pd.DataFrame({
        "cell_line": w.cell_line, "virus": w.virus, "variant": w.variant,
        "virus_state": w.virus_state, "replicate": w.replicate,
        "well_number": w.well_number, "folder": w.folder,
    })
    # the 4-level experimental condition.  wells.csv `virus` is the SPECIES and
    # collapses Wuhan with Omicron, and NL63 active with inactive.
    meta["condition"] = [f"NL63 {s}" if v == "NL63" else v
                         for v, s in zip(w.variant, w.virus_state)]

    out = meta.join(cov)
    out.index.name = "well_id"
    return out.reset_index()


def assemble(root: Path, window: str = "t0", limit: int | None = None,
             weighting: str = "segment", verbose: bool = True):
    S, R, T = build_units(root, window, limit=limit, verbose=verbose)
    F = collapse(S, R, T, weighting=weighting)
    C = covariates(root, R, T, window=window)
    out = C.merge(F, on="well_id", how="inner")
    return out, S, R, T


# ==========================================================================
def feature_columns(df: pd.DataFrame) -> list[str]:
    """The candidate features: not metadata, not a covariate, not a support count."""
    return [c for c in df.columns
            if c not in NONFEAT
            and not c.startswith(("cov_", "n_seg_", "n_run_", "n_exit_", "n_trk"))]


# constants that change the VALUES in the tables, as opposed to which
# columns are selected.  check_constants.py perturbs the first four.
VALUE_CONSTANTS = ("MIN_SEG_POINTS", "FRAC_DISTINCT_MIN", "RG_LOW_UM",
                   "MIN_SUPPORT", "SPEED_LAG_S", "RG_T_S", "SIGMA_UM",
                   "RMST_TAU_S", "TRUNC_FRAME",
                   "CI_LABELS", "CLASSES", "DESTS", "MOMS")


def write_provenance(outdir: Path, window: str, feats: list[str],
                     want_all: bool, tables: dict[str, list[str]],
                     compact: list[str] | None = None) -> dict:
    """A sidecar saying which pipeline produced these tables.

    Two runs with different constants, or a different KEEP tuple, give
    different numbers under the same file names.  `pipeline_id` is a short
    hash over this file's source, the value constants and the selected
    columns, so a stale CSV can be told from a current one by comparing one
    string.  No timestamp and no absolute path go in, so a rerun on the same
    dataset reproduces this file byte for byte like the others.

    The id covers this file's whole source, so a comment-only edit bumps it
    too.  That is the safe direction: a changed id means "re-run and compare",
    never "the numbers are fine".
    """
    src = Path(__file__).resolve().read_bytes()
    consts = {k: list(v) if isinstance(v, tuple) else v
              for k, v in ((c, globals()[c]) for c in VALUE_CONSTANTS)}
    body = {
        "window": window,
        "columns": "all candidates" if want_all else "selected",
        "n_features": len(feats),
        "features": list(feats),
        "n_features_compact": len(compact or []),
        "features_compact": list(compact or []),
        "value_constants": consts,
        "source_sha256": hashlib.sha256(src).hexdigest(),
        "tables": {n: len(c) for n, c in tables.items()},
    }
    body["pipeline_id"] = hashlib.sha256(
        json.dumps(body, sort_keys=True).encode()).hexdigest()[:12]
    dest = outdir / f"provenance_{window}.json"
    dest.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n")
    return body


def main() -> None:
    args = sys.argv[1:]
    root = Path(next((a for a in args if not a.startswith("--")),
                     DATASET_DEFAULT)).resolve()
    window = set_window(next((a.split("=", 1)[1] for a in args
                              if a.startswith("--window=")), "t0"))
    limit = next((int(a.split("=", 1)[1]) for a in args if a.startswith("--movies=")), None)
    want_all = "--all" in args or not KEEP
    outdir = Path(next((a.split("=", 1)[1] for a in args if a.startswith("--outdir=")),
                       RESULTS / window))

    if not root.exists():
        sys.exit(f"dataset root not found: {root}")

    t0 = time.time()
    out, S, R, T = assemble(root, window=window, limit=limit)
    outdir.mkdir(parents=True, exist_ok=True)

    cand = feature_columns(out)
    feats = cand if want_all else [c for c in KEEP]
    missing = [c for c in feats if c not in out.columns]
    if missing:
        sys.exit(f"KEEP names {len(missing)} columns this build does not produce, "
                 f"e.g. {missing[:3]} -- rerun select_features.py")

    meta_cols = [c for c in NONFEAT if c in out.columns]
    meta_cols += [c for c in META_EXTRA if c in out.columns]
    cov_cols = ["well_id"] + [c for c in out.columns
                              if c not in meta_cols and c not in cand]

    compact = [c for c in KEEP_COMPACT if c in out.columns]
    missing_c = [c for c in KEEP_COMPACT if c not in out.columns]
    if missing_c:
        sys.exit(f"KEEP_COMPACT names {len(missing_c)} columns this build does "
                 f"not produce, e.g. {missing_c[:3]} -- rerun select_features.py")

    tables = {
        f"features_{window}_per_well.csv": ["well_id"] + feats,
        f"features_{window}_compact_per_well.csv": ["well_id"] + compact,
        f"metadata_{window}_per_well.csv": meta_cols,
        f"covariates_{window}_per_well.csv": cov_cols,
    }
    for name, cols in tables.items():
        out[cols].round(6).to_csv(outdir / name, index=False)
        print(f"  {name:36s} {len(out)} x {len(cols)}")

    prov = write_provenance(outdir, window, feats, want_all, tables,
                            compact=compact)
    print(f"  {('provenance_' + window + '.json'):36s} "
          f"pipeline_id {prov['pipeline_id']}")

    print(f"\nwrote {len(tables)} tables to {outdir}")
    print(f"  {len(feats)} features ({'ALL candidates' if want_all else 'selected'}), "
          f"{len(compact)} compact, "
          f"{len(meta_cols)-1} metadata, {len(cov_cols)-1} covariate/support columns")
    print(f"  {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
