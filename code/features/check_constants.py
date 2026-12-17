"""
Do the kept features survive the constants make_features.py had to pick?

    python3 -I check_constants.py <dataset_root> [--window=t0]

select_features.py asks whether a feature is MEASURABLE, and its own test 4
asks whether its membership survives the selection thresholds.  Neither
touches a different and more consequential question: the feature VALUES
themselves depend on constants at the top of make_features.py -- a segment
length floor, a QC cut, a support floor, the radius that defines the
low-mobility population.  Those are judgement calls, and a reader is entitled
to ask what the answer would have been with other ones.

This script recomputes every KEEP feature with each constant perturbed and
reports the Spearman correlation across the 23 wells against the shipped
values.  The features are only ever used comparatively, so the question is
never "did the number move" -- it is "did the wells keep their order".
rho = 1.000 means the ordering is untouched.  Below ~0.95 the constant is
part of the feature's definition and must be defended, not just declared.

Runtime ~4 min: the perturbations marked RAW re-read the spot files, which
is a full pass each (~40 s).  The rest reuse ./cache (run select_features.py
first, or pass --rebuild here).

Not perturbed, and why:
  SPEED_LAG_S   no speed feature survived selection, so it reaches nothing.
  RG_T_S        changing the observation times does not perturb these
                features, it defines different ones; there is no baseline to
                correlate against.
  the C+I merge, the run-fusion rule
                structural conventions of the project, not tunable constants.
"""
from __future__ import annotations

import contextlib
import io
import re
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

CACHE = HERE.parents[1] / "cache"
RESULTS = HERE.parents[1] / "results"   # <repo>/results/<window>/

# The horizons, halved and doubled -- the one perturbation that is itself
# window-dependent, because it has to stay inside what each window supports.
# At t0, 2x CI still leaves the thinnest well runs at risk and 0.5x still
# lets `directed` see exits (below ~0.3 s it would not).  The 30min window
# holds a fifth of the movies, so its own tau is smaller and so is the range
# around it.
RMST_PERTURB_BY_WINDOW = {
    "t0":    ({"CI": 2.5, "free": 1.0, "directed": 0.35},
              {"CI": 10.0, "free": 4.0, "directed": 0.6}),
    "30min": ({"CI": 1.0, "free": 1.0, "directed": 0.45},
              {"CI": 3.0, "free": 3.0, "directed": 0.6}),
}


def perturbations(window: str):
    """The constants to perturb: name, mf attribute, values, how to recompute."""
    return [
        ("MIN_SEG_POINTS",    "MIN_SEG_POINTS",    (4, 6),       "RAW"),
        ("FRAC_DISTINCT_MIN", "FRAC_DISTINCT_MIN", (0.08, 0.15), "RAW"),
        ("RG_LOW_UM",         "RG_LOW_UM",         (0.08, 0.12), "trk"),
        ("MIN_SUPPORT",       "MIN_SUPPORT",       (40, 60),     "support"),
        ("RMST_TAU_S",        "RMST_TAU_S",
         RMST_PERTURB_BY_WINDOW[window],                         "recollapse"),
        ("TRUNC_FRAME",       "TRUNC_FRAME",       (2,),         "RAW"),
    ]


RHO_WARN = 0.95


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


def rename_to_baseline(cols, base_cols) -> dict:
    """Map run_rmst_CI_T2p5 -> run_rmst_CI_T5, i.e. onto the shipped name."""
    pat = re.compile(r"(run_(?:rmst|surv)_[A-Za-z]+)_T[0-9p]+$")
    stem = {}
    for b in base_cols:
        m = pat.match(b)
        if m:
            stem[m.group(1)] = b
    out = {}
    for c in cols:
        m = pat.match(c)
        if m and m.group(1) in stem and c != stem[m.group(1)]:
            out[c] = stem[m.group(1)]
    return out


def quiet_build(root: Path, window: str):
    """build_units without its progress report."""
    with contextlib.redirect_stdout(io.StringIO()):
        return mf.build_units(root, window)


def main() -> None:
    args = sys.argv[1:]
    root = Path(next((a for a in args if not a.startswith("--")),
                     "../../SARS2_surface_dynamics_hackathon")).resolve()
    window = mf.set_window(next((a.split("=", 1)[1] for a in args
                                 if a.startswith("--window=")), "t0"))
    rebuild = "--rebuild" in args
    t_start = time.time()

    paths = {k: CACHE / f"units_{window}_{k}.parquet"
             for k in ("seg", "run", "trk")}
    if not rebuild and all(p.exists() for p in paths.values()):
        print(f"baseline from {CACHE}/")
        S0 = pd.read_parquet(paths["seg"])
        R0 = pd.read_parquet(paths["run"])
        T0 = pd.read_parquet(paths["trk"])
        if "run_id" in R0.columns:
            R0 = R0.set_index("run_id")
    else:
        print("baseline: building unit tables from the dataset")
        S0, R0, T0 = quiet_build(root, window)

    F0 = mf.collapse(S0, R0, T0).set_index("well_id")
    # the union of both shipped sets: the compact one is not a subset
    wanted = list(mf.KEEP) + [f for f in mf.KEEP_COMPACT if f not in mf.KEEP]
    keep = [f for f in wanted if f in F0.columns]
    missing = [f for f in wanted if f not in F0.columns]
    if missing:
        print(f"WARNING: {len(missing)} KEEP features absent: {missing}")
    print(f"baseline: {len(S0)} segments, {len(T0)} tracks, {len(F0)} wells, "
          f"{len(keep)} kept features "
          f"({len(mf.KEEP)} main + {len(keep)-len(mf.KEEP)} compact-only)\n")

    out = {}
    for name, attr, values, how in perturbations(window):
        old = getattr(mf, attr)
        for v in values:
            label = (f"{name}={'/'.join(str(v[c]) for c in mf.CLASSES)}"
                     if isinstance(v, dict) else f"{name}={v}")
            t = time.time()
            setattr(mf, attr, v)
            try:
                if how == "RAW":
                    S, R, T = quiet_build(root, window)
                    F = mf.collapse(S, R, T)
                elif how == "trk":
                    # RG_LOW_UM only enters through this one derived column.
                    # The mask matters: fraclow is the fraction of the tracks
                    # that REACH T=1 s, so tracks that never do stay NaN and
                    # must not silently become zeros.
                    T = T0.copy()
                    T["rgT_fraclow_T1"] = (
                        T["rgT_logRg_T1"] < np.log10(v)).astype(float)
                    T.loc[T["rgT_logRg_T1"].isna(), "rgT_fraclow_T1"] = np.nan
                    F = mf.collapse(S0, R0, T)
                elif how == "support":
                    F = mf.collapse(S0, R0, T0, min_support=v)
                else:                       # module constant read by collapse
                    F = mf.collapse(S0, R0, T0)
                    # The horizon is IN the column name, so a different tau
                    # yields differently-named columns.  Rename them back so
                    # the comparison is positional: "what if we had picked
                    # another tau", not "is this column missing".
                    F = F.rename(columns=rename_to_baseline(F.columns,
                                                            F0.columns))
            finally:
                setattr(mf, attr, old)
            F = F.set_index("well_id").reindex(F0.index)
            out[label] = pd.Series(
                {f: spearman(F0[f], F[f]) if f in F.columns else np.nan
                 for f in keep})
            print(f"  {label:<26} {time.time()-t:5.1f}s", flush=True)

    D = pd.DataFrame(out)
    D.index.name = "feature"
    outdir = Path(next((a.split("=", 1)[1] for a in args
                        if a.startswith("--outdir=")), RESULTS / window))
    outdir.mkdir(parents=True, exist_ok=True)
    dest = outdir / f"constant_sensitivity_{window}.csv"
    D.round(4).to_csv(dest)

    pd.set_option("display.width", 200)
    print(f"\n{'='*94}")
    print("Spearman across wells, perturbed vs shipped.  1.000 = well "
          "ordering unchanged.")
    print(f"{'='*94}")
    print(D.round(3).to_string())

    print(f"\n{'='*94}\nper-constant summary\n{'='*94}")
    summary = pd.DataFrame({
        "min_rho": D.min(),
        "median_rho": D.median(),
        f"n_below_{RHO_WARN}": (D < RHO_WARN).sum(),
        "n_undefined": D.isna().sum(),
    })
    print(summary.round(3).to_string())

    flagged = sorted({f for c in D.columns for f in D.index
                      if D.loc[f, c] < RHO_WARN})
    print()
    if flagged:
        print(f"{len(flagged)} feature(s) below rho = {RHO_WARN} somewhere -- "
              "the constant is part of the definition:")
        for f in flagged:
            worst = D.loc[f].idxmin()
            print(f"  {f}  worst {D.loc[f, worst]:.3f} at {worst}")
    else:
        print(f"No kept feature falls below rho = {RHO_WARN} under any "
              "perturbation.")
    print(f"\nwrote {dest}\n{time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
