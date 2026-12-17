"""One simple number straight from the raw trajectories, per condition.

    python trajectory_msd.py                       # finds the dataset itself
    python trajectory_msd.py --metric fracfree     # the free-state version
    python trajectory_msd.py /path/to/SARS2_surface_dynamics_hackathon

Two metrics, same bar-with-dots plot:

  msd       (default) each track's MSD at the last lag it supports, averaged
            over the well. Read the caveat below before using it.
  fracfree  the fraction of each track's time spent in the DC-MSS free state,
            averaged over the well. No lag, so none of the caveat applies.

For every track: its mean squared displacement at the last lag it supports.
For every well: the mean of that over its tracks. The plot is one bar per
condition with one dot per well, so the bar is the claim and the dots are the
evidence for it -- if the dots of one condition are spread wider than the gap
between two bars, the bars are not telling you anything.

Unlike the other three scripts this one reads the spot files, not a feature
table, so it is independent of the feature pipeline.

WHAT "FINAL" MEANS, AND WHY IT IS AWKWARD
-----------------------------------------
A track's MSD curve ends where the track does, and tracks here run from 33 to
1810 frames. Taking each track's own last lag therefore compares a 1 s lag in
one track with a 20 s lag in another, and MSD grows with lag -- so the number
partly measures how long the tracks happened to be. The default follows the
usual convention and takes the last lag at a quarter of the track's span, which
keeps at least ~3/4 of the displacement pairs and so stays reasonably stable,
but it does not fix the comparability problem.

    --lag-s 1.0     use ONE fixed lag for every track instead, which is
                    comparable across tracks and wells; tracks too short for
                    it are dropped

Three-quarters of the tracks have gaps, so positions are placed on a regular
frame grid and missing frames are skipped pairwise rather than assumed
contiguous.

Writes results/feature_analysis/trajectories/ and prints the per-well table.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

# The repo runs these with `python3 -I`, which drops the script's own folder
# from sys.path. Put it back, so `common` resolves -- and only it.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import FAINT, MARKER, OUT, TEXT, TEXT_2, VIRUS
HERE = Path(__file__).resolve().parent


def find_dataset():
    for base in [HERE, *HERE.parents]:
        cand = base / "SARS2_surface_dynamics_hackathon"
        if (cand / "wells").is_dir():
            return cand
    raise SystemExit("could not find SARS2_surface_dynamics_hackathon above " + str(HERE))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path, nargs="?", default=None,
                   help="dataset root; found automatically if omitted")
    p.add_argument("--metric", choices=["msd", "fracfree"], default="msd",
                   help="msd (default): mean final-lag MSD of the raw tracks. "
                        "fracfree: mean fraction of each track's time spent in "
                        "the DC-MSS free state")
    p.add_argument("--window", default="t0",
                   help="acquisition window to use (default t0, as the feature "
                        "tables do)")
    p.add_argument("--min-spots", type=int, default=10,
                   help="drop tracks shorter than this many localisations")
    p.add_argument("--max-lag-frac", type=float, default=0.25,
                   help="the final lag, as a fraction of the track's span "
                        "(default 0.25)")
    p.add_argument("--lag-s", type=float, default=None,
                   help="instead, one fixed lag in seconds for every track")
    p.add_argument("--out", type=Path, default=OUT)
    return p.parse_args()


def virus_of(text):
    """Virus from the metadata's own words.

    Not common.virus_of: that one reads a `condition` string, where the virus
    is named outright. Here the words are `variant` + `virus_state`, in which
    the ancestral strain is never called "Wuhan".
    """
    t = text.lower()
    if "nl63" in t:
        return "NL63"
    return "Omicron" if "omicron" in t else "Wuhan"


def track_msd(frames, x, y, frac, fixed_lag):
    """MSD of one track at its final lag, gaps handled pairwise.

    Positions go onto a regular frame grid with gaps left as NaN, so a pair of
    frames n apart is only used when both of them actually exist. Returns
    (msd, lag_in_frames), or (nan, 0) when no pair survives.
    """
    f0 = frames[0]
    span = frames[-1] - f0 + 1
    X = np.full(span, np.nan)
    Y = np.full(span, np.nan)
    idx = frames - f0
    X[idx], Y[idx] = x, y

    n = fixed_lag if fixed_lag else max(1, int(frac * (span - 1)))
    if n >= span:
        return np.nan, 0
    d = (X[n:] - X[:-n]) ** 2 + (Y[n:] - Y[:-n]) ** 2
    ok = ~np.isnan(d)
    return (d[ok].mean(), n) if ok.any() else (np.nan, 0)


def well_values(root, window, min_spots, frac, lag_s):
    """Walk the wells, return one row per well plus what it was built from."""
    rows, n_movies = [], 0
    for folder in sorted((root / "wells").iterdir()):
        # each well folder carries its own movies.csv, so no name matching is
        # needed -- source_well_folder holds the original acquisition name, not
        # this folder's
        if not folder.is_dir() or not (folder / "movies.csv").exists():
            continue
        mov = pd.read_csv(folder / "movies.csv")
        here = mov[(mov.acq_window == window) & mov.qc_pass.astype(bool)]
        if here.empty:
            continue
        n_movies += len(here)
        vals, lags, kept, dropped = [], [], 0, 0
        for _, mv in here.iterrows():
            f = folder / "spots" / f"{mv.movie_id}.parquet"
            if not f.exists():
                continue
            d = pd.read_parquet(f, columns=["track_id", "frame", "x", "y"])
            d = d.sort_values(["track_id", "frame"])
            cut = np.flatnonzero(d.track_id.values[1:] != d.track_id.values[:-1]) + 1
            fixed = int(round(lag_s / mv.frame_interval_s)) if lag_s else None
            for fr, xx, yy in zip(np.split(d.frame.values, cut),
                                  np.split(d.x.values, cut),
                                  np.split(d.y.values, cut)):
                if len(fr) < min_spots:
                    dropped += 1
                    continue
                v, n = track_msd(fr, xx, yy, frac, fixed)
                if np.isnan(v):
                    dropped += 1
                    continue
                vals.append(v)
                lags.append(n * mv.frame_interval_s)
                kept += 1
        if not vals:
            continue
        one = here.iloc[0]
        rows.append({
            "well_id": one.well_id, "cell_line": one.cell_line,
            "variant": one.variant, "virus_state": one.virus_state,
            "n_movies": len(here), "n_tracks": kept, "n_dropped": dropped,
            "median_lag_s": float(np.median(lags)),
            "msd_final": float(np.mean(vals)),
        })
        print(f"  {one.well_id:18s} {kept:6d} tracks   "
              f"MSD {rows[-1]['msd_final']:8.3f} um^2   "
              f"median lag {rows[-1]['median_lag_s']:6.2f} s")
    print(f"{n_movies} movies in window '{window}' passing QC, "
          f"{len(rows)} wells")
    return pd.DataFrame(rows)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("black")
    ax.tick_params(colors="black", labelcolor=TEXT, labelsize=14,
                   width=1.4, length=6)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(1.4)


def well_fracfree(root, window, min_spots):
    """Fraction of each track's time spent in the free state, per well.

    DC-MSS has already cut every track into segments and labelled each one
    immobile / confined / free / directed, and tracks.parquet carries the
    resulting per-track fractions (All analysis, class_final). frac_free is the
    share of the track's localisations that fall in free segments; since frames
    are evenly spaced that is the share of its time. The five fractions,
    unclassified included, sum to exactly 1, so no renormalising is needed.

    This reproduces trk_fracfree_mean in the colleagues' feature table to
    within 0.004 per well.
    """
    rows, n_movies = [], 0
    for folder in sorted((root / "wells").iterdir()):
        if not folder.is_dir() or not (folder / "tracks.parquet").exists():
            continue
        mov = pd.read_csv(folder / "movies.csv")
        here = mov[(mov.acq_window == window) & mov.qc_pass.astype(bool)]
        if here.empty:
            continue
        n_movies += len(here)
        t = pd.read_parquet(folder / "tracks.parquet")
        t = t[t.movie_id.isin(set(here.movie_id)) & (t.n_spots >= min_spots)]
        if t.empty:
            continue
        rows.append({
            "well_id": t.well_id.iloc[0], "cell_line": t.cell_line.iloc[0],
            "variant": t.variant.iloc[0], "virus_state": t.virus_state.iloc[0],
            "n_movies": len(here), "n_tracks": len(t),
            "frac_unclassified": float(t.frac_unclassified.mean()),
            "value": float(t.frac_free.mean()),
        })
        print(f"  {rows[-1]['well_id']:18s} {len(t):6d} tracks   "
              f"free fraction {rows[-1]['value']:.3f}")
    print(f"{n_movies} movies in window '{window}' passing QC, {len(rows)} wells")
    return pd.DataFrame(rows)


def main():
    a = parse_args()
    root = a.root or find_dataset()
    if a.metric == "fracfree":
        w = well_fracfree(root, a.window, a.min_spots)
        label = "mean fraction of time in the free state"
        fname = "fraction_free.png"
    else:
        w = well_values(root, a.window, a.min_spots, a.max_lag_frac, a.lag_s)
        w = w.rename(columns={"msd_final": "value"})
        label = "mean final MSD per well  (µm²)"
        fname = "trajectory_msd.png"
    if w.empty:
        raise SystemExit("no wells found")

    w["virus"] = [virus_of(f"{r.variant} {r.virus_state}") for r in w.itertuples()]
    w["inactive"] = w.virus_state.astype(str).str.contains("inact", case=False)
    w["condition"] = (w.cell_line + " — " + w.variant
                      + np.where(w.inactive, " inactive", ""))

    if a.metric == "msd" and a.lag_s is None:
        # the warning this script owes you: if wells with longer tracks score
        # higher, part of the ranking is track length, not motion
        rk = lambda v: pd.Series(v).rank().to_numpy()
        rho = float(np.corrcoef(rk(w.value), rk(w.median_lag_s))[0, 1])
        print(f"\nrank correlation between a well's MSD and its median lag: "
              f"{rho:+.3f}")
        if abs(rho) > 0.3:
            print("  ^ the final lag differs between wells "
                  f"({w.median_lag_s.min():.2f}-{w.median_lag_s.max():.2f} s) and "
                  "tracks that last\n    longer reach a larger MSD, so this "
                  "ranking is partly track length.\n    Re-run with --lag-s to "
                  "compare every track at the same lag.")

    order = (w.groupby("condition").value.mean()
             .sort_values(ascending=False).index.tolist())
    print("\nper condition (mean over wells, dots on the plot are the wells):")
    print(w.groupby("condition").value.agg(["count", "mean", "std"])
          .reindex(order).round(3).to_string())

    out = a.out / "trajectories"
    out.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(13, 8))
    rng = np.random.default_rng(0)
    for i, cond in enumerate(order):
        g = w[w.condition == cond]
        c = VIRUS[g.virus.iloc[0]]
        hollow = bool(g.inactive.iloc[0])
        ax.bar(i, g.value.mean(), width=0.62, zorder=1,
               facecolor="white" if hollow else c, edgecolor=c, linewidth=2.4,
               alpha=1.0 if hollow else 0.35)
        # SD across wells, not across tracks: the well is the unit. With only
        # two wells (both LLC NL63 arms) an SD is barely an estimate -- the
        # dots are the honest display there.
        sd = g.value.std(ddof=1)
        if len(g) > 1:
            ax.errorbar(i, g.value.mean(), yerr=sd, fmt="none", ecolor=c,
                        elinewidth=2.4, capsize=9, capthick=2.4, zorder=2)
        ax.scatter(i + rng.uniform(-0.13, 0.13, len(g)), g.value,
                   marker=MARKER[g.cell_line.iloc[0]], s=190, zorder=3,
                   facecolor="white" if hollow else c, edgecolor=c, linewidth=2.4)
    ax.set_xticks(range(len(order)))
    # "(ancestral)" is long enough to collide with its neighbours at this size
    ax.set_xticklabels([c.replace(" — ", "\n").replace(" (ancestral)", "")
                        for c in order], fontsize=16)
    ax.set_ylabel(label, color=TEXT, fontsize=17)
    ax.legend(handles=[Line2D([], [], ls="", marker=mk, ms=13, color=TEXT_2, label=c)
                       for c, mk in MARKER.items()]
                      + [Line2D([], [], ls="", marker="o", ms=13, mfc="white",
                                mec=TEXT_2, mew=2.4, color="none",
                                label="inactivated")],
              frameon=False, fontsize=14, labelcolor=TEXT)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / fname, facecolor="white", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {fname} to {out}")


if __name__ == "__main__":
    main()
