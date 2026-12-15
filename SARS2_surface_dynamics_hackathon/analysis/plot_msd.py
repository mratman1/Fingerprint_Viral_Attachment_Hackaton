"""MSD vs lag time, one figure per virus x cell line, one line per replicate.

Reads analysis/msd/msd_per_movie.parquet (written by compute_msd.py) and, for
each cell line x virus condition, draws the ensemble MSD of each replicate.

Frame intervals differ between movies (and between acquisition windows of the
same well), so curves cannot be pooled by lag in *frames*.  Each movie's curve
is interpolated in log-log onto a common time grid and the replicate curve is
the pair-count-weighted mean of those curves; individual movies are drawn faintly
behind it.

Run:  python plot_msd.py [--group replicate|well_id] [--out msd]
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
MSD_FILE = HERE / "msd" / "msd_per_movie.parquet"

SERIES = ["#257de0", "#f47230", "#00b894"]  # validated categorical slots 1-3
# light tints of the same hues, for the individual movies behind each average
FAINT_SERIES = ["#a8c9ef", "#fac4a3", "#9ae3d2"]
TEXT = "#191919"
TEXT_2 = "#666666"
MIN_PAIRS = 100  # drop lags of a movie with too few displacement pairs


def condition_label(variant: str, state: str) -> str:
    if isinstance(state, str) and state not in ("na", "nan"):
        return f"{variant} ({state})"
    return variant


def movie_curves(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Per-movie MSD curves, cleaned of under-sampled lags."""
    d = df[(df.n_pairs >= MIN_PAIRS) & df.msd.notna() & (df.msd > 0)]
    return {mid: g.sort_values("lag_s") for mid, g in d.groupby("movie_id")}


def pooled_curve(curves: list[pd.DataFrame], grid: np.ndarray) -> np.ndarray:
    """Pair-count-weighted mean of log-log-interpolated movie curves.

    A grid point is left empty unless at least half of the movies reach it, so
    the curve never runs on the one movie with the longest frame interval.
    """
    num = np.zeros_like(grid)
    den = np.zeros_like(grid)
    n_contrib = np.zeros_like(grid)
    for c in curves:
        t, m, w = c.lag_s.to_numpy(), c.msd.to_numpy(), c.n_pairs.to_numpy(float)
        inside = (grid >= t[0]) & (grid <= t[-1])
        if not inside.any():
            continue
        mi = 10 ** np.interp(np.log10(grid[inside]), np.log10(t), np.log10(m))
        wi = np.interp(grid[inside], t, w)
        num[inside] += wi * mi
        den[inside] += wi
        n_contrib[inside] += 1
    out = np.full_like(grid, np.nan)
    ok = (den > 0) & (n_contrib >= max(1, 0.5 * len(curves)))
    out[ok] = num[ok] / den[ok]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="replicate", help="column drawn as one line per value")
    ap.add_argument("--out", default="msd", help="output sub-folder of analysis/")
    args = ap.parse_args()

    df = pd.read_parquet(MSD_FILE)
    df["condition"] = [condition_label(v, s) for v, s in zip(df.variant, df.virus_state)]
    out_dir = HERE / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    combos = list(df[["cell_line", "condition"]].drop_duplicates()
                  .sort_values(["cell_line", "condition"]).itertuples(index=False))

    written = []
    for cell_line, condition in combos:
        sub = df[(df.cell_line == cell_line) & (df.condition == condition)]
        groups = sorted(sub[args.group].unique())

        fig, ax = plt.subplots(figsize=(6.4, 5.0), dpi=200)
        all_t, first_y = [], []

        for i, gname in enumerate(groups):
            color = SERIES[i % len(SERIES)]
            curves = list(movie_curves(sub[sub[args.group] == gname]).values())
            if not curves:
                continue
            for c in curves:  # individual movies, recessive, same hue as their average
                ax.plot(c.lag_s, c.msd, color=FAINT_SERIES[i % len(FAINT_SERIES)],
                        lw=0.6, alpha=0.75, zorder=1)
            lo = min(c.lag_s.iloc[0] for c in curves)
            hi = max(c.lag_s.iloc[-1] for c in curves)
            grid = np.logspace(np.log10(lo), np.log10(hi), 60)
            pooled = pooled_curve(curves, grid)
            n_tracks = int(sub[(sub[args.group] == gname) & (sub.lag_frames == 1)].n_tracks.sum())
            ax.plot(grid, pooled, color=color, lw=2.0, zorder=3,
                    label=f"{gname}  ({len(curves)} movies, {n_tracks} tracks)")
            ok = ~np.isnan(pooled)
            if ok.any():  # direct label at the end of the line
                ax.annotate(str(gname), (grid[ok][-1], pooled[ok][-1]),
                            xytext=(5, 0), textcoords="offset points",
                            color=TEXT, fontsize=9, va="center")
                first_y.append(pooled[ok][0])
            all_t += [lo, hi]

        if all_t and first_y:  # slope-1 guide: free diffusion
            t0, t1 = min(all_t), max(all_t)
            y0 = float(np.median(first_y))
            ax.plot([t0, t1], [y0, y0 * t1 / t0], ls=(0, (4, 3)), lw=1.0,
                    color=TEXT_2, alpha=0.7, zorder=2)
            ax.annotate("slope 1 (free diffusion)", (t1, y0 * t1 / t0),
                        xytext=(-4, -10), textcoords="offset points",
                        ha="right", color=TEXT_2, fontsize=8)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("lag time $\\tau$ (s)", color=TEXT)
        ax.set_ylabel("MSD ($\\mu$m$^2$)", color=TEXT)
        ax.set_title(f"{cell_line} — {condition}", color=TEXT, fontsize=12, loc="left")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("black")
        ax.tick_params(colors="black", labelcolor=TEXT, labelsize=9, which="both")
        if len(groups) > 1:
            ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=TEXT)
        fig.text(0.01, 0.005, "thin pale lines: individual movies, coloured by replicate", fontsize=7, color=TEXT_2)
        fig.tight_layout()

        stem = re.sub(r"[^A-Za-z0-9]+", "_", f"msd_{cell_line}_{condition}").strip("_")
        dest = out_dir / f"{stem}.png"
        fig.savefig(dest, facecolor="white")
        plt.close(fig)
        written.append(dest)
        print(f"wrote {dest}")

    # combined overview: the same panels on shared axes
    ncol = 4
    nrow = int(np.ceil(len(combos) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 3.4 * nrow), dpi=180,
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, (cell_line, condition) in zip(axes, combos):
        sub = df[(df.cell_line == cell_line) & (df.condition == condition)]
        for i, gname in enumerate(sorted(sub[args.group].unique())):
            curves = list(movie_curves(sub[sub[args.group] == gname]).values())
            if not curves:
                continue
            for c in curves:
                ax.plot(c.lag_s, c.msd, color=FAINT_SERIES[i % len(FAINT_SERIES)],
                        lw=0.5, alpha=0.7, zorder=1)
            lo = min(c.lag_s.iloc[0] for c in curves)
            hi = max(c.lag_s.iloc[-1] for c in curves)
            grid = np.logspace(np.log10(lo), np.log10(hi), 60)
            ax.plot(grid, pooled_curve(curves, grid), color=SERIES[i % len(SERIES)],
                    lw=1.8, zorder=3, label=str(gname))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{cell_line} — {condition}", fontsize=10, loc="left", color=TEXT)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("black")
        ax.tick_params(colors="black", labelcolor=TEXT, labelsize=8, which="both")
        ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=TEXT)
    for ax in axes[len(combos):]:
        ax.set_visible(False)
    for ax in axes:
        ax.set_xlabel("lag time $\\tau$ (s)", color=TEXT, fontsize=9)
    for ax in axes[::ncol]:
        ax.set_ylabel("MSD ($\\mu$m$^2$)", color=TEXT, fontsize=9)
    fig.suptitle("Ensemble MSD per condition, one line per replicate "
                 "(thin pale lines: individual movies)", fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    dest = out_dir / "msd_overview.png"
    fig.savefig(dest, facecolor="white")
    plt.close(fig)
    print(f"wrote {dest}")
    print(f"{len(written) + 1} figures in {out_dir}")


if __name__ == "__main__":
    main()
