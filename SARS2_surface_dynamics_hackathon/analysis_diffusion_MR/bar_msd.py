"""MSD at a fixed lag time, per cell line x virus condition, one point per well.

"Final" MSD cannot be read at the last lag of each movie: movies have different
frame intervals, so lag 50 is 0.99 s in one movie and 1.65 s in another.  We
therefore read every curve at the same reference lag (default 0.5 s, reached by
every movie) and pool all movies of a well there, weighting by the number of
displacement pairs - i.e. one number per well, using all of that well's data.

Bars are the mean over wells of a condition; the dots are the wells themselves,
coloured by replicate.

Run:  python bar_msd.py [--tau 0.5] [--out msd]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plot_msd import (SERIES, TEXT, TEXT_2, condition_label,  # noqa: E402
                      movie_curves, pooled_curve)

HERE = Path(__file__).resolve().parent
MSD_FILE = HERE / "msd" / "msd_per_movie.parquet"


def well_value(sub: pd.DataFrame, tau: float) -> tuple[float, int, int]:
    """Pair-weighted MSD at lag tau over every movie of one well."""
    curves = list(movie_curves(sub).values())
    curves = [c for c in curves if c.lag_s.iloc[0] <= tau <= c.lag_s.iloc[-1]]
    if not curves:
        return np.nan, 0, 0
    value = pooled_curve(curves, np.array([tau]))[0]
    n_tracks = int(sub[sub.lag_frames == 1].n_tracks.sum())
    return value, len(curves), n_tracks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=0.5, help="reference lag time (s)")
    ap.add_argument("--out", default="msd", help="output sub-folder of analysis/")
    args = ap.parse_args()

    df = pd.read_parquet(MSD_FILE)
    df["condition"] = [condition_label(v, s) for v, s in zip(df.variant, df.virus_state)]

    rows = []
    for (cell_line, condition, replicate, well_id), sub in df.groupby(
            ["cell_line", "condition", "replicate", "well_id"], sort=True):
        value, n_movies, n_tracks = well_value(sub, args.tau)
        rows.append(dict(cell_line=cell_line, condition=condition, replicate=replicate,
                         well_id=well_id, msd=value, n_movies=n_movies, n_tracks=n_tracks))
    wells = pd.DataFrame(rows).dropna(subset=["msd"])
    meta = pd.read_csv(HERE.parent / "metadata" / "wells.csv")[["well_id", "inoculum_uL", "acq_windows"]]
    wells = wells.merge(meta, on="well_id", how="left")

    combos = (wells[["cell_line", "condition"]].drop_duplicates()
              .sort_values(["cell_line", "condition"]).reset_index(drop=True))
    combos["label"] = combos.cell_line + "\n" + combos.condition
    combos["x"] = np.arange(len(combos))
    wells = wells.merge(combos, on=["cell_line", "condition"])

    out_dir = HERE / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    csv = out_dir / f"msd_per_well_tau{args.tau:g}s.csv"
    (wells.drop(columns=["x", "label"])
          .sort_values(["cell_line", "condition", "well_id"]).to_csv(csv, index=False))
    print(f"wrote {csv}")

    means = wells.groupby("x").msd.mean()
    reps = sorted(wells.replicate.unique())

    fig, ax = plt.subplots(figsize=(1.35 * len(combos) + 2.4, 5.0), dpi=200)
    ax.bar(means.index, means.values, width=0.6, color="#e4e4e4",
           edgecolor="black", linewidth=0.8, zorder=1)

    rng = np.random.default_rng(0)
    for i, rep in enumerate(reps):
        w = wells[wells.replicate == rep]
        jitter = rng.uniform(-0.13, 0.13, len(w))
        ax.scatter(w.x + jitter, w.msd, s=46, color=SERIES[i % len(SERIES)],
                   edgecolor="white", linewidth=0.8, zorder=3, label=rep)

    ax.set_xticks(combos.x)
    ax.set_xticklabels(combos.label, fontsize=9, color=TEXT)
    ax.set_ylabel(f"MSD at $\\tau$ = {args.tau:g} s ($\\mu$m$^2$)", color=TEXT)
    ax.set_title(f"Ensemble MSD at a {args.tau:g} s lag — one point per well",
                 color=TEXT, fontsize=12, loc="left")
    ax.set_ylim(0, None)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("black")
    ax.tick_params(colors="black", labelcolor=TEXT, labelsize=9)
    ax.legend(frameon=False, fontsize=9, title="replicate", labelcolor=TEXT,
              title_fontsize=9, loc="upper left")
    fig.text(0.005, 0.005, "bars: mean over wells; each well pools all its movies",
             fontsize=7, color=TEXT_2)
    fig.tight_layout()

    dest = out_dir / f"msd_bar_tau{args.tau:g}s.png"
    fig.savefig(dest, facecolor="white")
    plt.close(fig)
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
