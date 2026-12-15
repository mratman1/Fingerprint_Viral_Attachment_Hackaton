"""Wuhan vs Omicron BA.1 on Calu-3, paired within each replicate.

Between-well and between-day spread swamps the variant difference in an
unpaired bar chart, so compare the variants only inside a replicate, between
wells matched by their acquisition design: each plate has, per variant, one
well imaged at t0 only and one imaged at t0 and again 30 min later.  That gives
four pairs (2 replicates x 2 well designs), each a within-plate comparison.

Each well's MSD is read at a fixed lag (default 0.5 s) over all of its movies,
exactly as in bar_msd.py.

Run:  python paired_wuhan_omicron.py [--tau 0.5] [--out msd]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from bar_msd import well_value  # noqa: E402
from plot_msd import SERIES, TEXT, TEXT_2, condition_label  # noqa: E402

HERE = Path(__file__).resolve().parent
MSD_FILE = HERE / "msd" / "msd_per_movie.parquet"
VARIANTS = ["Wuhan (ancestral)", "Omicron BA.1"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=0.5, help="reference lag time (s)")
    ap.add_argument("--out", default="msd", help="output sub-folder of analysis/")
    args = ap.parse_args()

    df = pd.read_parquet(MSD_FILE)
    df["condition"] = [condition_label(v, s) for v, s in zip(df.variant, df.virus_state)]
    df = df[(df.cell_line == "Calu-3") & df.variant.isin(VARIANTS)]

    meta = pd.read_csv(HERE.parent / "metadata" / "wells.csv")
    meta["design"] = np.where(meta.acq_windows == "t0", "t0 only", "t0 + 30 min")
    design = dict(zip(meta.well_id, meta.design))
    dose = dict(zip(meta.well_id, meta.inoculum_uL))

    rows = []
    for (variant, replicate, well_id), sub in df.groupby(["variant", "replicate", "well_id"]):
        value, n_movies, n_tracks = well_value(sub, args.tau)
        rows.append(dict(variant=variant, replicate=replicate, well_id=well_id,
                         design=design[well_id], inoculum_uL=dose[well_id],
                         msd=value, n_movies=n_movies, n_tracks=n_tracks))
    wells = pd.DataFrame(rows).dropna(subset=["msd"])

    x_of = {v: i for i, v in enumerate(VARIANTS)}
    reps = sorted(wells.replicate.unique())
    styles = {"t0 + 30 min": "-", "t0 only": (0, (4, 3))}

    fig, ax = plt.subplots(figsize=(6.0, 5.2), dpi=200)
    pairs = []
    for (replicate, dsg), g in wells.groupby(["replicate", "design"]):
        g = g.set_index("variant")
        if not all(v in g.index for v in VARIANTS):
            continue
        y = [g.loc[v, "msd"] for v in VARIANTS]
        color = SERIES[reps.index(replicate) % len(SERIES)]
        ax.plot([0, 1], y, ls=styles[dsg], lw=1.6, color=color, zorder=2, alpha=0.9)
        ax.scatter([0, 1], y, s=60, color=color, edgecolor="white", lw=0.9, zorder=3)
        pairs.append((replicate, dsg, y[0], y[1]))
        ax.annotate(f"{replicate}, {dsg}", (1, y[1]), xytext=(8, 0),
                    textcoords="offset points", fontsize=8, color=TEXT, va="center")

    # legend: replicate by colour, well design by line style
    handles = [plt.Line2D([], [], color=SERIES[i % len(SERIES)], lw=2, label=r)
               for i, r in enumerate(reps)]
    handles += [plt.Line2D([], [], color=TEXT_2, lw=1.6, ls=styles[d], label=d)
                for d in ("t0 + 30 min", "t0 only")]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower right", labelcolor=TEXT)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Wuhan\n(ancestral)", "Omicron\nBA.1"], fontsize=10, color=TEXT)
    ax.set_xlim(-0.35, 1.9)
    ax.set_ylim(0, None)
    ax.set_ylabel(f"MSD at $\\tau$ = {args.tau:g} s ($\\mu$m$^2$)", color=TEXT)
    ax.set_title("Calu-3: Wuhan vs Omicron BA.1, paired within replicate",
                 color=TEXT, fontsize=12, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("black")
    ax.tick_params(colors="black", labelcolor=TEXT, labelsize=9)
    fig.text(0.005, 0.005,
             "wells matched within a plate by acquisition design; "
             "Wuhan 1 µL, Omicron 2–5 µL inoculum",
             fontsize=7, color=TEXT_2)
    fig.tight_layout()

    out_dir = HERE / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"msd_paired_wuhan_omicron_tau{args.tau:g}s.png"
    fig.savefig(dest, facecolor="white")
    plt.close(fig)
    print(f"wrote {dest}")

    print(f"\nMSD at tau = {args.tau:g} s (um^2)")
    for replicate, dsg, wu, om in sorted(pairs):
        print(f"  {replicate}  {dsg:<12}  Wuhan {wu:6.3f}   Omicron {om:6.3f}   "
              f"ratio {om / wu:5.2f}x")


if __name__ == "__main__":
    main()
