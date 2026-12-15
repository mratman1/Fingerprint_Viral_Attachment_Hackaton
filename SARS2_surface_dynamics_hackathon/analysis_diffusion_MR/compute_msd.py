"""Ensemble time-averaged MSD from the raw localisations (wells/*/spots/*.parquet).

For every QC-passing movie we compute, for each lag of k frames,

    MSD(k) = < (x_{i+k} - x_i)^2 + (y_{i+k} - y_i)^2 >

averaged over all displacement pairs of all tracks of that movie (ensemble of
time-averaged displacements).  Gaps in a track (frames without a localisation)
are handled by placing each track on its own dense frame grid, so a pair always
spans exactly k frames; pairs that straddle a gap are dropped.

Output: analysis/msd/msd_per_movie.parquet, one row per (movie_id, lag_frames)
with the summed squared displacement and the pair count, so curves can be
re-pooled at any grouping level without touching the raw files again.

Run:  python compute_msd.py [--max-lag 50] [--min-spots 20]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent / "msd"


def movie_msd(spots: pd.DataFrame, max_lag: int, min_spots: int) -> pd.DataFrame:
    """Summed squared displacement and pair count per lag for one movie."""
    spots = spots.sort_values(["track_index", "frame"], kind="stable")

    # drop short tracks: their time-averages are too noisy to carry weight
    size = spots.groupby("track_index")["frame"].transform("size")
    spots = spots[size >= min_spots]
    if spots.empty:
        return pd.DataFrame(columns=["lag_frames", "sum_sq", "n_pairs", "n_tracks"])

    track = spots["track_index"].to_numpy()
    frame = spots["frame"].to_numpy(np.int64)
    x = spots["x"].to_numpy(np.float64)
    y = spots["y"].to_numpy(np.float64)

    # track boundaries in the sorted array
    starts = np.flatnonzero(np.r_[True, track[1:] != track[:-1]])
    ends = np.r_[starts[1:], len(track)]
    n_tracks = len(starts)

    # place every track on a dense frame grid: position in the dense array is
    # (frame - first frame of the track) + offset of the track
    span = frame[ends - 1] - frame[starts] + 1
    track_offset = np.r_[0, np.cumsum(span)[:-1]]
    row_of_track = np.repeat(np.arange(n_tracks), ends - starts)
    dense_idx = track_offset[row_of_track] + (frame - frame[starts][row_of_track])

    total = int(span.sum())
    dx = np.full(total, np.nan)
    dy = np.full(total, np.nan)
    tid = np.repeat(np.arange(n_tracks), span)  # which track owns each dense slot
    dx[dense_idx] = x
    dy[dense_idx] = y

    rows = []
    for k in range(1, max_lag + 1):
        if k >= total:
            break
        same = tid[k:] == tid[:-k]
        ddx = dx[k:] - dx[:-k]
        ddy = dy[k:] - dy[:-k]
        sq = np.where(same, ddx * ddx + ddy * ddy, np.nan)
        ok = ~np.isnan(sq)
        n = int(ok.sum())
        if n == 0:
            rows.append((k, np.nan, 0, 0))
            continue
        # tracks that contribute at least one pair at this lag
        rows.append((k, float(sq[ok].sum()), n, int(np.unique(tid[k:][ok]).size)))

    return pd.DataFrame(rows, columns=["lag_frames", "sum_sq", "n_pairs", "n_tracks"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-lag", type=int, default=50, help="largest lag in frames")
    ap.add_argument("--min-spots", type=int, default=20, help="minimum localisations per track")
    args = ap.parse_args()

    movies = pd.read_csv(ROOT / "metadata" / "movies.csv")
    wells = pd.read_csv(ROOT / "metadata" / "wells.csv")[["well_id", "folder", "replicate", "virus"]]
    movies = movies.merge(wells, on="well_id", how="left")
    movies = movies[movies.qc_pass].reset_index(drop=True)
    print(f"{len(movies)} QC-passing movies in {movies.well_id.nunique()} wells")

    out = []
    for i, m in movies.iterrows():
        f = ROOT / "wells" / m.folder / "spots" / f"{m.movie_id}.parquet"
        spots = pd.read_parquet(f, columns=["track_index", "frame", "x", "y"])
        msd = movie_msd(spots, args.max_lag, args.min_spots)
        for col in ("movie_id", "well_id", "experiment", "cell_line", "replicate",
                    "virus", "variant", "virus_state", "acq_window", "frame_interval_s"):
            msd[col] = m[col]
        out.append(msd)
        print(f"  [{i + 1}/{len(movies)}] {m.movie_id}: {len(spots)} spots", flush=True)

    df = pd.concat(out, ignore_index=True)
    df["lag_s"] = df.lag_frames * df.frame_interval_s
    df["msd"] = df.sum_sq / df.n_pairs

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dest = OUT_DIR / "msd_per_movie.parquet"
    df.to_parquet(dest, index=False)
    print(f"wrote {dest} ({len(df)} rows)")


if __name__ == "__main__":
    main()
