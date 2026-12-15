"""
Helpers for the SARS-CoV-2 surface dynamics hackathon dataset.

    import sys; sys.path.insert(0, "<dataset folder>/code")
    import hackathon_utils as hu
    ROOT = "<dataset folder>"
    meta = hu.load_metadata(ROOT)
    tracks = hu.load_tracks(ROOT)                       # all wells, QC-passed movies
    segs = hu.load_segments(ROOT)                       # DC-MSS segments, "All" analysis
    spots = hu.load_spots(ROOT, movie_id="Calu3_D1_W7_t0_m01")
    hu.plot_track(ROOT, "Calu3_D1_W7_t0_m01_t00012")

Requires: numpy, pandas, pyarrow, matplotlib.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

STATES = ["immobile", "confined", "free", "directed"]
STATE_COLORS = {"immobile": "#1f77b4", "confined": "#2ca02c", "free": "#ff7f0e",
                "directed": "#d62728", "unclassified": "#9e9e9e", "not_in_resu": "#9e9e9e"}


# ----------------------------------------------------------------------------- loading
def load_metadata(root) -> dict[str, pd.DataFrame]:
    m = Path(root) / "metadata"
    return {name: pd.read_csv(m / f"{name}.csv") for name in ("experiments", "wells", "movies", "condition_summary")}


def _filter(df, wells=None, qc_only=True):
    if wells is not None:
        wells = [wells] if isinstance(wells, str) else list(wells)
        df = df[df["well_id"].isin(wells)]
    if qc_only and "qc_pass" in df:
        df = df[df["qc_pass"]]
    return df.reset_index(drop=True)


def load_tracks(root, wells=None, qc_only=True) -> pd.DataFrame:
    """One row per track, with all experimental labels. wells = well_id or list of well_ids."""
    return _filter(pd.read_parquet(Path(root) / "tables" / "tracks_all.parquet"), wells, qc_only)


def load_segments(root, wells=None, analysis="All", qc_only=True) -> pd.DataFrame:
    """One row per DC-MSS segment. analysis = "All", "Land" or None for both."""
    s = pd.read_parquet(Path(root) / "tables" / "segments_all.parquet")
    if analysis is not None:
        s = s[s["analysis"] == analysis]
    return _filter(s, wells, qc_only)


def load_spots(root, movie_id=None, well_id=None, columns=None) -> pd.DataFrame:
    """Detections (one row per point) for one movie or one whole well."""
    meta = pd.read_csv(Path(root) / "metadata" / "wells.csv").set_index("well_id")
    if movie_id is not None:
        mv = pd.read_csv(Path(root) / "metadata" / "movies.csv", usecols=["movie_id", "well_id"])
        well_id = mv.set_index("movie_id").loc[movie_id, "well_id"]
        files = [Path(root) / "wells" / meta.loc[well_id, "folder"] / "spots" / f"{movie_id}.parquet"]
    elif well_id is not None:
        files = sorted((Path(root) / "wells" / meta.loc[well_id, "folder"] / "spots").glob("*.parquet"))
    else:
        raise ValueError("give movie_id or well_id")
    return pd.concat([pd.read_parquet(f, columns=columns) for f in files], ignore_index=True)


# ----------------------------------------------------------------------------- per-point states
def point_states(track_spots: pd.DataFrame, track_segments: pd.DataFrame, col="class_final") -> np.ndarray:
    """State label for every point of ONE track (spots sorted by frame).
    DC-MSS segments share their boundary point; here the boundary point goes to the later segment."""
    n = len(track_spots)
    lab = np.full(n, "unsegmented", dtype=object)
    for s in track_segments.sort_values("seg_idx").itertuples():
        a, b = int(s.start_idx) - 1, int(s.end_idx)
        lab[a:b] = getattr(s, col)
    return lab


# ----------------------------------------------------------------------------- example descriptors
def merge_same_state(segs: pd.DataFrame, col="class_final") -> pd.DataFrame:
    """Merge consecutive segments of a track that have the same state.
    DC-MSS can split a track into two adjacent segments of the same class, and the
    reclassification (confined below threshold -> immobile) creates more such pairs.
    Dwell times and switch counts should be computed on the merged runs.
    D of a run = point-weighted mean of the segments' D."""
    s = segs.sort_values(["track_id", "seg_idx"]).copy()
    new_run = (s[col] != s.groupby("track_id")[col].shift()) | (s["track_id"] != s["track_id"].shift())
    s["run"] = new_run.cumsum()
    s["wD"] = s["D"] * s["n_points"]
    keep = [c for c in s.columns if c not in ("seg_idx", "start_idx", "end_idx", "start_frame", "end_frame",
                                              "start_time_s", "duration_s", "n_points", "D", "wD", "run")
            and not c.startswith(("gen_D", "scaling_power", "mss_slope", "conf_radius", "center_", "class_code",
                                  "class_dcmss", "n_segments"))]
    g = s.groupby("run")
    out = g[keep].first()
    out["start_idx"], out["end_idx"] = g["start_idx"].min(), g["end_idx"].max()
    out["start_frame"], out["end_frame"] = g["start_frame"].min(), g["end_frame"].max()
    out["start_time_s"] = g["start_time_s"].min()
    out["duration_s"] = g["duration_s"].sum()
    out["n_points"] = out["end_idx"] - out["start_idx"] + 1
    out["D"] = g["wD"].sum() / g["n_points"].sum()
    out["n_merged_segments"] = g.size()
    out["seg_idx"] = out.groupby("track_id").cumcount()
    return out.reset_index(drop=True)


def segment_table_descriptors(segs: pd.DataFrame, group_cols=("well_id",)) -> pd.DataFrame:
    """Example per-group descriptors computed from the segment table only (no spots needed):
    point occupancy per state, median D per state, median dwell time per state run,
    and the rate of state switches per second of tracked time.
    Consecutive same-state segments are merged first (merge_same_state).
    Note: dwell times are censored by track start/end, so they are lower bounds.
    This is a starting point, not a recommended analysis."""
    s = merge_same_state(segs)
    s["w"] = s["n_points"] - 1  # shared boundary points counted once
    occ = s.pivot_table(index=list(group_cols), columns="class_final", values="w", aggfunc="sum", fill_value=0)
    occ = occ.div(occ.sum(axis=1), axis=0).reindex(columns=STATES, fill_value=0).add_prefix("occ_")
    dwell = s.pivot_table(index=list(group_cols), columns="class_final", values="duration_s", aggfunc="median")
    dwell = dwell.reindex(columns=STATES).add_prefix("dwell_med_s_")
    D = s.pivot_table(index=list(group_cols), columns="class_final", values="D", aggfunc="median")
    D = D.reindex(columns=STATES).add_prefix("D_med_um2s_")
    sw = s.groupby(list(group_cols)).apply(
        lambda g: (g.groupby("track_id").size() - 1).sum() / max(g.groupby("track_id")["duration_s"].sum().sum(), 1e-9),
        include_groups=False).rename("switches_per_s")
    return pd.concat([occ, dwell, D, sw], axis=1).reset_index()


def transition_counts(segs: pd.DataFrame, col="class_final") -> pd.DataFrame:
    """Counts of state -> next-state transitions between consecutive segments of the same track."""
    s = segs.sort_values(["track_id", "seg_idx"])
    nxt = s.groupby("track_id")[col].shift(-1)
    t = pd.crosstab(s[col], nxt).reindex(index=STATES, columns=STATES, fill_value=0)
    t.index.name, t.columns.name = "from", "to"
    return t


# ----------------------------------------------------------------------------- plotting
def plot_track(root, track_id, analysis="All", col="class_final", ax=None):
    """Plot one trajectory coloured by its DC-MSS motion state."""
    import matplotlib.pyplot as plt
    movie_id = track_id.rsplit("_t", 1)[0]
    sp = load_spots(root, movie_id=movie_id, columns=["track_id", "frame", "x", "y"])
    sp = sp[sp.track_id == track_id].sort_values("frame")
    sg = load_segments(root, analysis=analysis, qc_only=False)
    sg = sg[sg.track_id == track_id]
    xy = sp[["x", "y"]].to_numpy()
    ax = ax or plt.gca()
    ax.plot(xy[:, 0], xy[:, 1], color="lightgrey", lw=0.8, zorder=0)
    for s in sg.sort_values("seg_idx").itertuples():
        a, b = int(s.start_idx) - 1, int(s.end_idx)
        ax.plot(xy[a:b, 0], xy[a:b, 1], color=STATE_COLORS.get(getattr(s, col), "k"), lw=1.4,
                label=f"{getattr(s, col)}, D = {s.D:.2g} µm²/s")
    ax.set_aspect("equal")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    ax.set_title(track_id, fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    return ax
