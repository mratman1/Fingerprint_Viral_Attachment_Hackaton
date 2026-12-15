# SARS-CoV-2 surface dynamics: trajectory fingerprinting hackathon

## Background

Before a virus binds its entry receptor and starts entry, it can first engage attachment factors on the
cell surface. Two viruses that share an entry receptor can therefore still attach to and explore the cell
surface differently, and differences in attachment factors between cell types can contribute to tropism.

This dataset contains single particle trajectories of fluorescently labelled virus particles during initial
attachment and surface motion on two cell types:

- **Calu-3** human lung epithelial cells
- **LLC** cells

The viruses are ancestral **Wuhan** SARS-CoV-2 and **Omicron BA.1** SARS-CoV-2. Both use ACE2 as entry
receptor but differ in how they interact with attachment factors such as heparan sulfate. The dataset also
holds wells with **HCoV-NL63**, an alphacoronavirus that also uses ACE2, labelled "active" and "inactive" in
the original notes (see Caveats).

Every trajectory was segmented with DC-MSS (divide-and-conquer moment scaling spectrum, Vega et al.,
Biophys. J. 2018) into four motion states: **immobile, confined, free (Brownian) and directed**.

## The task

Build a **trajectory fingerprinting module**: code that turns the trajectories and their segmentation into
physical descriptors, for example

- diffusion coefficients per state
- confinement scales (confinement radius, radius of gyration)
- state occupancies (fraction of time in each state)
- dwell times in each state
- transition rates between states (and the transition matrix)

and then use these descriptors to find and compare characteristic patterns of surface interaction across
**virus variants** and **cell lines**. The aim is to see how early attachment dynamics differ between
virus-cell combinations and to generate hypotheses about the cell-surface factors behind the differences.

There is **no ground truth and no single right answer**. Part of the challenge is to come up with a
categorisation (of tracks, of behaviours, of conditions) and to show that it is robust. Useful sanity checks:

- Do biological replicates (Calu-3 D1 vs D2) and wells of the same condition agree?
- Does a descriptor survive changing thresholds, minimum track length, or the frame interval?
- Is a difference between conditions larger than the well-to-well spread?
- NL63 "active" vs "inactive" is an internal comparison with a known difference in the particles.

## Dataset at a glance

275 movies, 98,838 tracks, 26,666,202 localisations, 231,288 DC-MSS segments ("All" analysis).

| cell_line | variant | virus_state | n_wells | n_movies | n_tracks |
|---|---|---|---|---|---|
| Calu-3 | NL63 | active | 4 | 46 | 12693 |
| Calu-3 | NL63 | inactive | 4 | 48 | 10996 |
| Calu-3 | Omicron BA.1 | na | 4 | 47 | 13829 |
| Calu-3 | Wuhan (ancestral) | na | 4 | 44 | 17483 |
| LLC | NL63 | active | 2 | 24 | 10983 |
| LLC | NL63 | inactive | 2 | 24 | 9317 |
| LLC | Wuhan (ancestral) | na | 3 | 41 | 22834 |

Counts are for movies that pass QC. Per-condition summaries, including the fraction of points in each state,
are in `metadata/condition_summary.csv`.

## Experimental design

Three imaging experiments (`metadata/experiments.csv`):

| experiment | date | cell line | frame intervals (s) |
|---|---|---|---|
| 240228_LLC_D1 | 2024-02-28 | LLC | 0.0199, 0.0200, 0.0498 |
| 240305_Calu3_D1 | 2024-03-05 | Calu-3 | 0.0238, 0.0239, 0.0331 |
| 240313_Calu3_D2 | 2024-03-13 | Calu-3 | 0.0200, 0.0239 |

D1 / D2 are the replicate labels used in the original folder names.

Wells (`metadata/wells.csv`):

| well_id | cell_line | replicate | variant | virus_state | inoculum_uL | acq_windows | n_movies | n_tracks |
|---|---|---|---|---|---|---|---|---|
| Calu3_D1_W1 | Calu-3 | D1 | Wuhan (ancestral) | na | 1 | t0,30min | 10 | 2929 |
| Calu3_D1_W2 | Calu-3 | D1 | Wuhan (ancestral) | na | 1 | t0 | 10 | 5492 |
| Calu3_D1_W3 | Calu-3 | D1 | NL63 | inactive | 5 | t0,30min | 14 | 2419 |
| Calu3_D1_W4 | Calu-3 | D1 | NL63 | inactive | 10 | t0 | 10 | 2362 |
| Calu3_D1_W5 | Calu-3 | D1 | NL63 | active | 5 | t0,30min | 13 | 2462 |
| Calu3_D1_W6 | Calu-3 | D1 | NL63 | active | 10 | t0 | 9 | 3138 |
| Calu3_D1_W7 | Calu-3 | D1 | Omicron BA.1 | na | 5 | t0,30min | 13 | 4117 |
| Calu3_D1_W8 | Calu-3 | D1 | Omicron BA.1 | na | 2 | t0 | 10 | 2867 |
| Calu3_D2_W1 | Calu-3 | D2 | Wuhan (ancestral) | na | 1 | t0,30min | 14 | 5927 |
| Calu3_D2_W2 | Calu-3 | D2 | Wuhan (ancestral) | na | 1 | t0 | 10 | 3135 |
| Calu3_D2_W3 | Calu-3 | D2 | NL63 | inactive | 10 | t0,30min | 14 | 3882 |
| Calu3_D2_W4 | Calu-3 | D2 | NL63 | inactive | 10 | t0 | 10 | 2333 |
| Calu3_D2_W5 | Calu-3 | D2 | NL63 | active | 10 | t0,30min | 14 | 4628 |
| Calu3_D2_W6 | Calu-3 | D2 | NL63 | active | 10 | t0 | 10 | 2465 |
| Calu3_D2_W7 | Calu-3 | D2 | Omicron BA.1 | na | 2 | t0,30min | 14 | 4896 |
| Calu3_D2_W8 | Calu-3 | D2 | Omicron BA.1 | na | 2 | t0 | 10 | 1949 |
| LLC_D1_W1 | LLC | D1 | Wuhan (ancestral) | na |  | t0,30min,60min | 18 | 13067 |
| LLC_D1_W2 | LLC | D1 | Wuhan (ancestral) | na |  | t0,30min | 14 | 6587 |
| LLC_D1_W3 | LLC | D1 | Wuhan (ancestral) | na |  | t0 | 10 | 3883 |
| LLC_D1_W4 | LLC | D1 | NL63 | active |  | t0,30min | 14 | 7191 |
| LLC_D1_W6 | LLC | D1 | NL63 | inactive |  | t0,30min | 14 | 5673 |
| LLC_D1_W7 | LLC | D1 | NL63 | inactive |  | t0 | 10 | 3644 |
| LLC_D1_W8 | LLC | D1 | NL63 | active |  | t0 | 10 | 3792 |

- `inoculum_uL`: volume of virus stock added, from the original well names (not recorded for LLC).
- `acq_windows`: `t0` = movies recorded right after virus addition; `30min` and `60min` = movies labelled
  "after 30 m" and "after 1 h" in the original file names.
- All movies: 20 ms exposure, except one LLC NL63 movie at 50 ms (see QC).

## Folder structure

```
README.md                  this file
DATA_DICTIONARY.md         every column of every table
metadata/
  experiments.csv          one row per imaging experiment
  wells.csv                one row per well, with all experimental labels
  movies.csv               one row per movie, with frame interval, counts and QC flags
  condition_summary.csv    tracks and state fractions per cell line x virus
tables/
  tracks_all.parquet       all tracks of all wells (one row per track)
  segments_all.parquet     all DC-MSS segments of all wells (one row per segment)
wells/<well_id>_<virus>/
  tracks.parquet           tracks of this well
  segments.parquet         segments of this well
  movies.csv               movies of this well
  spots/<movie_id>.parquet localisations of each movie (one row per point)
code/
  hackathon_utils.py       loading, plotting and example descriptor functions
  starter_notebook.ipynb   walkthrough
```

Identifiers are built so that each one contains the one above it:

- `well_id` = `<cell line>_<replicate>_W<well>`, e.g. `Calu3_D1_W7`
- `movie_id` = `<well_id>_<window>_m<movie number>`, e.g. `Calu3_D1_W7_t0_m03`
- `track_id` = `<movie_id>_t<track index>`, e.g. `Calu3_D1_W7_t0_m03_t00012`

`track_id` links spots, tracks and segments. Every table carries the experimental labels (cell line, variant,
virus state, replicate, window, frame interval, QC), so a single table can be grouped directly.

## Quick start (Python)

Needs `numpy`, `pandas`, `pyarrow`, `matplotlib` (`pip install pyarrow` if parquet files do not open).

```python
import sys
ROOT = r"<path to this folder>"
sys.path.insert(0, ROOT + "/code")
import hackathon_utils as hu

tracks = hu.load_tracks(ROOT)                  # QC-passed tracks, all wells
segs = hu.load_segments(ROOT)                  # DC-MSS segments ("All" analysis)
spots = hu.load_spots(ROOT, movie_id="Calu3_D1_W7_t0_m03")

segs_runs = hu.merge_same_state(segs)          # merge consecutive same-state segments
hu.segment_table_descriptors(segs, group_cols=("cell_line", "variant", "virus_state"))
hu.transition_counts(segs_runs[segs_runs.cell_line == "Calu-3"])
hu.plot_track(ROOT, "Calu3_D1_W7_t0_m03_t00012")
```

Without the helpers: `pd.read_parquet("tables/tracks_all.parquet")` works on its own.

## How the data were produced

1. Particles were detected and linked in TrackMate v7.11.1 (Fiji). Positions are in µm.
2. Each track was segmented with DC-MSS (MATLAB) into immobile / confined / free / directed segments,
   with D, MSS slope and confinement radius per segment.
3. In a reclassification step, confined segments with a diffusion coefficient below a threshold were
   relabelled immobile. `class_dcmss` is the original DC-MSS class, `class_final` the class after this step.
4. Tables were extracted to Python (TrackMate XML + spot CSV, DC-MSS .mat files) and relabelled here.

## Caveats (read before comparing conditions)

1. **No Omicron BA.1 on LLC.** The LLC experiment contains Wuhan and NL63 only. Wuhan vs Omicron can be
   compared on Calu-3 only; Calu-3 vs LLC can be compared for Wuhan and NL63.
2. **Cell line is confounded with experiment day.** LLC was imaged in one experiment, Calu-3 in two other
   experiments. Differences between cell lines include any day-to-day differences (labelling, microscope
   settings, virus batch).
3. **Frame intervals differ** between experiments and even within wells (see table above and
   `frame_interval_s`). Anything computed per frame or per lag must be converted with each movie's own
   frame interval, and the DC-MSS classification itself depends on the sampling.
4. **Track length differs** between conditions. Short tracks contain fewer and shorter segments;
   compare descriptors at matched track lengths or check the effect of a minimum length.
5. **Immobile D values are near the localisation-error floor** and should not be read as true diffusion.
6. **Segments share their boundary point** (segment k ends on the point where segment k+1 starts), and
   consecutive segments can have the same `class_final` (the reclassification creates such pairs).
   Merge them (`hu.merge_same_state`) before computing dwell times or transition counts.
7. **Dwell times are censored**: the first and last run of each track are cut by the track start/end.
8. **"All" vs "Land" analysis.** `analysis == "All"`: DC-MSS on every track. `analysis == "Land"`: DC-MSS on
   the subset of tracks that appear after the start of the movie (`in_land_analysis`), i.e. particles
   that land on the cell during recording. Use "All" unless you study landing events.
9. **NL63 "active" / "inactive"** are the labels of the original notes; the exact treatment of the inactive
   particles is to be confirmed with the data owner.
10. **Acquisition windows**: `30min` and `60min` follow the original file names ("after 30 m", "after 1 h");
    exact timing relative to virus addition is to be confirmed with the data owner.

## QC flags

Every table has `qc_pass`; the loaders drop `qc_pass == False` by default. Movies with any flag:

| movie_id | qc_pass | qc_frame_interval | qc_intensity | qc_classification | qc_note | source_movie_name |
|---|---|---|---|---|---|---|
| Calu3_D2_W1_30min_m03 | True | ok | ok | 4 reclassified segments could not be matched (left with DC-MSS class) |  | Wuhan well 1 after 30m - 1 µL 20ms - 3 |
| Calu3_D2_W3_t0_m03 | True | ok | partial | ok |  | NL63 inactive well 3 - 10 µL 20ms - 3 |
| LLC_D1_W1_t0_m01 | False | invalid (1 s stored by TrackMate; true interval unknown, probably ~0.02 s) | none | ok | exclude from time-dependent descriptors: frame interval invalid, times are in frames | Wuhan well 1 20ms 1 |
| LLC_D1_W2_30min_m01 | True | ok | none | ok |  | Wuhan well 2 20ms after 30m 1 |
| LLC_D1_W2_30min_m02 | True | ok | none | ok |  | Wuhan well 2 20ms after 30m 2 |
| LLC_D1_W2_30min_m03 | True | ok | none | ok |  | Wuhan well 2 20ms after 30m 3 |
| LLC_D1_W2_30min_m04 | True | ok | none | ok |  | Wuhan well 2 20ms after 30m 4 |
| LLC_D1_W4_t0_m01_50ms | True | ok | ok | ok | 50 ms exposure, ~0.05 s frame interval: different temporal sampling from all other movies | NL63 active well 4 50ms |
| LLC_D1_W4_t0_m07 | True | ok | partial | ok |  | NL63 active well 4 20ms 7 |

- `qc_frame_interval` invalid: the TrackMate export stored 1 s as frame interval, so all times of this movie
  are in frames. Excluded by `qc_pass`.
- `qc_intensity` none / partial: no or only part of the TrackMate spot features (intensity, SNR, quality);
  positions and segmentation are complete.

## Contact

Data: Dario Conca, Marta Bally lab, Umeå University.
