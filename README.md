# Fingerprint_Viral_Attachment_Hackaton
Microscopy Hackaton Submission 1.26 EPFL 


# SARS-CoV-2 surface dynamics: trajectory fingerprinting hackathon
Machine Learning for Microscopy Hackathon, task 1.26
Team: [Elisa Messori](https://github.com/e-messori), [Mateusz Ratman](https://github.com/mratman1), [Alessandro Rizzi](https://github.com/alessandro697), Frederic Leis, [Parya Mortazavi](https://github.com/parya-mortazavi).

## Background

Before a virus binds its entry receptor and starts entry, it can first engage attachment factors on the
cell surface. Two viruses that share an entry receptor can therefore still attach to and explore the cell
surface differently, and differences in attachment factors between cell types can contribute to tropism.

## The task

Build a **trajectory fingerprinting module**: code that turns the trajectories and their segmentation into
physical descriptors and use them to find and compare characteristic patterns of surface interaction across
**virus variants** and **cell lines**. The aim is to see how early attachment dynamics differ between
virus-cell combinations and to generate hypotheses about the cell-surface factors behind the differences.

## Folder structure

The dataset as we received it stays in `SARS2_surface_dynamics_hackathon/`; everything we wrote sits
beside it, one folder per step of the summary below.

```
├── SARS2_surface_dynamics_hackathon/   the dataset, as provided
│   ├── OG_README.md                  task description from the organisers
│   ├── DATA_DICTIONARY.md            every column of every table
│   └── code/                         organisers' starter notebook and helpers
│
├── well-features/                    STEP 1 — feature construction and selection:
│                                     87 candidates → 21 or 8 per well (t0 window).
│                                     make_features / select_features / check_constants,
│                                     tables in results/, feature_reference.pdf
├── well-features-t30/                the same pipeline on the 30 min window
│
├── distinguishability/               STEP 2a — does the fingerprint separate the conditions?
│                                     pca.py, lda.py, separation.py, and RESULTS_t0.md
└── statistical_analysis/             STEP 2b — significance: t0_condition_tests.py fits a
                                      linear model per feature AND the whole-fingerprint
                                      PERMANOVA (tables in t0_stats_out/);
                                      plot_t0_results.py draws the figures
```

**Flow:** dataset → `well-features/` → per-well feature tables in `results/` →
`distinguishability/` and `statistical_analysis/`, which read those tables and nothing else.

Two things are deliberately absent. The **raw data** (`wells/`, `tables/`, `metadata/`) is not
committed — place it inside `SARS2_surface_dynamics_hackathon/` locally. **Generated figures and
tables** (`*.png`, `*.csv`) are also git-ignored; rerun the scripts to produce them. Each pipeline
folder has its own README with the exact commands.

## Summary of the solution

The unit of analysis throughout is the **well at a specific acquisition window** (23 distinct wells; 3 acquisition windows (t0, t0+30min, t0+60min)). Movies and tracks within a well are not independent, so they are never counted as replicates.

### 1. Feature selection: 87 candidates → 21, or 8 (`well-features/`)

After QC (movies failing QC and degenerate, never-properly-localised tracks are dropped, without
trimming genuinely immobile particles), the DC-MSS segmentation is collapsed into **87 candidate
descriptors per well**: diffusion coefficients and moment-scaling slopes per motion state,
confinement scale (radius of gyration at fixed observation times), anisotropy, track duration and
straightness, state fractions, and dwell times (Kaplan–Meier restricted mean survival time, since
most runs are cut off before they end).

A descriptor is kept only if it is a **reproducible measurement**: stable across split halves of a
well's movies, not dominated by movie-to-movie noise, insensitive to weighting and frame interval,
defined in every well, and not redundant with one already kept. **The virus labels are never used
here**, so the selection cannot manufacture the separation tested in step 2. This leaves **21
features**, or **8** under a stricter redundancy threshold — the set to use for anything fitted,
since 21 features on 23 wells is p ≈ n. Selection thresholds and pipeline constants are both swept
to show the result does not hinge on them, and the whole pipeline is rerun on the 30 min window
(`well-features-t30/`).

### 2. Do the conditions separate? (`distinguishability/`, `statistical_analysis/`)

| test | result |
|---|---|
| **PCA** (labels unused) | 3 axes carry 85–88 % of the variance; PC1 is almost purely condition in the 8-feature set (η² = 0.81 vs 0.27 chance), imaging plate ≈ 0 |
| **LDA**, leave-one-well-out vs shuffled labels | 0.74 (7 arms) and **0.96** (5 arms, NL63 merged) against a 0.11–0.20 null, p = 0.005 (floor) |
| **Best feature pair**, exhaustive search with a search-level null | `seg_logD_CI_mean` + `rgT_logRg_T5_var` wins all four searches: 0.78–0.87 accuracy, p = 0.0005 (floor) |
| **PERMANOVA**, whole fingerprint | condition given batch: R² = 0.31, p < 0.001 |

Per-feature linear models (condition + imaging batch, permutation p-values, FDR correction) agree:
**11 of the 21 features differ by condition**, led by free-state and bound-state diffusivity, track
duration and straightness (partial η² = 0.73–0.84). Details and caveats in
[`distinguishability/RESULTS_t0.md`](distinguishability/RESULTS_t0.md).

### 3. Biological interpretation

- **Wuhan engages the surface most tightly.** It has the lowest bound-state diffusivity in both cell
  lines, the longest tracks, and reaches the highest particle density from a tenth of the inoculum
  of the other conditions — consistent with avid, multivalent engagement of attachment factors such
  as heparan sulfate.
- **Omicron BA.1 sits between Wuhan and NL63** on exactly that axis, consistent with its reported
  shift away from heparan-sulfate-dependent attachment, despite sharing ACE2 with Wuhan.
- **Inactivated NL63 is indistinguishable from active NL63.** Nearly every LDA error is
  active ↔ inactive within one cell line, and merging the two arms removes almost all error. A
  negative result, and an informative one: inactivation does not change the surface-exploration
  signature the way a different virus does.
- **Cell line acts on a separate axis** — the spread of the radius of gyration, not diffusivity —
  so virus identity and host surface are read out by different descriptors. **But LLC was imaged in
  a single session**, so every cell-line difference is confounded with that session's batch effect.
- **Density is a mediator, not a nuisance.** More virions bound is part of what differs between
  conditions, so it is reported rather than residualised away by default.
