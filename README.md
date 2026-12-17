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

The unit of analysis is the **well in one acquisition window** (23 wells; t0, +30 min, +60 min).
Movies and tracks within a well are not independent, so they are never counted as replicates.
Methods are documented in each folder's own README.

### 1. Feature selection — 87 candidates → 21, or 8 (`well-features/`)

From the trajectories and their DC-MSS segmentation, 87 candidate descriptors are extracted per
well (diffusivity, confinement scale, dwell times, duration, straightness, state fractions).
A descriptor is kept only if it is a **reproducible
measurement**, i.e. stable across split halves of a well's movies, insensitive to weighting and frame
interval, defined everywhere, non-redundant. Based on thresholding, 21 or 8 features are retained.

### 2. Separation and significance (`distinguishability/`, `statistical_analysis/`)

| test | result |
|---|---|
| **PCA**, labels unused | 3 axes hold 85–88 % of variance; PC1 ≈ pure condition (η² = 0.81 vs 0.27 chance), plate ≈ 0 |
| **LDA**, leave-one-well-out vs shuffled labels | 0.74 (7 arms), **0.96** (5 arms) vs a 0.11–0.20 null, p = 0.005 (floor) |
| **Best feature pair**, exhaustive + search-level null | `seg_logD_CI_mean` + `rgT_logRg_T5_var`, 0.78–0.87 accuracy, p = 0.0005 (floor) |
| **Linear model per feature** | 11 of 21 differ by condition (FDR), partial η² up to 0.84 |
| **PERMANOVA**, whole fingerprint | condition given batch: R² = 0.31, p < 0.001 |

### 3. Biological interpretation

- **Wuhan engages the surface most tightly** — lowest bound-state diffusivity, longest tracks, and
  the highest particle density from a tenth of the inoculum: avid, multivalent attachment.
- **Omicron BA.1 sits between Wuhan and NL63** on that same axis, despite sharing ACE2 with Wuhan.
- **Inactivated NL63 is indistinguishable from active NL63** — nearly every LDA error is
  active ↔ inactive. Inactivation does not change the surface-exploration signature.
- **Cell line loads on a different axis** (spread of the radius of gyration, not diffusivity), so
  virus and host surface are read out by different descriptors. **LLC was imaged in one session**,
  so cell-line differences are confounded with batch.
- **Density is a mediator, not a nuisance**: more virions bound is part of what differs, so it is
  reported rather than residualised away.
