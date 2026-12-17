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

```
├── SARS2_surface_dynamics_hackathon/   dataset folder + exploratory analyses
│   ├── OG_README.md, DATA_DICTIONARY.md  original task description and column reference
│   ├── code/                         organisers' starter notebook and helpers
│   ├── analysis_diffusion_MR/        MSD from raw localisations: curves, fixed-lag bars,
│   │                                 paired Wuhan vs Omicron comparison on Calu-3
│   ├── classes_fraction_dwelltime/   motion-state occupancy over time and per-well fingerprints
│   │                                 (notebook + utils/, figures in results/t0 and results/30min)
│   └── statistical_analysis/         well-level tests (ANOVA, contrasts, PERMANOVA) and
│                                     movie-level mixed models, with their output tables
├── well-features/                    main pipeline: one feature vector per well (t0 window),
│                                     feature selection, constants check, feature_reference.pdf
├── well-features-t30/                same pipeline for the 30 min window (separate outputs)
└── distinguishability/               PCA, LDA and best feature-pair search on the per-well tables
```

**Flow:** dataset → `well-features/` (or `well-features-t30/`) → per-well feature tables in
`results/` → `distinguishability/` and `statistical_analysis/`.

The raw data (`wells/`, `tables/`, `metadata/`) is not committed: place it in
`SARS2_surface_dynamics_hackathon/` locally. Each pipeline folder has its own README with run
instructions.

## Summary of the solution

The unit of analysis throughout is the **well at a specific acquisition window** (23 distinct wells; 3 acquisition windows (t0, t0+30min, t0+60min)). Movies and tracks within a well are not independent, so they are never counted as replicates.

1. **Quality control.** Drop movies that fail QC and degenerate tracks (edge-clipped detections
   that were never properly localised), without trimming genuinely immobile particles.
2. **Physical descriptors per well** (`well-features/`). From the DC-MSS segmentation, compute 87 candidate descriptors per well: diffusion coefficients and moment-scaling slopes per motion state, confinement scale (radius of gyration at fixed observation times), anisotropy, track duration and straightness, state fractions, and dwell times. Dwell times use Kaplan–Meier restricted mean survival time on runs of the same state, because most runs are cut off before they end.
3. **Condition-blind feature selection.** Keep a descriptor only if it is a reproducible measurement: stable across split halves of a well's movies, not dominated by movie-to-movie noise, insensitive to weighting and frame interval, defined in every well, and not redundant. The virus labels are never used here. This gives 21 features (plus a compact, less correlated set of 8 for model fitting). Both the selection thresholds and the pipeline constants are swept to show the result does not hinge on them. The same pipeline is rerun on the 30 min window (`well-features-t30/`).
4. **Complementary views.** Ensemble MSD curves from the raw localisations (`analysis_diffusion_MR/`) and motion-state occupancy over time (`classes_fraction_dwelltime/`).
5. **Do the conditions separate?** (`distinguishability/`) PCA as an unsupervised check, LDA scored by leave-one-well-out accuracy against a label-shuffled null, and a search for the feature pair that best separates the conditions.
6. **Statistical testing** (`statistical_analysis/`). For each feature, a linear model of condition + imaging batch, with permutation p-values and multiple-testing correction. A PERMANOVA tests the whole fingerprint. Particle density is treated as part of the biology rather than as noise, so analyses are reported both raw and density-adjusted.

**Main result:** the fingerprint differs by condition after accounting for batch (PERMANOVA
R² = 0.36, permutation p < 0.001). The strongest single descriptors are free-state diffusion,
track duration and dwell times in the free and confined/immobile states. LLC cells were imaged
in a single session, so cell-line differences cannot be separated from that session's batch
effect.
