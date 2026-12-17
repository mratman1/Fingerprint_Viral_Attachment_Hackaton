# Fingerprint_Viral_Attachment_Hackaton
Microscopy Hackaton Submission 1.26 EPFL 

## Repository structure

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
