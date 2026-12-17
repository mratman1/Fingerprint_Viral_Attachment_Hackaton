# Trajectory fingerprinting of viral surface dynamics

Machine Learning for Microscopy Hackathon, task 1.26 — EPFL.
Team: [Elisa Messori](https://github.com/e-messori), [Mateusz Ratman](https://github.com/mratman1),
[Alessandro Rizzi](https://github.com/alessandro697), Frederic Leis,
[Parya Mortazavi](https://github.com/parya-mortazavi).

Before a virus binds its entry receptor it can first engage attachment factors on the
cell surface, so two viruses sharing a receptor may still explore the surface
differently. **The task:** turn single-particle trajectories and their DC-MSS
segmentation into physical descriptors, and use them to compare SARS-CoV-2 (Wuhan,
Omicron BA.1) and HCoV-NL63 (active, inactivated) on Calu-3 and LLC cells.

**The approach in one line:** one feature vector per well, selected without ever
looking at the virus labels, then condition-aware analysis on top of it.

**The write-up is [`report.pdf`](report.pdf)** — two pages, the whole argument. This
README is how to reproduce it.

The unit of analysis is the **well in one acquisition window**: 23 wells at t0, 12 of them
imaged again at +30 min (one of those a third time at +60 min, too few to analyse).
Movies and tracks within a well are not independent, so they are never counted as replicates.
Methods are documented in [`docs/`](docs/).

## Where the data goes

The raw dataset is the organisers'; it is **not** redistributed here. Put their three
folders — `wells/`, `tables/`, `metadata/` — inside `SARS2_surface_dynamics_hackathon/`,
which already holds their `OG_README.md` (task description), `DATA_DICTIONARY.md`
(column reference) and `code/` (starter notebook). That folder is treated as read-only
and is passed to every script as an argument; `.gitignore` keeps the data out of git.

```
SARS2_surface_dynamics_hackathon/   organisers' material + the raw data you drop in
code/features/                      per-well feature vectors: build, select, sweep
code/feature_analysis/              PCA, LDA, clustering, best feature-pair search
code/statistics/                    per-feature tests and the whole-fingerprint test
results/t0/  results/30min/         the per-well tables these produce (committed)
docs/                               how each method works, and why
report.pdf  report.tex              the submission write-up, and its source
```

Python ≥ 3.10. `numpy` and `pandas` throughout, `pyarrow` for the feature cache,
`matplotlib` for anything that draws, `scikit-learn` for `lda.py`, and `scipy` +
`statsmodels` for `code/statistics/`. Figures and caches are git-ignored — rerun to
regenerate them.

## Run it

`DS` is the dataset folder; `--window` is `t0` (default) or `30min`. Run the scripts
with `python3 -I`, which keeps the untrusted dataset folder off the import path.

### 1 · Features — `code/features/`

```bash
cd code/features
python3 -I make_features.py    $DS --window=t0                #  ~40 s
python3 -I select_features.py  $DS --window=t0 --splits 20    #  ~45 s
python3 -I check_constants.py  $DS --window=t0                #  ~3 min
python3 -I plot_selection_funnel.py --svg                     #  the funnel figure
./build_doc.sh                                                #  the feature PDF
```

- **`make_features.py`** reads nothing but the dataset and writes the per-well tables
  into `results/<window>/`: 87 candidate descriptors per well — diffusion coefficients
  and moment-scaling slopes per motion state, radius of gyration at fixed observation
  times, anisotropy, track duration and straightness, state fractions, and Kaplan–Meier
  dwell times — of which it ships the selected 21 (and a compact 8). Add `--all` for
  every candidate, `--outdir=PATH` to write elsewhere.
- **`select_features.py`** decides *which* candidates are measurable at all, using five
  condition-blind checks (split-half by movie, movie-resampling reliability, weighting
  consistency, a frame-interval test, redundancy). It never sees the virus labels. It
  writes `feature_manifest_<window>.csv` — every diagnostic behind every verdict — and
  prints a ready-to-paste `KEEP` tuple.
- **`check_constants.py`** re-runs the pipeline with each hand-chosen constant perturbed
  and reports whether the wells keep their order, into
  `constant_sensitivity_<window>.csv`.
- **`plot_selection_funnel.py`** draws the funnel — 87 candidates to 21 or 8, step by
  step — from the manifests alone; it reads no dataset. One window per run
  (`--window=30min` for the other), `--svg` also writes the copy `docs/` embeds:
  [`docs/selection_funnel.svg`](docs/selection_funnel.svg)

### 2 · Do the conditions separate? — `code/feature_analysis/`

```bash
cd code/feature_analysis
R=../../results

# output lands in results/feature_analysis/<n>_features/, so the 21- and
# 8-feature runs never overwrite each other
python3 -I pca.py        $R/t0/features_t0_per_well.csv
python3 -I lda.py        $R/t0/features_t0_per_well.csv
python3 -I separation.py $R/t0/features_t0_per_well.csv
python3 -I clustering.py $R/t0/features_t0_per_well.csv

# the compact set, and the 5-class variant (--out keeps it off the 7-class run)
python3 -I lda.py $R/t0/features_t0_compact_per_well.csv
python3 -I lda.py $R/t0/features_t0_per_well.csv --classes 5 --out $R/feature_analysis/c5

# takes no feature table: straight from the raw tracks
python3 -I trajectory_msd.py --metric msd        # or --metric fracfree
```

- **`pca.py`** — unsupervised check: labels never used, and each axis is reported with
  the share of its variance that sits between conditions, between cell lines and
  between plates. Writes an interactive `pca_3d.html` too.
- **`lda.py`** — supervised, scored by **leave-one-well-out** accuracy against a
  label-shuffled null, with the confusion matrix. `--classes 7` keeps NL63 active and
  inactive apart, `--classes 5` merges them.
- **`separation.py`** — searches every feature pair for the one that separates the
  conditions best, ranked by leave-one-well-out accuracy, against a null that repeats
  the whole search on shuffled labels.
- **`clustering.py`** — the unsupervised counterpart: k-means with k = 5 in five
  representations, never shown the labels, scored against the true conditions by
  adjusted Rand index with a shuffled-label null. Read the **out-of-fold** LDA row.
- **`trajectory_msd.py`** — one plain number per condition straight from the spot
  files (`--metric msd`, or `fracfree` for free-state time), drawn as a bar per
  condition with one dot per well. Independent of the feature pipeline, own QC.

The metadata table is found automatically beside the feature table. Pass the 21-feature
set for description and the compact 8 for anything fitted.

### 3 · Per-feature tests — `code/statistics/`

```bash
cd code/statistics
R=../../results
python3 -I t0_condition_tests.py --features $R/t0/features_t0_per_well.csv \
    --meta $R/t0/metadata_t0_per_well.csv --covs $R/t0/covariates_t0_per_well.csv \
    --manifest $R/t0/feature_manifest_t0.csv --out $R/statistics/unadjusted
python3 -I plot_t0_results.py --features $R/t0/features_t0_per_well.csv \
    --meta $R/t0/metadata_t0_per_well.csv --results $R/statistics/unadjusted \
    --out $R/statistics/figures
```

- **`t0_condition_tests.py`** — per feature, `y ~ condition + batch`, with Freedman–Lane
  permutation p-values, Holm and FDR correction, all pairwise contrasts, and a PERMANOVA
  on the whole fingerprint. `--adjust cov_logdens` repeats it density-adjusted.
- **`plot_t0_results.py`** — effect heatmap, condition-vs-session η², per-well values of
  six key features.

## Results

Committed tables, one row per well, all keyed on `well_id`:
`features_<window>_per_well.csv` (21 selected features at t0, 20 at 30 min),
`features_<window>_compact_per_well.csv` (8, pruned harder, for fitting),
`metadata_` and `covariates_`, plus `feature_manifest_`, `constant_sensitivity_` and
`provenance_` (quote its `pipeline_id` when you circulate numbers).

| test | result |
|---|---|
| **PCA**, labels unused | 3 axes hold 85–88 % of variance; PC1 ≈ pure condition (η² = 0.81 vs 0.27 chance), plate ≈ 0 |
| **LDA**, leave-one-well-out vs shuffled labels | 0.74 (7 arms), **0.96** (5 arms) vs a 0.11–0.20 null, p = 0.005 (floor) |
| **Best feature pair**, exhaustive + search-level null | `seg_logD_CI_mean` + `rgT_logRg_T5_var`, 0.78–0.87 accuracy, p = 0.0005 (floor) |
| **Linear model per feature** | 11 of 21 differ by condition (FDR), partial η² up to 0.84 |
| **PERMANOVA**, whole fingerprint | condition given batch: R² = 0.31, p < 0.001 |

Caveats and the full tables: [`results/feature_analysis_t0.md`](results/feature_analysis_t0.md).

**Biological interpretation**

The observed differences may reflect variations in how viral particles engage with the
host-cell surface before entry. Initial attachment, potentially facilitated by cofactors such
as heparan sulfate (reported for both SARS-CoV-2 and HCoV-NL63), may influence particle
retention and subsequent engagement with ACE2. In this context, residual mobility within
confined and immobile states could provide insight into the degree of physical restriction
following cell-surface engagement, while displacement heterogeneity among trajectories longer
than 5 seconds may reflect differences in the consistency of these interactions. The distinct
profiles of Wuhan, Omicron and NL63, as well as the cell-dependent differences observed for
NL63, could therefore point to variations in their early interactions with the cellular
environment. Perturbing heparan sulfate and independently quantifying viral attachment,
internalisation and amplification would help determine whether these kinetic differences
reflect distinct entry processes.

## Documentation

| file | what it covers |
|---|---|
| [`report.pdf`](report.pdf) | the submission write-up: dataset, state merge, feature selection, results, interpretation (source: `report.tex`) |
| [`docs/features.md`](docs/features.md) | what a feature is, the five selection checks and their thresholds, the Kaplan–Meier dwell estimator, the constants sweep, how to use the two feature sets, and the 30 min window |
| [`docs/feature_analysis.md`](docs/feature_analysis.md) | PCA, shrinkage LDA, clustering, the pair search, the three rankings and why F alone misleads |
| [`docs/statistics.md`](docs/statistics.md) | the OLS model, Freedman–Lane permutations, every output table, and what the p-values are worth |
| [`docs/feature_reference.pdf`](docs/feature_reference.pdf) | every selected feature: definition, units, class, caveats |
| [`docs/biological_interpretation.pdf`](docs/biological_interpretation.pdf) | the mechanistic reading of the results: attachment factors, and what would test it |
