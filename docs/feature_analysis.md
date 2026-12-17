# Distinguishability: PCA, LDA, clustering and the feature-pair search

How `code/feature_analysis/` asks whether the per-well fingerprints separate the
conditions, and what each answer is worth. Run instructions are in the
[root README](../README.md); the numbers for the t0 window are in
[`results/feature_analysis_t0.md`](../results/feature_analysis_t0.md).

`pca.py`, `lda.py`, `separation.py` and `clustering.py` read a per-well feature table
from `results/<window>/` and the metadata table beside it, joined on `well_id`;
`trajectory_msd.py` reads the dataset's spot files instead. The unit is the **well**: 23 at t0, 12 at 30 min.
Nothing here pools tracks — 73 617 tracks are not 73 617 samples, they are 23 wells.

**Which feature table to pass.** The 21-feature set is for description (PCA,
correlation structure); the 8-feature compact set is for anything *fitted* (LDA, the
pair search). 21 features on 23 wells is p ≈ n: any classifier fitted on all 21
separates the conditions perfectly and means nothing. Both are run in practice, and
agreement between them is part of the evidence — see
[`features.md`](features.md#using-the-output).

**Classes.** `--classes 7` keeps every arm separate (cell line × virus, with NL63
active and inactive apart); `--classes 5` merges the two NL63 arms. The difference is
not cosmetic: at 7 classes almost every error is NL63 active ↔ inactive, so the two
runs together say *what* the fingerprint can and cannot resolve.

## PCA — `pca.py`

Unsupervised, and deliberately so: the labels are never used to build the axes, so
structure that appears cannot have been put there by the analysis. Features are
z-scored (each column to mean 0, SD 1 — otherwise a feature in µm²/s would dominate
one in dimensionless straightness), then the well × feature matrix is decomposed by
SVD. NumPy only; no scikit-learn.

For each axis the script reports **η²**, the share of that axis's variance that sits
*between* groups rather than within them, for three groupings: condition, cell line
and imaging plate. η² has a chance level — with 23 wells and 7 arms it is 0.273, and
the script prints it — because any random axis divided into 7 groups shows some
between-group spread. An η² near chance means the axis carries no group structure; the
plate row is the one to read as a warning light.

Outputs: `pca_scores.png` (wells on PC1–PC2), `pca_loadings.png` (which features build
each axis) and `pca_3d.html`, an interactive PC1–PC3 scatter that opens in any browser.

## LDA — `lda.py`

Supervised, and therefore scored honestly rather than fitted and admired.

- **Shrinkage LDA** (Ledoit–Wolf, `solver="eigen"`). With 23 wells the within-class
  covariance is singular or nearly so; shrinkage pulls it towards a diagonal by an
  amount estimated from the data, which is what makes the fit possible at all.
- **Leave-one-well-out cross-validation.** Each well is held out, the model is fitted
  on the other 22, and the held-out well is classified. The accuracy reported is over
  held-out wells only. The *fitted* separation (`F on LD1`) is reported beside it and
  is **not** a result: with p ≈ n a perfect-looking LD1 is guaranteed.
- **Permutation null.** The condition labels are shuffled and the whole procedure —
  fit, cross-validate, score — is repeated (`--permutations`, default 200). The script
  prints the null's mean *and maximum*; the maximum is the number an observed accuracy
  has to beat, since a null that occasionally reaches 0.44 by chance makes a single
  0.50 unremarkable. The p-value floor is 1/(permutations + 1).
- **Confusion matrix**, leave-one-well-out. This is where the useful reading is: *which*
  conditions are confused, not how many.

Outputs: `lda_scores.png`, `lda_loadings.png`.

## Best feature pair — `separation.py`

Searches every pair of features (210 pairs for 21 features, 28 for 8) for the one that
separates the conditions best, and reports three rankings that do **not** agree. The
difference between them is the point of the script.

| ranking | what it maximises | trust it? |
|---|---|---|
| `loo_accuracy` (default) | leave-one-well-out accuracy of a shrunk Gaussian classifier on the pair | **yes** — a pair scores only if the conditions occupy separate *regions* of the plane |
| `F` | between/within variance over the pair's own two axes | no, not alone |
| `F_best_combo` | the same ratio for the best linear combination of the pair (largest eigenvalue of W⁻¹B) | in between |

`F` is the metric as usually stated, and on this data it is actively misleading.
Because z-scoring fixes each feature's total variance, ranking pairs by F is
*identical* to ranking single features and taking the top two: it cannot reward two
features that are mediocre alone but complementary, nor punish two that are strong but
redundant. At t0 its winner (`trk_straight_mean` + `seg_logD_CI_mean`) places only 48 %
of wells correctly at 7 classes, because the two features order the conditions the same
way and the cloud collapses onto one stretched diagonal. The accuracy winner has a much
lower F and places 78 %.

**The null is for the search, not for one pair.** Searching 210 pairs and reporting the
maximum finds structure in noise, so the permutation test repeats the *entire* search on
shuffled labels (`--permutations`, default 2000) and keeps the best score each time.
The reported p is against that distribution of maxima, and the figure draws its 95th
percentile as the bar a winner must clear.

Output: `separation.png` — the winning pair in its own units, the highest-F pair beside
it for contrast, the top pairs against the null's 95th percentile, and the null
histogram.

## Clustering — `clustering.py`

The counterpart to LDA. Instead of asking how well a model *told* the labels can
recover them, it asks whether the wells group on their own: k-means with k = 5 (the two
NL63 arms merged) in five representations — all 21 features, PCA in 2D and 3D, the LDA
plane, and the winning feature pair — each scored against the true conditions by
adjusted Rand index, AMI and NMI, with a 2000-shuffle null for the ARI.

**The LDA row is circular unless it is out-of-fold.** LDA axes are built from the
labels, so scoring them on label recovery flatters them. The script projects each well
with a model fitted on the other 22 and reports that row; the in-sample row is printed
beside it only to show the size of the flattery (0.850 against 0.912 at t0). PCA and
the feature pair never see the labels at all, so their rows need no such treatment.

Output: `clustering.png`.

## One number from the raw tracks — `trajectory_msd.py`

A check that bypasses the feature pipeline: it reads the spot files, computes one
quantity per track, averages it over the well, and draws a bar per condition with one
dot per well, so the spread the bar hides stays visible. `--metric msd` takes each
track's mean squared displacement at the last lag it supports; `--metric fracfree`
takes the fraction of each track's time in the DC-MSS free state.

Two cautions. It applies its own QC to the spot files rather than reusing the feature
pipeline's, so its track and movie totals differ slightly from those in
[`features.md`](features.md). And the default metric is partly a measure of track
length, since a track's MSD curve ends where the track does — pass `--lag-s` to compare
every track at the same lag before claiming that one condition moves more than another.

Outputs: `trajectory_msd.png`, `fraction_free.png`.

## What these can and cannot say

- The pair search **selects and scores on the same 23 wells**. The permutation null
  corrects for the search, so the p-value is honest, but the accuracy is optimistic as
  an estimate of out-of-sample performance. Use the search to decide *which features*,
  and the cross-validated LDA to say *how well*.
- **LLC was imaged in a single session**, so any separation that loads on cell line is
  confounded with that session's batch effect. The PCA plate η² and the LDA confusion
  matrix are where this shows up.
- Accuracy over 23 wells takes few distinct values, so many pairs tie; `separation.py`
  breaks ties by `F_best_combo`, and a difference of one well is not a difference.
- None of this is a hypothesis test about biology. It asks whether the fingerprint
  carries condition information. Per-feature inference lives in
  [`statistics.md`](statistics.md).
