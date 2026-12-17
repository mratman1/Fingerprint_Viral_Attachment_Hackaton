# Distinguishability of the t0 fingerprint — results

The three scripts in `code/distinguishability/` were run on the two t0 per-well feature
tables produced by `code/features/`: the **21-feature** main set (`features_t0_per_well.csv`, redundancy pruned at
ρ ≤ 0.90) and the **8-feature compact** set (`features_t0_compact_per_well.csv`, pruned at ρ ≤ 0.75).
Unit of analysis: the well. 23 wells, 7 condition arms (cell line × virus × NL63 activity), or 5 arms
when NL63 active and inactive are merged (`--classes 5`).

Commands (figures land in `results/distinguishability/<tag>/` and are not committed —
`.gitignore` excludes `*.png`; the methods are in [`docs/distinguishability.md`](../docs/distinguishability.md)):

```bash
cd code/distinguishability
R=../../results
python3 -I pca.py        $R/t0/features_t0_per_well.csv --out $R/distinguishability/pca_21
python3 -I lda.py        $R/t0/features_t0_per_well.csv --classes 7 --out $R/distinguishability/lda_21
python3 -I separation.py $R/t0/features_t0_per_well.csv --classes 7 --out $R/distinguishability/sep_21
# and the same three with features_t0_compact_per_well.csv (tags *_8)
# and with --classes 5 (tags *_c5)
```

## 1. PCA — unsupervised, labels never used

η² is the share of an axis that sits between conditions rather than within them; with 23 wells and
7 arms, **chance is 0.273**.

| set | PC1 | PC2 | PC3 | first 3 | PC1 η² condition | PC1 η² cell line | η² plate (PC1–3) |
|---|---|---|---|---|---|---|---|
| 21 | 50.4 % | 26.7 % | 7.6 % | 84.8 % | 0.565 | 0.474 | ≤ 0.018 |
| 8  | 46.6 % | 33.2 % | 8.2 % | 88.0 % | **0.810** | 0.124 | ≤ 0.253 (PC3) |

Three axes carry ~85–88 % of the variance in both sets, and condition structure is visible without
supervision: in the 21-feature set PC1 mixes condition (0.565) with cell line (0.474), while in the
compact set PC1 is almost purely condition (0.810, SARS-CoV-2 left, NL63 right) and cell line is
displaced to PC2 (0.534). Imaging plate is near zero on PC1–PC2 in both sets.

## 2. LDA — leave-one-well-out, against a label-shuffled null

Shrinkage LDA (Ledoit–Wolf, `solver="eigen"`), each well held out in turn, 200 relabelings.
The p-value floor is 1/201 = 0.005.

| set | classes | LOO accuracy | baseline | fitted F on LD1 | null accuracy (mean / max) | p |
|---|---|---|---|---|---|---|
| 21 | 7 | 0.739 | 0.174 | 106.5 | 0.113 / 0.348 | 0.005 |
| 8  | 7 | 0.696 | 0.174 | 51.9  | 0.110 / 0.391 | 0.005 |
| 21 | 5 | **0.957** (22/23) | 0.348 | 141.2 | 0.196 / 0.435 | 0.005 |
| 8  | 5 | **0.957** (22/23) | 0.348 | 77.5  | 0.200 / 0.522 | 0.005 |

Every run is far outside its own null, including the null's maximum over 200 shuffles.

**Where the errors are.** At 7 classes almost every mistake is NL63 **active ↔ inactive** within the
same cell line (5 of the 6 errors with 21 features; 5 of 7 with 8 features). Calu-3 Wuhan and Calu-3
Omicron are placed perfectly by the 21-feature set. Merging the two NL63 arms removes essentially all
of the error: at 5 classes both sets miss a single well, and not the same one (21: one Calu-3 NL63 well
called Omicron; 8: one Calu-3 Wuhan well called Omicron).

So the fingerprint separates **virus and cell line** cleanly, and does **not** reliably separate
heat-inactivated NL63 from active NL63 — a negative result that is itself informative: inactivation
does not change the surface-exploration signature the way a different virus does.

## 3. Best feature pair — exhaustive search with a search-level null

`separation.py` scores every pair (210 pairs for 21 features, 28 for 8) by leave-one-well-out accuracy
and repeats the whole search on shuffled labels 2000 times, so the null accounts for the search itself.

**The same pair wins all four searches: `seg_logD_CI_mean` + `rgT_logRg_T5_var`.**

| set | classes | pairs searched | LOO accuracy | F | F of best combination | p |
|---|---|---|---|---|---|---|
| 21 | 7 | 210 | 0.783 | 9.74  | 38.3 | 0.0005 |
| 8  | 7 | 28  | 0.783 | 9.74  | 38.3 | 0.0005 |
| 21 | 5 | 210 | 0.870 | 14.36 | 54.2 | 0.0005 |
| 8  | 5 | 28  | 0.870 | 14.36 | 54.2 | 0.0005 |

p = 0.0005 is the floor (1/2001); for the 28-pair search at 5 classes the null's 95th
percentile is ≈ 0.52, i.e. searching 28 pairs on shuffled labels already buys you half the wells.

The 21- and 8-feature rows are *identical*, not merely similar, because both winning features survive
the ρ ≤ 0.75 prune and are in the compact set. Shrinking the search space from 210 pairs to 28 costs
nothing here and carries the smaller multiple-comparison burden. Below the winner the rankings
diverge (at 7 classes the 21-set's runners-up — `rgT_logRg_T1_var`, `seg_logD_free_med`,
`trk_logdur_med` — are all paired with `rgT_logRg_T5_var` at 0.609), but no pair in either set
beats it.

**Why that pair.** `seg_logD_CI_mean` orders the viruses along x (Wuhan ≈ −3.5, Omicron intermediate,
NL63 ≈ −2.0) and `rgT_logRg_T5_var` separates the cell lines along y (the four LLC NL63 wells sit at
0.03–0.05, Calu-3 wells spread over 0.08–0.43). Two axes answering two different questions, which is
exactly why it beats pairs with a higher F.

**Do not rank by F alone.** The highest-F pair is `trk_straight_mean` + `seg_logD_CI_mean`
(F = 26.4 at 5 classes, η² = 0.854) and it places only 74 % of wells correctly: the two features order
the conditions the same way, so the cloud collapses onto one stretched diagonal. Because z-scoring
fixes each feature's total variance, ranking pairs by F is identical to taking the top two single
features, and it can neither reward complementarity nor punish redundancy. The single-feature F ranking
is `seg_logD_CI_mean` (16.5), `trk_straight_mean` (15.7), `trk_logdur_med` (12.1), `seg_logD_free_med`
(10.7).

## 4. Caveats

- **The pair is selected and scored on the same 23 wells.** The permutation null corrects for the
  search, so the p-value is honest, but 0.870 is optimistic as an estimate of out-of-sample
  performance. Use the pair search to decide *which two features*, and the LDA to say *how well*.
- **At 7 classes a single pair (0.783) beats the full 21-feature LDA (0.739).** With 23 wells and 21
  features the LDA is over-parameterised even with shrinkage; at 5 classes it wins as it should
  (0.957 vs 0.870).
- **LLC was imaged in a single session**, so cell-line differences cannot be separated from that
  session's batch effect. Everything above that loads on cell line inherits this confound.
- Imaging plate is near zero on the leading PCs, so plate is not driving the condition structure
  within Calu-3.
- t0 only. The 30 min window has its own tables in `results/30min/`, and its own
  selected features: only 6 of the 20 names are shared with t0.
