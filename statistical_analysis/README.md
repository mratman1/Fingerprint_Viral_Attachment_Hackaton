# Statistical analysis — does the fingerprint differ between conditions?

Takes the per-well feature tables from [`../well-features/`](../well-features) and tests the conditions **per feature** (linear models) and for the **whole fingerprint** (PERMANOVA). `t0_condition_tests.py` fits the models into `t0_stats_out/`; `plot_t0_results.py` draws the figures.

## Run

```bash
R=../well-features/results
python t0_condition_tests.py --features $R/features_t0_per_well.csv --meta $R/metadata_t0_per_well.csv \
                             --covs $R/covariates_t0_per_well.csv --manifest $R/feature_manifest_t0.csv \
                             --out t0_stats_out
python plot_t0_results.py    --features $R/features_t0_per_well.csv --meta $R/metadata_t0_per_well.csv \
                             --results t0_stats_out --out .
```

Needs `numpy`, `pandas`, `scipy`, `statsmodels`, `matplotlib`. Options: `--nperm 10000`, `--seed 0`, `--adjust cov_logdens`.

## Which features separate which conditions

![Standardized effect per feature and contrast](fig1_effect_heatmap.png)

Each cell shows how far apart two conditions are for one feature, measured in residual standard deviations so that all features share a scale. The values come from a linear regression fitted per feature with condition and imaging session as predictors, on the 23 wells; the well is the unit because condition is assigned per well, and session enters as a fixed effect since three sessions are too few to estimate a variance. Fractions are logit-transformed first. Red means the first condition is higher, blue the second, and the scale is clipped at ±3. Dots mark differences that survive permutation testing (10 000 reshuffles of the condition labels) with Benjamini–Hochberg FDR correction at 0.05.
Rows are grouped by feature family: `seg_` per motion state, `run_` dwell times, `trk_` whole track, `rgT_` classification-free.

Inactivation does not change the signature, but virus identity does. Omicron sits between the Wuhan and NL63 strains, and `seg_logD_free_med` flips sign between the Wuhan and NL63 contrasts, which is what makes it one of the strongest discriminators.

## Other outputs

| file | contents |
|---|---|
| `condition_anova.csv` | per feature: condition F-test, partial η², batch test, interactions |
| `contrasts_pooled.csv` | the estimates behind the heatmap, with CIs |
| `contrasts_by_cell.csv` | the same, per cell line |
| `batch_effects.csv` | session effects per feature |
| `covariate_diagnostics.csv` | collinearity of each covariate with condition (VIF) |
| `permanova.csv` | whole-fingerprint test: condition given batch |

`plot_t0_results.py` also writes `fig2_condition_vs_batch.png` (partial η² condition vs session) and `fig3_wells_key_features.png` (per-well values of six key features).

## Caveats

- **LLC was imaged in a single session**, so cell line and batch cannot be separated.
- **Density is not adjusted for by default**: at well level it is ~90 % explained by condition + batch, so adjusting removes the signal it is meant to control. Use `--adjust cov_logdens` and report both.
