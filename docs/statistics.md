# Statistics: per-feature tests and the whole-fingerprint test

How `code/statistics/` tests the t0 per-well tables for condition effects. Run
instructions are in the [root README](../README.md). Needs `statsmodels` in addition to
the rest of the stack.

The unit is the **well**, one row per well, all 23 (Calu-3 and LLC).

## The model

```
batch = imaging session = <cell line>_<replicate>     (Calu3_D1, Calu3_D2, LLC_D1)

y ~ condition + batch [+ adjusted covariates]         ordinary least squares, per feature
```

Batch is a **fixed** effect: with three sessions a random-effect variance cannot be
estimated, so a mixed model at well level would add nothing. (A mixed model earns its
keep one level down — movie-level features with a random intercept per well.)

Two consequences of the design, and neither can be fixed by analysis:

- **Cell line is nested in batch.** LLC was imaged in one session only, so the
  LLC-vs-Calu-3 difference and that session's batch effect are the same contrast under
  a different name. Any statement about cell line is a statement about one session.
- **Calu-3 D2 vs D1 is a pure batch effect**, which is what makes it the reference for
  how large a session effect can be here.

**Transforms.** Features whose name contains `frac` or starts with `occ_` are logit
transformed; legacy `D_eff*` / `*duration*` columns are log transformed; features
already on a log scale (name contains `log`) are left alone, and their contrasts are
reported as fold changes exp(difference).

**Permutations use Freedman–Lane**, not naive label shuffling: residuals of the
*reduced* model (`y ~ batch [+ covariates]`) are shuffled within batch and added back
to the reduced-model fit. Without covariates this is the same as permuting condition
labels within each session, which is the exchangeability the design actually supports.
`--nperm` defaults to 10 000, `--seed` to 0.

## Outputs

| file | contents |
|---|---|
| `condition_anova.csv` | per feature: condition F-test (parametric and permutation p), partial η², Holm and BH-FDR adjusted p across features, batch F-test, covariate slopes if `--adjust`, and the interaction tests cond × batch and cond × cell |
| `contrasts_pooled.csv` | every pairwise condition contrast: estimate, 95 % CI, back-transformed effect, parametric and permutation p, Holm and BH-FDR per contrast across features |
| `contrasts_by_cell.csv` | the same within each cell line (Calu-3: `y ~ cond + day`; LLC: `y ~ cond`) |
| `batch_effects.csv` | session effects, labelled *pure batch* or *cell line + batch* |
| `covariate_diagnostics.csv` | for every `cov_*` column: the share of its variance explained by condition + batch, and by batch alone |
| `permanova.csv` | the whole-fingerprint test: z-scored features, Euclidean distance, condition given batch |

`covariate_diagnostics.csv` is the file to read **before** deciding to adjust for
anything. A covariate mostly explained by condition is collinear with it
(VIF = 1/(1 − R²)); adjusting for it removes condition signal and inflates the standard
errors. Particle density is the case in point — it is on the causal path, not a
nuisance, so the analysis is run both raw and `--adjust cov_logdens` and both are
reported. The size of that choice, at t0: unadjusted, 11 of 21 features differ by
condition (FDR < 0.05) and the fingerprint PERMANOVA gives R² = 0.31; adjusted for
density, **1 of 21** survives and R² falls to 0.13. Density is not a nuisance one can
remove and still have the experiment. See the density discussion in [`features.md`](features.md#using-the-output).

## Which features separate which conditions

![Standardised effect per feature and contrast](fig1_effect_heatmap.png)

Each cell is how far apart two conditions are for one feature, in residual standard
deviations so that all features share a scale; red means the first condition is higher,
blue the second, and the scale is clipped at ±3. A dot marks a difference that survives
permutation testing (10 000 reshuffles) with BH-FDR at 0.05. Rows are grouped by feature
family: `seg_` per motion state, `run_` dwell times, `trk_` whole track, `rgT_`
classification-free.

Inactivation does not change the signature, but virus identity does. Omicron sits
between the Wuhan and NL63 strains, and `seg_logD_free_med` flips sign between the Wuhan
and NL63 contrasts, which is what makes it one of the strongest discriminators.

## Figures — `plot_t0_results.py`

Reuses the loaders and transforms of `t0_condition_tests.py`, and reads that script's
output folder.

- `fig1_effect_heatmap.png` — the figure above: standardised effect (difference /
  residual SD) for every feature × pairwise contrast; a dot marks permutation FDR < 0.05.
- `fig2_condition_vs_batch.png` — partial η² of condition against imaging session, per
  feature. The diagonal is the honest reading: a feature above it is explained more by
  when it was imaged than by what was in the well.
- `fig3_wells_key_features.png` — per-well values of six key features (colour = virus,
  hollow = NL63 inactive, shape = imaging session).

## How much weight these p-values carry

With 2–3 wells per condition per session, treat the p-values as **exploratory**. Effect
sizes and consistency across sessions are the evidence; a permutation p computed from
23 wells is a summary of a small design, not a verdict. The whole-fingerprint PERMANOVA
is the more robust of the tests here, because it does not spend its power on 21 separate
questions.
