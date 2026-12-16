# Per-well feature vectors — the **30 min** acquisition window

A fork of [`../well-features/`](../well-features) that runs the same pipeline on the
`30min` window instead of `t0`. Same methods, same thresholds, separate scripts and
separate outputs, so **running this cannot change the t0 results**.

The methods are documented once, in
[`../well-features/README.md`](../well-features/README.md) — what a feature is, the five
quality checks, the precedence of verdicts, the Kaplan–Meier dwell estimator, the
stability sweep and the constants check all apply here unchanged. Feature naming and
units are in [`../well-features/feature_reference.pdf`](../well-features/feature_reference.pdf);
that document describes the t0 feature set, so the naming conventions transfer but the
specific 20 features below do not all appear in it.

This file records only what is **different**, which is more than the window.

## Run

```bash
python3 -I make_features.py /path/to/SARS2_surface_dynamics_hackathon   # ~13 s
python3 -I select_features.py /path/to/dataset --splits 20              # ~16 s
python3 -I check_constants.py /path/to/dataset                          # ~65 s
```

Flags are those of the t0 scripts; `--window` defaults to `30min` here.

## Outputs

| file | shape | contents |
|---|---|---|
| `results/features_30min_per_well.csv` | 12 × 21 | the 20 selected observables |
| `results/features_30min_compact_per_well.csv` | 12 × 9 | the 8-feature set, pruned at 0.75 |
| `results/metadata_30min_per_well.csv` | 12 × 12 | what each well is, plus the density columns |
| `results/covariates_30min_per_well.csv` | 12 × 23 | acquisition settings, QC rates, support counts |
| `results/feature_manifest_30min.csv` | 87 × 15 | every diagnostic behind every verdict |
| `results/constant_sensitivity_30min.csv` | 20 × 11 | each kept feature against each perturbed constant |
| `results/provenance_30min.json` | — | `pipeline_id` and the constants behind this run |

## How this window differs from t0

**Half the wells and a fifth of the movies.** 12 wells, 4 movies each, 48 movies in all
(every one passes QC) — against 23 wells and 223 movies at t0. The 12 cover all four
conditions in both Calu-3 replicates and four LLC wells, so no condition is lost, but
every per-well number rests on four fields of view.

**The particles are much less mobile.** C+I takes 77 % of segments against 65 % at t0,
`directed` falls to 478 segments from 2 857, and the share of tracks with
R_g(1 s) < 100 nm rises from 27 % to 49 %. This is the window's main biological signal
and it is *why* several t0 features do not survive here: a class with too few members
per well stops being measurable.

**Three parameters were re-derived rather than inherited**, by the rules the t0 pipeline
states:

- `RMST_TAU_S` → `{CI: 2.0, free: 2.0, directed: 0.5}`. The rule is the largest round
  horizon at which every well still has ≥ `MIN_SUPPORT` runs at risk; at this window
  that is 2 s for C+I and free. **`directed` has no valid horizon at all** — the
  thinnest well has 6 runs at risk at 0.5 s and none at 1 s — so the value shipped is
  simply the largest estimable one, and the support floor then NaNs the column in the
  thin wells and the sparse gate drops it. Directed *dwell* is not measurable at 30 min.
- `KEEP` and `KEEP_COMPACT` are re-selected from scratch. Freezing the t0 lists here
  would have shipped columns that do not pass this window's own checks.

## Two limitations that do not exist at t0

**1. Check 2 (instrument) and the density annotation could not run.** Both correlate a
feature against a covariate *within* `cell_line × replicate` groups, and this window's
12 wells make three groups of four. `spearman()` refuses fewer than five finite pairs —
a rank correlation on four points can take only a handful of values — so both return NaN
for all 87 candidates and the NaN-safe gates skip them. Lowering `MIN_GROUP` to 4 was
tested and changes nothing, so it is left at 5.

The consequence must be stated plainly: **nothing in this window has been shown to be
free of a frame-interval trend — it has not been testable.** The t0 run, where the check
does work, rejected nothing on it (largest |`instr_rho`| 0.43 against a 0.6 gate), which
is weak reassurance and not a substitute. Likewise `rho_density` is empty here, so the
"report raw and density-residualised" advice in the t0 README cannot be checked per
feature at this window.

**2. Split-half means 2 movies against 2.** With four movies per well each half is a
pair of fields of view. The resulting `rel_split` is noisier than at t0 in both
directions — it can fail a good feature and, less often, pass a poor one. It is not
obviously worse on average (median `rel_split` over candidates is 0.780 here against
0.772 at t0), but a single number from this window carries less weight than the same
number from t0.

## How much agrees with t0

Only **6 of the 20** main features are common to both windows:
`seg_logD_free_med`, `seg_alpha_free_mean`, `seg_aniso_CI_med`, `trk_fracfree_mean`,
`rgT_logRg_T1_var`, `rgT_logRg_T5_mean`. The compact sets share two,
`seg_logD_free_med` and `trk_logdur_mean`.

**That overlap is not a validation of either set, and a low overlap is not a failure of
one.** Selection keeps whichever member of a correlated family is marginally the most
reliable, and with a different number of wells, different movie counts and a genuinely
different motion mixture, a different member wins. The honest reading is that the
*quantities* agree more than the column names do. Do not treat the 6 shared names as
"the reproducible features" without checking the families they came from in the two
manifests.

## Comparing the two windows

The tables are **not row-aligned**: 12 wells here, 23 at t0, and the 12 are a subset.
Join on `well_id`. Only columns present in both files can be compared directly, and a
paired comparison runs over the 12 wells that appear in both.

The two pipelines are forks of one codebase. A fix made in one should be made in the
other; the only intended differences are the window default, the three re-derived
parameters above, and the `MIN_GROUP` comment.
