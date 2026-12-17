# Features: construction, selection and sensitivity

How `code/features/` turns the tracking dataset into one feature vector per well,
and why each number in `results/<window>/` is there. Run instructions are in the
[root README](../README.md); what every selected feature means, with units, is in
[`feature_reference.pdf`](feature_reference.pdf).

The same three scripts serve both acquisition windows. Only three constants differ
between them (`RMST_TAU_S`, `KEEP`, `KEEP_COMPACT`), collected in
`make_features.py` and bound by `set_window()`; everything else — feature
definitions, the five checks, the thresholds — is shared, so a fix made once is
made for both. The last section records what is different about the 30 min window.

## Outputs

One row per well, all keyed on `well_id` so they join directly. Splitting them is a
guard: only the first is meant to enter a PCA or a model.

| file | shape | contents |
|---|---|---|
| `results/t0/features_t0_per_well.csv` | 23 × 22 | the 21 selected observables |
| `results/t0/features_t0_compact_per_well.csv` | 23 × 9 | the 8-feature set, redundancy pruned at 0.75 instead of 0.9 |
| `results/t0/metadata_t0_per_well.csv` | 23 × 12 | what each well is, plus `cov_logdens` (spots per frame — particle-*frames*) and `cov_logflux` (track starts per mm² per s — particle-*number*) |
| `results/t0/covariates_t0_per_well.csv` | 23 × 23 | acquisition settings, QC rates, support counts per feature |
| `results/t0/feature_manifest_t0.csv` | 87 × 15 | every diagnostic behind every verdict, plus `stability` and `compact` |
| `results/t0/constant_sensitivity_t0.csv` | 22 × 12 | the 21 kept features plus the one compact-only feature, against each of 11 perturbed constants |
| `results/t0/provenance_t0.json` | — | `pipeline_id`, the value constants and the selected columns behind this run |

The partition is exhaustive, so a column added later cannot silently vanish. Use
`condition` (built from `variant` + `virus_state`) for the four experimental groups —
the source `virus` column is the *species*, and collapses Wuhan with Omicron and
NL63-active with NL63-inactive.

## Methods

### What a feature is

The data are nested: **well** (23) → **movie** (223) → **track** (73 617) → **segment**
(152 646), at t0. Every feature collapses a well's **tracks** or **segments** into
**mean, median and variance**. Quantities spanning decades are logged first, so `_var`
is a scale-free spread; near-binary quantities get a mean only. The dwell features are
the exception — a Kaplan–Meier curve is already a well-level estimate, so there is no
per-unit value left to take moments of, and they carry their horizon instead
(`run_rmst_CI_T5`). Naming, units, classes and block-level caveats:
[`feature_reference.pdf`](feature_reference.pdf).

Five conventions shape what is computed:

- **`unclassified` yields no class-resolved measure** — it is not a motion state but
  DC-MSS declining to name one. Those segments still feed global, track-level
  quantities.
- **Dwell times use runs, not segments.** Consecutive segments of one merged class form
  a run (152 646 → 97 802); DC-MSS cuts often at *immobile*↔*confined*, which is not a
  state change. Runs are built before any length filter, so a dropped short segment
  cannot split a run and invent a transition.
- **Transitions are competing risks.** A run ending with its track, or exiting into
  `unclassified`, is censored rather than a destination; both rates are in the covariate
  table.
- **Dwell times are Kaplan–Meier, not averages.** Only 20 % of runs are seen to end, and
  the censoring is heaviest where particles stay longest, so a mean of observed
  durations is biased down by an amount that differs between wells — and tracks are
  longer in denser wells, which is the condition. The summary is the **restricted mean
  survival time**: the area under the KM curve out to a horizon τ, i.e. the expected
  time in the state within the first τ seconds. The KM *median* would be the obvious
  choice and is undefined in most wells, because the curve never reaches 0.5. A run also
  needs an observed **entry** to be a dwell at all, so a track already running at frame
  0 contributes no first run (5.8 % of runs, not the 75 % that dropping every first run
  would cost). The correction is not cosmetic: naive and KM dwell rank the wells at
  ρ = −0.11 (C+I) and ρ = +0.04 (free), and the naive version's ρ = +0.88 correlation
  with density falls to −0.09. What KM assumes in exchange is that censoring is
  independent of the dwell process; here censoring is mostly the track ending, which is
  not obviously independent, so the bias is reduced rather than provably removed.
- **R_g is taken at fixed observation time**, converted to frames per movie as
  `n = round(T/Δt)`, so a spread in frame interval is not a spread in observation time.

### Quality control

Movies with `qc_pass == False` are dropped (one carries a placeholder 1.0 s frame
interval); only `analysis == "All"` is used. **Degenerate tracks** are dropped — an
exactly constant coordinate axis, R_g < 10 nm, or under 10 % distinct positions — i.e.
edge-clipped detections that were never localised. The criterion is *the fit did not
respond*, never *the particle moved little*, so the immobile population is not silently
trimmed. Segments under 5 points get no gyration tensor; a (well, class) block with
under 20 units is set to NaN. The stored `conf_radius` is never used: it switches
convention on `class_dcmss`, and the confined→immobile relabelling is not reproducible
from the stored columns.

### Selection is condition-blind

**No test looks at which virus is in the well.** They ask whether a number is a
measurement, not whether it separates conditions. Choosing features because they
separate conditions and then using the same 23 wells to ask whether conditions separate
would partly guarantee the answer, with no held-out wells to pay it back. Condition-aware
analysis belongs downstream, on the table these scripts produce.

Each well holds 9–18 movies. The movie is the unit that makes the first two tests
possible, which is why no movie-level feature is emitted — that level is spent on QC.

**1a · Split-half by movie** → `rel_split`. Split a well's movies in two, compute the
feature on each half, take the Spearman correlation between halves *across wells*. The
**median** over `--splits` random splits, since one split can hand a noise feature a
high correlation by chance. Splitting movies rather than tracks includes field-to-field
variation; support minima are disabled here so thin blocks register as noise, not NaN.

**1b · Movie-resampling reliability** → `rel_movie`. Compute each feature per movie, then

```
rel = max(var_between_wells − mean(var_within_well / n_movies), 0) / var_between_wells
```

the share of between-well spread that is not movie-sampling noise. A feature pooled over
10⁵ segments looks precise, but if it swings between a well's fields of view the honest
n is the number of movies. 1a tests this empirically, 1b parametrically; both must pass.

**1c · Level consistency** → `level_rho`. Compute every feature twice — pooling all
segments of a well (a virion with 8 segments counts 8 times) versus averaging within
each track first (every virion counts once) — and correlate the two rankings. Weighting
is arbitrary; a feature whose ranking depends on it is reporting the choice. The released
tables use segment weighting.

**2 · Instrument** → `instr_rho`. Spearman against `cov_frame_interval_s` **within** each
cell-line × replicate group — pooling would read the cell-line difference instead —
required to agree in sign across groups; the smallest |ρ| among agreeing groups is
reported, 0 if the sign flips. Groups with under 5 % frame-interval spread are skipped.
Exposure is constant across Calu-3 wells and is reported rather than tested.

**3 · Redundancy** → `redundant_with`. Greedy: walk survivors most-reliable-first and drop
any whose |Spearman| with an already-accepted feature exceeds the threshold. The partner
and correlation are recorded.

**Annotation, not a test** → `rho_density`, the within-replicate correlation with
`cov_logdens`. No feature is rejected for it; it is reported so a downstream result can
be checked against the density axis.

### Thresholds and precedence

A feature gets the **first** verdict it fails:

| # | verdict | threshold | flag |
|---|---|---|---|
| 1 | `unreliable (split-half)` | `rel_split` < 0.5 | `--rel-min` |
| 2 | `unreliable (movie resampling)` | `rel_movie` < 0.5 | `--relmov-min` |
| 3 | `weighting-sensitive` | `level_rho` < 0.8 | `--level-min` |
| 4 | `instrument-driven` | \|`instr_rho`\| > 0.6 | `--instr-max` |
| 5 | `sparse (missing wells)` | `n_missing` > 0 | `--max-missing` |
| 6 | `redundant` | \|ρ\| > 0.9 with a kept feature | `--red-max` |
| — | `KEEP` | passed all of the above | |

Spearman is the Pearson correlation of ranks over wells with both values finite, NaN
below 5 usable wells; groups need ≥ 5 wells for checks 2 and the density annotation.

### The funnel, step by step

Because each candidate carries the **first** verdict it fails, the counts partition the
87 candidates exactly — no feature is counted twice, and the columns below are a true
funnel. Regenerate the figure with
`python3 -I code/features/plot_selection_funnel.py --svg`; the numbers come from
`feature_manifest_<window>.csv`, nothing else.

![The t0 selection funnel](selection_funnel.svg)

The stream is the 87 candidates, and each bar is what is left of it. A rejected flow
stops at its own node one column to the right of the gate that rejected it, so width is
conserved at every split and the hierarchy reads left-to-right as well as top-to-bottom:
only the survivors run the full width. Colours follow the slide deck — magenta is the
surviving stream, coral *is this a measurement?*, purple *does it duplicate one already
kept?*

The right-hand end carries **both** survivor sets. The 21 and the 8 are not successive:
they are the same 59 measurable features pruned at |ρ| ≤ 0.90 and at |ρ| ≤ 0.75, which
is why those two thresholds are the only numbers the figure spells out, and why the
compact flow is drawn faintly — an alternative reading of the stream, not a share of it.
7 of its 8 are among the 21. Gates that reject nothing are not drawn (at t0,
the frame-interval check and the support floor); the table below keeps every step,
because a gate rejecting nothing is a result worth stating. `--window=30min` draws the
other window, where the support gate does appear.

| # | step | what it asks | gate | flag | t0: dropped → left | 30 min: dropped → left |
|---|---|---|---|---|---|---|
| 0 | candidates | everything `make_features.py` can compute | — | `--all` | — → **87** | — → **87** |
| 1a | split-half by movie | same ranking of wells from two random halves of a well's movies, median over 20 splits | `rel_split` ≥ 0.5 | `--rel-min` | 21 → 66 | 20 → 67 |
| 1b | movie resampling | between-well spread not explained by movie-sampling noise | `rel_movie` ≥ 0.5 | `--relmov-min` | 2 → 64 | 2 → 65 |
| 1c | level consistency | same ranking whether segments or tracks are weighted equally | `level_rho` ≥ 0.8 | `--level-min` | 5 → 59 | 6 → 59 |
| 2 | instrument | no consistent frame-interval trend within cell-line × replicate groups | \|`instr_rho`\| ≤ 0.6 | `--instr-max` | **0** → 59 | **0** → 59 |
| 3 | support | defined in every well | `n_missing` = 0 | `--max-missing` | **0** → 59 | 7 → 52 |
| 4 | redundancy | greedy, most-reliable-first: drop anything too correlated with an accepted feature | \|ρ\| ≤ 0.90 | `--red-max` | 38 → **21** | 32 → **20** |
| 4′ | redundancy, strict | the same walk on the same survivors of step 3 | \|ρ\| ≤ 0.75 | `--compact-red-max` | 51 → **8** | 44 → **8** |

Steps 1a–3 are quality gates: they ask whether a number is a *measurement*, and they
remove about a third of the candidates. Step 4 is **compression, not quality** — the
information in a dropped feature survives in the partner that absorbed it, which is why
4 and 4′ are alternative endings of one pipeline rather than consecutive steps. The
compact set is pruned from the 59 survivors of step 3, not from the 21, and is
therefore **not a subset** of them.

Two readings of the t0 column are worth stating plainly:

- **Checks 2 and 3 rejected nothing at t0.** The largest `instr_rho` in the dataset is
  0.43 against a 0.6 gate, and the check rejects nothing anywhere between gates of 0.5
  and 0.8. It is reassurance, not a filter, and should not be cited as if it had done
  work. At 30 min the support gate does bite (7 features), because 12 wells × 4 movies
  leaves class blocks too thin to measure — that is where directed-state dwell dies.
- **Only `--red-max` changes the answer.** It spans 6 features at 0.60 and 53 at 0.99,
  while the other four thresholds together move the kept set by at most four features
  anywhere in their range (see the sweep below).

### Sensitivity

The pipeline rests on two sets of constants, and both have been swept. Neither sweep
is a filter: both are reported so a reader can see how much of the result is a choice.

**The six thresholds above decide membership only.** They are consulted after every
feature value has been computed, so changing one never changes a number in
`features_t0_per_well.csv` — only which columns are in it. `select_features.py` replays
the whole selection over a 3 × 3 × 3 × 3 × 3 grid around the defaults (`STAB_GRID`) and
writes each feature's **`stability`**: the fraction of the 243 settings that keep it.

`--red-max` deserves its own curve, since it alone spans 6 to 53 features:

| `--red-max` | 0.60 | 0.70 | 0.75 | 0.80 | 0.85 | **0.90** | 0.95 | 0.99 |
|---|---|---|---|---|---|---|---|---|
| features kept | 7 | 6 | 8 | 12 | 13 | **21** | 34 | 53 |

There is a step between 0.85 and 0.90 — a block of features sits at |ρ| ≈ 0.86–0.90
against something already kept, so 0.90 admits them together. The two sets shipped are
the 0.90 and 0.75 columns of this table.

Kept-set size over the grid is 13–35, and that spread is almost entirely `--red-max`:
the other four knobs move the set by at most four features anywhere in range, and
`--instr-max` moves nothing at all between 0.5 and 0.8 (the largest `instr_rho` in the
dataset is 0.43). Redundancy is a *compression* dial, not a reliability one.

**12 of the 21 have `stability` = 1.00** — kept under every setting. Three are weak:
`seg_mss_free_var` (0.20) and `seg_alpha_free_mean` (0.30), which clear three gates by
under 0.05 and are genuinely marginal measurements; and `rgT_logRg_T0p1_med` (0.33),
which is reliable (`rel_split` 0.78) but sits at |ρ| ≈ 0.89 against a kept feature, so
survives only because `--red-max` is 0.9. In that second case the greedy pick between
near-duplicates turns on a third-decimal difference in `rel_split`; the pair is
interchangeable, not the survivor superior.
**A PCA run on the 12 stable features as well as on all 21 is the honest check.**

**The constants in `make_features.py` decide the values.** These matter more, because
no downstream re-analysis can undo them. `check_constants.py` recomputes every kept
feature with each perturbed and reports Spearman across the 23 wells against the
shipped values — the features are used only comparatively, so the question is whether
the wells keep their order, not whether the numbers move.

| constant | default | perturbed to | min ρ over the 21 features |
|---|---|---|---|
| `MIN_SEG_POINTS` | 5 | 4, 6 | 1.000 |
| `FRAC_DISTINCT_MIN` | 0.10 | 0.08, 0.15 | 0.998 |
| `RG_LOW_UM` | 0.10 µm | 0.08, 0.12 | 0.989 |
| `MIN_SUPPORT` | 20 | 40, 60 | 1.000 |
| `TRUNC_FRAME` | 0 | 2 | 0.997 |
| `RMST_TAU_S` | 5 / 2 / 0.4 s | 2.5/1/0.35 and 10/4/0.6 | 0.947 ↓, **0.840** ↑ |

Only the horizons move anything, and that is not a flaw — see below. Two other readings
are worth separating:

- `MIN_SEG_POINTS` is robust for an uninteresting reason — the cut does not bite.
  DC-MSS almost never emits segments that short (4 → 6 changes the segment count by
  ~0.1 %), so the guard defends against nothing and should not be cited as if it did.
- `RG_LOW_UM` is robust for a real one. Pushed from 60 to 200 nm — a factor 3.3 — the
  well ordering of `rgT_fraclow_T1_mean` holds at ρ ≥ 0.954, with adjacent cuts at
  ρ ≥ 0.99. Rg(1 s) is strongly bimodal (p25 = 89 nm, p50 = 517 nm), so anywhere in
  that range the cut falls in the sparse valley between two populations and individual
  tracks barely change side. The 100 nm figure is a label, not a tuned parameter.

- `RMST_TAU_S` is **not** a label, and the table says so. An RMST is defined relative to
  its horizon, so changing τ changes the quantity rather than perturbing it — which is
  why τ is in the column name, exactly as the observation time is for `rgT_*`. The
  comparison is made positional (`run_rmst_CI_T2p5` is matched to `run_rmst_CI_T5`) so
  the table answers "what if we had picked another horizon". `run_rmst_CI_T5` is fairly
  robust (ρ = 0.989 at 2.5 s, 0.947 at 10 s); `run_rmst_directed_T0p4` reorders the
  wells at ρ = 0.840 when stretched to 0.6 s, and at 0.35 s it is **not estimable at
  all** — no directed run in any well is ever seen to end that early, so the survival
  curve is flat and the RMST equals τ in every well. 0.4 s is therefore close to the
  earliest horizon at which that feature exists, and the upper end is set by the
  thinnest well running out of runs at risk. The horizons are not free parameters: each
  is the largest round value at which every well still has ≥ `MIN_SUPPORT` at risk.

Three things are deliberately not perturbed. `SPEED_LAG_S` reaches nothing — no speed
feature survived selection. Changing `RG_T_S` does not perturb these features, it
defines different ones, so there is no baseline to correlate against. The C+I merge and
the run-fusion rule are structural conventions of the project, not tunable constants.

### Determinism

The only randomness is the movie split-half assignment, from
`numpy.random.default_rng(--seed)`, default 0. Same seed, split count and dataset give
byte-identical outputs.

## Using the output

The unit of analysis is the **well**: n = 23 at t0. Three things follow, and none of
them is optional.

**Two feature sets are shipped. Pick deliberately.**

| file | n | pruned at | use it for |
|---|---|---|---|
| `features_t0_per_well.csv` | 21 | \|ρ\| > 0.9 | description, PCA, correlation structure |
| `features_t0_compact_per_well.csv` | 8 | \|ρ\| > 0.75 | anything *fitted* — models, classifiers, tests |

21 features on 23 wells is p ≈ n: a PCA runs, but at most 22 components are
non-degenerate and the later loadings are not estimable, and any classifier fitted on
all 21 separates the conditions perfectly and means nothing. The compact 8 are mutually
correlated at |ρ| ≤ 0.73 (against 0.898 within the 21) and leave a workable ratio: the
correlation matrix of the 21 is numerically singular (smallest eigenvalue 2.3 × 10⁻⁵,
condition number 4.7 × 10⁵), that of the 8 is well behaved (0.0325, condition number
115). They span six distinct axes —
bound-state mobility, free-state mobility and character, time followed, trajectory
shape, the low-mobility fraction, and directed-state persistence.

**The compact set is not a subset of the 21.** The pruning is greedy, so a tighter
threshold can drop a hub and then admit features that hub would have absorbed; here
`trk_logdur_med` is dropped and `trk_logdur_mean` enters in its place. For the same
reason the kept-set size is not monotone in `--red-max`: 0.70 gives 6 but 0.75 gives 8.
`compact` and `compact_redundant_with` in the manifest record both decisions.

**Run it twice, on 21 and on the 12 stable features.** `stability` in the manifest says
which are which. If the structure you find is in both, the threshold choices did not
make it. If it is only in the 21, say so.

**Density is a mediator, not a nuisance.** `cov_logdens` in the metadata table tracks
condition closely — Wuhan reaches ~4.5× the spots per frame of the other conditions at a
tenth of the inoculum — and five kept features correlate with it above |ρ| = 0.7
(`rho_density` in the manifest). It sits on the causal path: more virions bound *is*
part of what differs. So do not residualise by default — that deletes the biology with
the artefact. Instead run the analysis both raw and density-residualised and report
both. Structure that survives residualisation is not a dose effect; structure that does
not may still be real, but the two explanations are no longer separable with these data.
`rgT_fraclow_T1_mean` is the one kept feature whose density correlation *flips sign*
between replicate groups, which makes it the most interesting column in the table.

**Quote the `pipeline_id`** from `provenance_t0.json` in anything you circulate. Two
runs with different constants or a different `KEEP` tuple produce different numbers
under the same file names; the id is how a stale CSV is told from a current one.

## Scope

These scripts measure and select. They perform **no inference about conditions**: no
group comparison, no p-value, no effect size. Pooling 73 617 tracks as independent
samples would treat within-well variation as between-condition evidence.

---

# The 30 min window

## Outputs

| file | shape | contents |
|---|---|---|
| `results/30min/features_30min_per_well.csv` | 12 × 21 | the 20 selected observables |
| `results/30min/features_30min_compact_per_well.csv` | 12 × 9 | the 8-feature set, pruned at 0.75 |
| `results/30min/metadata_30min_per_well.csv` | 12 × 12 | what each well is, plus the density columns |
| `results/30min/covariates_30min_per_well.csv` | 12 × 23 | acquisition settings, QC rates, support counts |
| `results/30min/feature_manifest_30min.csv` | 87 × 15 | every diagnostic behind every verdict |
| `results/30min/constant_sensitivity_30min.csv` | 21 × 12 | the 20 kept features plus the one compact-only feature, against each of 11 perturbed constants |
| `results/30min/provenance_30min.json` | — | `pipeline_id` and the constants behind this run |

## How it differs from t0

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

The two windows share one codebase: the only differences are the three constants
bound by `set_window()` and the perturbation range that follows `RMST_TAU_S`.
