# Per-well feature vectors — SARS-CoV-2 / HCoV-NL63 surface dynamics

`make_features.py` turns the tracking dataset into one feature vector per well.
`select_features.py` decides which candidate observables are measurable at all.
`check_constants.py` asks whether the kept ones survive the constants the pipeline had to pick.

**What each selected feature means: [`feature_reference.pdf`](feature_reference.pdf).**

The dataset folder is read-only and passed as an argument. Needs Python ≥ 3.10,
`numpy`, `pandas`, `pyarrow`.

## Run

```bash
python3 -I make_features.py /path/to/SARS2_surface_dynamics_hackathon   # ~40 s
python3 -I select_features.py /path/to/dataset --splits 20              # ~90 s
python3 -I check_constants.py /path/to/dataset                          # ~3 min
./build_doc.sh                                                          # the PDF
```

Output goes to `./results/`; override with `--outdir=PATH`.

| flag | script | meaning |
|---|---|---|
| `--window=t0` | all three | acquisition window. Default `t0`. |
| `--all` | make | write all 87 candidates, not the 21 selected |
| `--movies=N` | make | debug: first N movies only |
| `--splits=20`, `--seed=0` | select | number of random movie split-halves, and the RNG seed |
| `--rebuild` | select | ignore the cached unit tables in `./cache/` (git-ignored) |
| `--rel-min` `--relmov-min` `--level-min` `--instr-max` `--red-max` `--max-missing` | select | the six thresholds below |
| `--compact-red-max 0.75` | select | redundancy threshold for the second, compact set |
| `--rebuild` | check | ignore `./cache/` and re-read the spot files |

The selection is frozen as the `KEEP` tuple in `make_features.py`;
`select_features.py` prints a replacement for it.

## Outputs

One row per well, all keyed on `well_id` so they join directly. Splitting them is a
guard: only the first is meant to enter a PCA or a model.

| file | shape | contents |
|---|---|---|
| `results/features_t0_per_well.csv` | 23 × 22 | the 21 selected observables |
| `results/features_t0_compact_per_well.csv` | 23 × 9 | the 8-feature set, redundancy pruned at 0.75 instead of 0.9 |
| `results/metadata_t0_per_well.csv` | 23 × 12 | what each well is, plus `cov_logdens` (spots per frame — particle-*frames*) and `cov_logflux` (track starts per mm² per s — particle-*number*) |
| `results/covariates_t0_per_well.csv` | 23 × 23 | acquisition settings, QC rates, support counts per feature |
| `results/feature_manifest_t0.csv` | 87 × 15 | every diagnostic behind every verdict, plus `stability` and `compact` |
| `results/constant_sensitivity_t0.csv` | 22 × 11 | each kept feature against each perturbed constant |
| `results/provenance_t0.json` | — | `pipeline_id`, the value constants and the selected columns behind this run |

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
