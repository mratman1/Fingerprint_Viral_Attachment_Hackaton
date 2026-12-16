# Per-well feature vectors — SARS-CoV-2 / HCoV-NL63 surface dynamics

Two scripts that turn the single-particle-tracking dataset into one feature
vector per well, and a record of which candidate observables survived quality
control and why.

* `make_features.py` — computes the observables and writes the released tables.
* `select_features.py` — decides which observables are measurable at all.

The dataset folder is read-only and is passed as an argument; nothing is
written into it. Run both with `python3 -I`.

---

## Requirements

Python ≥ 3.10, `numpy`, `pandas`, `pyarrow`. Nothing else.

## Running

```bash
# the released tables (reads the raw spot files; ~40 s, single core)
python3 -I make_features.py /path/to/SARS2_surface_dynamics_hackathon

# all 90 candidates instead of the 25 selected ones
python3 -I make_features.py /path/to/dataset --all

# re-derive the selection and print a paste-ready KEEP tuple
python3 -I select_features.py /path/to/dataset --splits 20
```

Both write into `./results/` next to the script; override with `--outdir=PATH`.

| flag | script | meaning |
|---|---|---|
| `--window=t0` | both | acquisition window (`t0`, `t30`, …). Default `t0`. |
| `--all` | make | write every candidate, ignoring the frozen selection |
| `--movies=N` | make | debug: first N movies only |
| `--splits=20` | select | number of random movie split-halves |
| `--seed=0` | select | RNG seed for those splits |
| `--rebuild` | select | ignore the cached unit tables in `./cache/` |
| `--rel-min`, `--relmov-min`, `--level-min`, `--instr-max`, `--red-max`, `--max-missing` | select | the six thresholds (see *Selection* below) |

`select_features.py` caches its intermediate per-unit tables in `./cache/`
(git-ignored) so that re-running with different thresholds takes seconds.

The selected feature list is frozen as the `KEEP` tuple near the top of
`make_features.py`, with the date it was frozen. `select_features.py` prints a
replacement for it.

---

## Outputs

All three tables have one row per well and are keyed on `well_id`, so they
join directly. Splitting them is a guard: only `features_*.csv` is intended to
enter a PCA or a model.

### `results/features_t0_per_well.csv` — 23 × 26

`well_id` plus the 25 selected observables.

### `results/metadata_t0_per_well.csv` — 23 × 12

What each well *is*: `cell_line`, `virus`, `variant`, `virus_state`,
`condition` (the four-level experimental condition, built from `variant` +
`virus_state` — note `virus` in the source metadata is the *species* and
collapses Wuhan with Omicron, and NL63-active with NL63-inactive),
`replicate`, `well_number`, `folder`, and three quantities that describe the
sample rather than the motion:

| column | definition |
|---|---|
| `cov_inoculum_uL` | dose, from `wells.csv` |
| `cov_logdens` | log₁₀ of mean detected spots per frame (`n_spots / last_frame_with_track`), averaged over the well's movies. Counts particle-*frames*. |
| `cov_logflux` | log₁₀ of distinct track starts per mm² per second. Counts particle-*number*. |

### `results/covariates_t0_per_well.csv` — 23 × 23

Acquisition settings (`cov_frame_interval_s`, `cov_frame_interval_cv`,
`cov_exposure_ms`, `cov_n_movies`, `cov_n_tracks`), QC rates
(`cov_ngaps_per_s`, `cov_frac_runs_censored`,
`cov_frac_exits_unclassified`), and the support counts behind every feature
(`n_seg_*`, `n_run_*`, `n_exit_*`, `n_trk*`).

Anything that is neither metadata nor a feature lands here, so a new column
added to `make_features.py` can never be silently dropped from the outputs.

### `results/feature_manifest_t0.csv` — 90 × 12

One row per candidate observable with every diagnostic that went into its
verdict. This is the audit trail: re-cutting the selection at different
thresholds needs no re-derivation.

---

## Methods

### The data are nested

```
well  ──  movie (field of view)  ──  track (one virion)  ──  segment
 23           223                      73 617               152 646      (t0)
```

A *segment* is a stretch over which DC-MSS reports a constant motion type.

### What a feature is

Every feature is one number per well, obtained by collapsing **tracks** or
**segments**. For each quantity: **mean, median and variance**, suffixed
`_mean`, `_med`, `_var`.

Column names are `<block>_<quantity>[_<class>]_<moment>`:

| block | collapsed over | contains |
|---|---|---|
| `seg_` | segments of the well, split by class | `logD`, `alpha` (`scaling_power_moment2`), `mss` (`mss_slope`), `logRg`, `aniso` (λ₂/λ₁) |
| `run_` | runs of the well, split by class | `logdur` — the dwell time |
| `trk_` | tracks of the well | `logD`, `logdur`, `logspeed`, `straight`, class time budgets |
| `rgT_` | tracks of the well | R_g at a fixed observation time |

**Quantities that span decades are logged before the moments are taken**
(diffusion coefficients, durations, R_g, speeds). `_var` is then a scale-free
spread and `_med` is the log of the median. Exponents (`alpha`, `mss`) and
bounded ratios (`aniso`) are not logged.

**Some quantities get a mean only**, because the other two moments are
deterministic functions of it: per-track class fractions and the branching
probabilities are near-binary per unit (median 0 or 1, variance p(1−p)),
segments-per-track has median 1 in every well, and the switch rate is exactly
0 for most tracks.

### Motion classes

Three classes: `CI` (DC-MSS `immobile` ∪ `confined`), `free`, `directed`.

`unclassified` **never yields a class-resolved measure.** It is not a motion
state; it is DC-MSS declining to name one, overwhelmingly on short, dim,
low-mobility stretches. Unclassified segments *do* contribute to global,
track-level quantities (`trk_logD`, `trk_logspeed`, `trk_logdur`) — the
particle still moved, there is just no label for the motion.

### Runs, not segments, for dwell times

Consecutive segments sharing a merged class form one **run** (152 646
segments → 97 802 runs at t0). DC-MSS cuts frequently at `immobile`↔`confined`
boundaries, which under the C+I convention is not a state change, so a dwell
time computed per segment would measure the segmentation. Free and directed
runs are unaffected, since those labels never merge.

Runs are built from the *complete* segment list, before any minimum-length
filter, so that a dropped short segment cannot split one run into two and
invent a transition.

### Transitions as competing risks

A run's destination is the class of the next run in the same track. Two
things are treated as **censoring**, not as destinations:

* a run that ends with its track — we never saw it leave;
* a run that exits into `unclassified` — we saw it leave but not to where.

Branching probabilities are therefore conditioned on an observed *and*
classified exit, and sum to 1 over the real classes.
`cov_frac_runs_censored` and `cov_frac_exits_unclassified` record how much was
censored each way. (No branching feature survives selection; the block is
still computed, and appears in the manifest.)

### R_g at a fixed observation time

For free 2-D Brownian motion ⟨R_g²⟩ = (2/3)·D·T, so an R_g taken over whatever
duration a track happened to last is a function of that duration. The `rgT_`
block fixes T instead: for each target T the window length in frames is
`n = round(T / Δt)` **per movie**, so a spread in frame interval does not
become a spread in observation time; R_g² is averaged over all
frame-contiguous windows of that length within a track, and the track
contributes one value. T ∈ {0.1, 0.425, 1, 5} s. No DC-MSS label is used.

`rgT_fraclow_T1` is the share of tracks surviving T = 1 s whose R_g(1 s) falls
below 100 nm. The threshold is fixed and reported, not fitted. It is defined
at fixed T rather than on a long-track cohort, because selecting on duration
would make it a track-lifetime readout.

### Quality control

* movies with `qc_pass == False` are dropped (one carries a placeholder 1.0 s
  frame interval, and every quantity here is a function of time);
* `segments_all.parquet` holds two DC-MSS runs; only `analysis == "All"` is
  used;
* **degenerate tracks** are dropped: an exactly constant coordinate axis, or
  R_g < 10 nm, or under 10 % distinct positions. These are edge-clipped
  detections that were never localised. The criterion is phrased as *the fit
  did not respond*, never as *the particle moved little*, so that the immobile
  population is not silently trimmed;
* segments shorter than 5 points get no gyration tensor;
* a (well, class) block with fewer than 20 units is set to NaN rather than
  reported;
* the stored `conf_radius` column is never used: it switches convention on
  `class_dcmss`, and the confined→immobile relabelling is not reproducible
  from the stored columns.

---

## Selection

### The principle: selection is condition-blind

**None of the tests looks at which virus is in the well.** They ask only
whether a number is a measurement, never whether it separates the conditions.

This is deliberate. If features were chosen because they separate conditions,
and the same 23 wells were then used to ask whether conditions separate, the
answer would be partly guaranteed by the selection, and with no held-out wells
there is no way to pay that back. Condition-aware analysis belongs downstream,
applied to the table these scripts produce.

### Why the movie level exists

Each well holds 9–18 movies. The movie is the unit that makes the first two
tests possible — which is why `make_features.py` emits no movie-level feature.
That level is spent on quality control.

### The tests

**1a — Split-half by movie** → `rel_split`.
Split each well's movies into two halves, compute the feature on each, and
take the Spearman correlation between the halves **across wells**. Repeated
`--splits` times with independent random splits; the **median** is reported,
because a single split can hand a noise feature a high correlation by chance
and 90 candidates give chance many opportunities. Splitting *movies* rather
than tracks includes field-to-field variation. Support minima are disabled
inside this test so that thin blocks register as noise rather than as NaN.

**1b — Movie-resampling reliability** → `rel_movie`.
Compute each feature per movie, then separate between-well from within-well
variance:

```
rel = max(var_between_wells − mean(var_within_well / n_movies), 0)
      / var_between_wells
```

i.e. the share of the observed between-well spread that is not movie-sampling
noise. A feature pooled over 10⁵ segments looks precise, but if it swings
between a well's fields of view the honest n is the number of movies. 1a
measures this empirically and 1b parametrically; a feature must pass both.

**1c — Level consistency** → `level_rho`.
Every feature is computed twice: pooling all segments of a well (a virion with
8 segments counts 8 times) and averaging within each track first (every virion
counts once). The Spearman correlation between the two rankings of the wells
is reported. Weighting is an arbitrary choice; a feature whose ranking depends
on it is reporting the choice. The released tables use segment weighting.

**2 — Instrument** → `instr_rho`, `instr_note`.
Spearman against `cov_frame_interval_s`, computed **within** each
cell-line × replicate group and required to agree in sign across groups; the
smallest |ρ| among agreeing groups is reported, and 0 if the sign flips. A
group whose frame-interval spread is under 5 % is skipped as uninformative
rather than scored. Pooling across groups would read the cell-line difference
instead. Exposure is constant across the Calu-3 wells and is reported rather
than tested.

**3 — Redundancy** → `redundant_with`, `max_abs_rho_kept`.
Greedy: walk the survivors most-reliable-first and drop any whose |Spearman|
with an already-accepted feature exceeds the threshold. The partner and the
correlation are recorded, so nothing disappears silently.

**Annotation, not a test** → `rho_density`.
Within-replicate correlation with `cov_logdens`, computed the same way as
check 2. No feature is rejected for it. It is reported so that a downstream
analysis can be checked against the density axis.

### Thresholds and precedence

A feature is assigned the **first** verdict it fails, in this order:

| order | verdict | default threshold | flag |
|---|---|---|---|
| 1 | `unreliable (split-half)` | `rel_split` < 0.5 | `--rel-min` |
| 2 | `unreliable (movie resampling)` | `rel_movie` < 0.5 | `--relmov-min` |
| 3 | `weighting-sensitive` | `level_rho` < 0.8 | `--level-min` |
| 4 | `instrument-driven` | \|`instr_rho`\| > 0.6 | `--instr-max` |
| 5 | `sparse (missing wells)` | `n_missing` > 0 | `--max-missing` |
| 6 | `redundant` | \|ρ\| > 0.9 with a kept feature | `--red-max` |
| — | `KEEP` | passed all of the above | |

Spearman is computed as the Pearson correlation of ranks over wells with both
values finite, returning NaN below 5 usable wells. Groups need ≥ 5 wells to
contribute to checks 2 and the density annotation.

### Determinism

The only randomness is the movie split-half assignment, drawn from
`numpy.random.default_rng(--seed)`, default 0. Same seed, same split count and
same dataset give byte-identical outputs.

---

## Scope

These scripts measure and select. They perform **no inference about
conditions**: no group comparison, no p-value, no effect size. The unit of
analysis is the well (n = 23 at t0), and any downstream test should keep it
that way — pooling 73 617 tracks as if they were independent samples would
treat within-well variation as between-condition evidence.
