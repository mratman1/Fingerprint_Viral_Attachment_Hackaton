# Per-well feature vectors — SARS-CoV-2 / HCoV-NL63 surface dynamics

`make_features.py` turns the tracking dataset into one feature vector per well.
`select_features.py` decides which candidate observables are measurable at all.

**What each of the 25 selected features means: [`feature_reference.pdf`](feature_reference.pdf).**

The dataset folder is read-only and passed as an argument. Needs Python ≥ 3.10,
`numpy`, `pandas`, `pyarrow`.

## Run

```bash
python3 -I make_features.py /path/to/SARS2_surface_dynamics_hackathon   # ~40 s
python3 -I select_features.py /path/to/dataset --splits 20              # ~90 s
./build_doc.sh                                                          # the PDF
```

Output goes to `./results/`; override with `--outdir=PATH`.

| flag | script | meaning |
|---|---|---|
| `--window=t0` | both | acquisition window. Default `t0`. |
| `--all` | make | write all 90 candidates, not the 25 selected |
| `--movies=N` | make | debug: first N movies only |
| `--splits=20`, `--seed=0` | select | number of random movie split-halves, and the RNG seed |
| `--rebuild` | select | ignore the cached unit tables in `./cache/` (git-ignored) |
| `--rel-min` `--relmov-min` `--level-min` `--instr-max` `--red-max` `--max-missing` | select | the six thresholds below |

The selection is frozen as the `KEEP` tuple in `make_features.py`;
`select_features.py` prints a replacement for it.

## Outputs

One row per well, all keyed on `well_id` so they join directly. Splitting them is a
guard: only the first is meant to enter a PCA or a model.

| file | shape | contents |
|---|---|---|
| `results/features_t0_per_well.csv` | 23 × 26 | the 25 selected observables |
| `results/metadata_t0_per_well.csv` | 23 × 12 | what each well is, plus `cov_logdens` (spots per frame — particle-*frames*) and `cov_logflux` (track starts per mm² per s — particle-*number*) |
| `results/covariates_t0_per_well.csv` | 23 × 23 | acquisition settings, QC rates, support counts per feature |
| `results/feature_manifest_t0.csv` | 90 × 12 | every diagnostic behind every verdict |

The partition is exhaustive, so a column added later cannot silently vanish. Use
`condition` (built from `variant` + `virus_state`) for the four experimental groups —
the source `virus` column is the *species*, and collapses Wuhan with Omicron and
NL63-active with NL63-inactive.

## Methods

### What a feature is

The data are nested: **well** (23) → **movie** (223) → **track** (73 617) → **segment**
(152 646), at t0. Every feature collapses a well's **tracks** or **segments** into
**mean, median and variance**. Quantities spanning decades are logged first, so `_var`
is a scale-free spread; near-binary quantities get a mean only. Naming, units, classes
and block-level caveats: [`feature_reference.pdf`](feature_reference.pdf).

Four conventions shape what is computed:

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

### Determinism

The only randomness is the movie split-half assignment, from
`numpy.random.default_rng(--seed)`, default 0. Same seed, split count and dataset give
byte-identical outputs.

## Scope

These scripts measure and select. They perform **no inference about conditions**: no
group comparison, no p-value, no effect size. The unit of analysis is the well (n = 23 at
t0), and downstream work should keep it that way — pooling 73 617 tracks as independent
samples would treat within-well variation as between-condition evidence.
