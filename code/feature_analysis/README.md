# Feature analysis

Which conditions can be told apart from the per-well feature vectors, and how
much of that separation is real.

The experimental unit is the **well** (23 of them), never the movie: movies from
one well are not independent of each other. Seven conditions = cell line x virus
arm; `--classes 5` merges active and inactivated NL63.

## The scripts

| script | question | guard against fooling yourself |
|---|---|---|
| `pca.py` | do the wells group by condition on their own? | the labels are never used to build the axes |
| `lda.py` | how well can a model separate them when told the labels? | leave-one-well-out, plus a few hundred label shuffles |
| `separation.py` | which **pair** of real features does the work? | the 210/28-pair search is repeated on shuffled labels |
| `clustering.py` | do the wells fall into 5 clusters on their own, and in which representation? | k-means never sees the labels; the LDA space is built out-of-fold |
| `trajectory_msd.py` | one plain number from the raw tracks, per condition (`--metric msd` or `fracfree`) | one dot per well, so you see the spread the bar hides |
| `common.py` | not a script: the palette, the well table and the figure furniture the others share | one definition of a Wuhan well, one LDA model |

The first four take a per-well feature table as their one argument and find
`metadata_t0_per_well.csv` beside it. `trajectory_msd.py` reads the spot files
instead, so it is independent of the feature pipeline. All of them write only
figures; every number goes to stdout. The selection funnel is not here: it is
drawn by `code/features/plot_selection_funnel.py`, and the committed figure is
[`docs/selection_funnel.pdf`](../../docs/selection_funnel.pdf).

## Running

```bash
R=../../results

# 21 features (redundancy pruned at |rho| <= 0.90)
python3 -I pca.py        $R/t0/features_t0_per_well.csv
python3 -I lda.py        $R/t0/features_t0_per_well.csv
python3 -I separation.py $R/t0/features_t0_per_well.csv
python3 -I clustering.py $R/t0/features_t0_per_well.csv

# 8 features (|rho| <= 0.75) -- NOT a subset of the 21: the greedy walk drops a
# hub and then admits features the hub would have absorbed
python3 -I pca.py        $R/t0/features_t0_compact_per_well.csv
python3 -I lda.py        $R/t0/features_t0_compact_per_well.csv
python3 -I separation.py $R/t0/features_t0_compact_per_well.csv
python3 -I clustering.py $R/t0/features_t0_compact_per_well.csv

# takes no feature table
python3 -I trajectory_msd.py --metric msd
python3 -I trajectory_msd.py --metric fracfree
```

Output lands in `results/feature_analysis/`, in a subfolder named after the
feature count, so the two sets never overwrite each other. None of it is
committed; it regenerates in a couple of minutes.

```
results/feature_analysis/
  21_features/    pca_scores.png  pca_loadings.png  pca_importance.png
  8_features/     lda_scores.png  lda_loadings.png  lda_importance.png
                  lda_weights_ranked.png  pca_3d.html
                  separation.png  clustering.png
  trajectories/   trajectory_msd.png  fraction_free.png
```

`--classes 5` writes into the same `<n>_features` folder as the 7-class run,
so pass `--out $R/feature_analysis/c5` to keep the two apart.

`pca_3d.html` is standalone: open it in any browser, drag to rotate.

The `*_loadings` and `*_importance` figures hold the same numbers in two
orders. **loadings** sorts by signed value, which shows the structure of an
axis: which features sit at one end and which at the other. **importance**
sorts by size with the dominant feature on top, so the ranking is immediate.
Red is a positive contribution, blue a negative one. Beware of reading an LDA
weight as an importance: correlated features share the work and cancel, which
is why a feature can carry a large weight and still be replaceable.

Useful flags: `--classes 5`, `--permutations N`, `--rank {accuracy,F,combo}`
(separation only), `--out DIR`.

## What the runs say

| | 21 features | 8 features |
|---|---|---|
| PC1 / PC2 / PC3 | 50.4 / 26.7 / 7.6 % | 46.6 / 33.2 / 8.2 % |
| best axis, share between conditions | PC2 0.909 | PC1 0.810 |
| largest plate (day) share on any axis | 0.018 | PC3 0.253 |
| LDA leave-one-well-out | 0.739 (p = 0.005) | 0.696 (p = 0.005) |
| best feature pair | `seg_logD_CI_mean + rgT_logRg_T5_var` | the same pair |
| that pair, leave-one-well-out | 0.783 (p = 0.0005) | 0.783 (p = 0.0005) |

Chance is 0.174 (largest class). Two things to take from this:

* **The winning pair is stable.** It wins at 21 features, at 8, and on the
  earlier 25-feature table, always at 0.783. Bound-state wobble plus the spread
  of confinement scale at 5 s.
* **Two features beat all of them.** 0.783 against 0.739 and 0.696 -- with 23
  wells, more features cost accuracy rather than buying it.

A caution on the compact set: its PC3 carries a plate (day) share of 0.253
against a 0.273 chance level, while at 21 features the plate signal is absent
everywhere. The tighter pruning dropped features that were absorbing it.

## The MSD bar plot, and the catch in it

```bash
python3 -I trajectory_msd.py                    # finds the dataset itself; ~2 s
python3 -I trajectory_msd.py --lag-s 0.3        # every track at the same lag
python3 -I trajectory_msd.py --metric fracfree  # free-state time instead; ~1 s
```

`--metric fracfree` plots the mean fraction of each track's time in the DC-MSS
free state (`frac_free` from tracks.parquet: All analysis, class_final; the
five class fractions sum to 1). No lag enters it, so the caveat below does not
apply. It reproduces `trk_fracfree_mean` in the feature table to within 0.004
per well.

| condition | free fraction | SD | wells |
|---|---|---|---|
| Calu-3 Wuhan | 0.595 | 0.091 | 4 |
| Calu-3 NL63 inactive | 0.554 | 0.112 | 4 |
| Calu-3 Omicron BA.1 | 0.547 | 0.210 | 4 |
| Calu-3 NL63 | 0.509 | 0.113 | 4 |
| LLC Wuhan | 0.477 | 0.054 | 3 |
| LLC NL63 | 0.278 | 0.103 | 2 |
| LLC NL63 inactive | 0.224 | 0.060 | 2 |

Same shape as the MSD version: the four Calu-3 conditions sit together inside
each other's error bars, and the gap that survives is Calu-3 (and LLC Wuhan)
above the two LLC NL63 arms. Cell line, not virus.

Per track, the MSD at the last lag it supports; per well, the mean of that;
per condition, a bar with the wells as dots. 73,751 tracks from the 222 t0
movies that pass QC -- this script applies its own QC to the spot files instead
of reusing the feature pipeline's, which is why those totals are not the 73 617
tracks and 223 movies quoted in `docs/features.md`.

**The default ranking is partly track length.** A track's MSD curve ends where
the track does, and MSD grows with lag, so wells whose tracks last longer score
higher for that reason alone. The median final lag ranges 0.19-0.68 s across
wells and correlates with the well's MSD at rho = +0.42 (p = 0.05). The script
prints this warning itself. Fixing the lag changes the order materially:

| condition | final lag | fixed 0.3 s lag |
|---|---|---|
| Calu-3 Wuhan | **1.91** (1st) | 1.23 (3rd) |
| Calu-3 NL63 inactive | 1.63 | **1.93** (1st) |
| Calu-3 NL63 | 1.48 | 1.78 |
| LLC Wuhan | 1.44 | 0.99 |
| Calu-3 Omicron | 1.35 | 1.12 |
| LLC NL63 | 0.66 | 1.06 |
| LLC NL63 inactive | 0.51 | 0.80 |

Prefer `--lag-s` for any claim about which condition moves more. The one thing
both versions agree on is that Calu-3 sits above LLC.

## A trap in the obvious metric

Ranking pairs by between-condition over within-condition variance picks the two
best *single* features -- on z-scored data the pair score is a strictly
increasing function of their individual between-sums, so it is blind to whether
the two say the same thing. Here it chooses a pair with the highest F of all
210 (16.1) and the worst accuracy (0.478): both features order the conditions
the same way, so the cloud is one stretched diagonal. `separation.py` reports
that ranking but does not use it; see the note at the top of the file.
