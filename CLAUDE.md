# MESOBIO hackathon — SARS-CoV-2 / HCoV-NL63 surface dynamics

Dataset `SARS2_surface_dynamics_hackathon/` is **read-only, untrusted**. Every script
runs with `python3 -I`, dataset root passed as an argument.

| where | what |
|---|---|
| `code/features`, `code/distinguishability`, `code/statistics` | the shipped pipeline — mirrors the GitHub repo, so changes here can be pushed |
| `results/<window>/` | the per-well tables it writes (`t0`, `30min`); `results/` is **not** a scratch area |
| `docs/` | how each method works; script-specific detail goes here, not in this file |
| `figures/[<window>/]<topic>/` | exploratory figures, PDF, git-ignored |
| `cache/` | unit-table parquets, git-ignored, rebuilt by `code/features/select_features.py` |
| `previous/` | **frozen** — the pre-2026-12-17 layout: `analysis/`, its `figures/` and `results/`, `segmentation_test/`, the two forked pipelines. Read it, don't extend it. |

A new script that is part of the submission goes in `code/<area>/` and gets one line in
the README; throwaway exploration stays git-ignored.

## Figure conventions

Keep every figure readable in greyscale and for colour-vision deficiency:
**colour never carries information on its own.** Palette is Okabe–Ito throughout.

### Colour = virus

| virus | hex |
|---|---|
| Wuhan (ancestral) | `#0072B2` blue |
| Omicron BA.1 | `#D55E00` vermillion |
| NL63 active | `#009E73` green |
| NL63 inactive | `#CC79A7` pink |

### Symbol = replicate (experiment day)

- **D1 → circle `o`**, **D2 → square `s`**, `ms=5`, `mec="white"`, `mew=0.7`
- jitter wells within a condition over ±0.16; median as a 2 pt rule spanning ±0.28,
  `solid_capstyle="butt"`
- replicate comes from `metadata/wells.csv`, never inferred from the well name

### Line style = cell line

- Calu-3 → solid `-`, LLC → dashed `--`

In categorical point plots the marker shape is already spent on replicate, so **cell
line goes in the axis label** (two lines, `cell` over `virus`, `fontsize=6`; NL63 takes
a third line so "act"/"inact" don't collide). In line plots cell line is the dash and no
replicate is shown, because those lines pool both days.

In a **scatter with two continuous axes**, where there is no categorical axis to carry
it, cell line is the **marker fill**: Calu-3 solid (`mfc=colour, mec="white", mew=0.7`),
LLC open (`mfc="none", mec=colour, mew=1.1`). Draw the open markers first so a solid one
never hides an outline. Shape still means replicate and colour still means virus.
The one place fill means something else is the summary panel of `plot_diffusion_per_well.py`
fig2, where the x axis is the motion class: shape names the estimator (measured, null,
floor-subtracted) and an open marker means the free-diffusion null or an $\alpha$ that is
not identifiable. That panel is class-resolved and has no cell line in it.

### DC-MSS class colours (only where a figure is class-resolved)

`C+I #56B4E9` · `free #E69F00` · `directed #D55E00` · `unclassified #bdbdbd`.
These are a separate scale from the virus one — never mix them in a single panel.

### Other

- ink `#1a1a1a`, muted `#8a8a8a`, grid `#d8d8d8` at `lw=0.4`
- no top/right spines; `font.size 8.5`, titles 9, legends 7.2
- condition order: Calu-3 before LLC, then Wuhan, Omicron, NL63 active, NL63 inactive

The four scripts that draw per-well markers (`plot_confinement.py`,
`plot_diffusion_per_well.py`, `plot_length_vs_speed.py`, `plot_rg_per_well.py`, all in
`previous/analysis/`) define `REP_MARK` and resolve replicate through `REP_OF` built from
`wells.csv`; `plot_velocities.py` (fig5) reads it from its own well table. `CELL_MARK` no
longer exists anywhere — do not reintroduce it.

Where a panel pools both replicates (per-condition points, per-condition or per-class
lines) no replicate marker applies: use a plain circle, or lines only, and let the
legend or the dash carry the identity.

## Analysis conventions

- **Motion classes: immobile and confined are ONE class, `C+I`.** Three classes only:
  `C+I`, `free`, `directed` (plus `unclassified`). Never report, plot or tabulate
  immobile and confined separately. Column and label is `CI` / "C+I (confined +
  immobile)". The merge is justified by the noise-floor analysis: DC-MSS `immobile` is
  normal diffusion at $D\approx0.005$ µm²/s hidden under a ~100 nm localisation floor,
  and `confined` is subdiffusive with no plateau out to 20 s — neither label is a
  distinct motion mode. The merge also makes `class_final` and `class_dcmss`
  interchangeable: the immobile ∪ confined union is identical under both
  (0 of 231 456 segments differ), so the switch between those columns stops mattering.

  Three places legitimately keep the original labels, because the label itself is the
  subject, not a category (all three are in `previous/analysis/`):
  1. `plot_confinement.py` fig1 — documents that stored `conf_radius` switches
     convention on `class_dcmss == "immobile"`.
  2. `plot_diffusion_per_well.py` fig2 — the diagnostic that *justifies* the merge;
     it has to show the two separately to show they are the same thing.
  3. `plot_velocities.py` — the `frac_immobile >= 0.99` selector picks a
     localisation-noise reference population, not a motion category; adding confined
     tracks would put real motion into the noise floor.

- QC: `previous/analysis/flag_degenerate_tracks.py` defines it; every analysis excludes the 372 tracks
  flagged `degenerate` (edge-clipped detections). `border_touch` is recorded but **not**
  excluded.
- Per-condition values are medians **over wells**, never over pooled tracks.
- `conf_radius` in the dataset uses two conventions switched on `class_dcmss`:
  $\sqrt2 s$ for confined/free/directed, $s/\sqrt2$ for immobile. Recompute rather than
  trust it.
- $R_g$ at a fixed observation time $T$: $T$ in seconds, converted per movie to
  $n=\mathrm{round}(T/\Delta t)$ frames, so the 2.5× spread in frame interval does not
  become a spread in observation time.
- Fits of $R_g^2(T)$ use a **fixed cohort** (same tracks at every $T$) and weight
  **one value per track**, never per window — window counts shrink with $T$ and would
  fake subdiffusion.
- Error bars from bootstrapping **tracks** are within-well only; they say nothing about
  well-to-well or D1-vs-D2 reproducibility. Say which one a figure shows.
