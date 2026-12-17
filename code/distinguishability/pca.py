"""PCA of the per-well feature table.

    python pca.py features_t0_per_well.csv

One point per well. PCA is told nothing about the conditions: it only looks for
the directions in which the wells differ most, so any grouping you see by
colour is the data's own, not something the method was asked to produce. That
is exactly what makes it a weak separator and a strong sanity check -- compare
with lda.py, which is told the labels and will therefore always look better.

Writes to out/:
    pca_scores.png     wells in PC1/PC2 and PC1/PC3, with a scree panel
    pca_loadings.png   what each of the first three axes is made of
    pca_3d.html        the same three axes, rotatable, opens in any browser
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

TEXT, TEXT_2, FAINT = "#191919", "#666666", "#d4d4d4"
VIRUS = {"Wuhan": "#257de0", "Omicron": "#f47230", "NL63": "#00b894"}
MARKER = {"Calu-3": "o", "LLC": "^"}

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<style>
  body { margin:0; font:13px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
          color:#191919; background:#fff; }
  #wrap { display:flex; height:100vh; }
  #stage { flex:1; position:relative; }
  canvas { display:block; cursor:grab; }
  canvas.drag { cursor:grabbing; }
  #side { width:260px; padding:18px 20px; border-left:1px solid #e4e4e4; overflow:auto; }
  h1 { font-size:15px; margin:0 0 4px; }
  p.sub { color:#666; margin:0 0 16px; font-size:12px; }
  .key { display:flex; align-items:center; gap:8px; margin:5px 0; font-size:12px; }
  .sw { width:14px; height:14px; border-radius:50%; border:2px solid; }
  .tri { width:0; height:0; border-left:7px solid transparent;
          border-right:7px solid transparent; border-bottom:12px solid #666; }
  h2 { font-size:12px; text-transform:uppercase; letter-spacing:.04em;
        color:#666; margin:18px 0 6px; font-weight:600; }
  #tip { position:absolute; pointer-events:none; background:#191919; color:#fff;
          padding:6px 9px; border-radius:5px; font-size:11.5px; opacity:0;
          transition:opacity .1s; white-space:nowrap; z-index:5; }
  button { font:inherit; font-size:12px; padding:5px 10px; margin:2px 4px 2px 0;
            border:1px solid #d4d4d4; background:#fff; border-radius:5px; cursor:pointer; }
  button:hover { background:#f4f4f4; }
  button.on { background:#257de0; color:#fff; border-color:#257de0; }
</style>
</head>
<body>
<div id="wrap">
  <div id="stage"><canvas id="c"></canvas><div id="tip"></div></div>
  <div id="side">
    <h1>__TITLE__</h1>
    <p class="sub">__SUB__</p>
    <h2>Virus</h2>__VIRUSKEY__
    <h2>Cell line</h2>__CELLKEY__
    <h2>View</h2>
    <button id="lab">Labels</button><button id="spin">Spin</button>
    <button id="reset">Reset</button>
    <h2>Controls</h2>
    <p class="sub">Drag to rotate &middot; scroll to zoom &middot; hover a point for its well.</p>
  </div>
</div>
<script>
const DATA = __DATA__, AXES = __AXES__;
const cv = document.getElementById("c"), ctx = cv.getContext("2d");
const stage = document.getElementById("stage"), tip = document.getElementById("tip");
let yaw = -0.6, pitch = 0.35, zoom = 1, showLab = false, spin = false, hover = -1;
let W = 0, H = 0, dpr = window.devicePixelRatio || 1;

function resize() {
  W = stage.clientWidth; H = stage.clientHeight;
  cv.width = W * dpr; cv.height = H * dpr;
  cv.style.width = W + "px"; cv.style.height = H + "px";
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); draw();
}
window.addEventListener("resize", resize);

// orthographic projection: rotate about the vertical axis, then tilt
function project(p) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x = p[0] * cy + p[2] * sy;
  const z = -p[0] * sy + p[2] * cy;
  const y = p[1] * cp - z * sp;
  const d = p[1] * sp + z * cp;              // depth, for painter's order
  const s = Math.min(W, H) * 0.34 * zoom;
  return [W / 2 + x * s, H / 2 - y * s, d];
}

function draw() {
  ctx.clearRect(0, 0, W, H);
  // axes through the origin
  ctx.lineWidth = 1;
  for (const a of AXES) {
    const p0 = project(a.from), p1 = project(a.to);
    ctx.strokeStyle = "#d4d4d4";
    ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke();
    ctx.fillStyle = "#666"; ctx.font = "11px sans-serif";
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(a.label, p1[0], p1[1]);
  }
  const order = DATA.map((d, i) => [project(d.p)[2], i]).sort((a, b) => a[0] - b[0]);
  for (const [, i] of order) {
    const d = DATA[i], q = project(d.p);
    const r = (i === hover ? 9 : 7) * Math.sqrt(zoom);
    ctx.lineWidth = 2; ctx.strokeStyle = d.color;
    ctx.fillStyle = d.filled ? d.color : "#fff";
    ctx.beginPath();
    if (d.marker === "tri") {
      ctx.moveTo(q[0], q[1] - r); ctx.lineTo(q[0] + r, q[1] + r * 0.8);
      ctx.lineTo(q[0] - r, q[1] + r * 0.8); ctx.closePath();
    } else { ctx.arc(q[0], q[1], r, 0, 6.2832); }
    ctx.fill(); ctx.stroke();
    if (showLab) {
      ctx.fillStyle = "#191919"; ctx.font = "10px sans-serif";
      ctx.textAlign = "left"; ctx.textBaseline = "bottom";
      ctx.fillText(d.name, q[0] + r + 3, q[1] - 2);
    }
  }
}

let drag = false, lx = 0, ly = 0;
cv.addEventListener("mousedown", e => { drag = true; lx = e.clientX; ly = e.clientY;
                                        cv.classList.add("drag"); });
window.addEventListener("mouseup", () => { drag = false; cv.classList.remove("drag"); });
window.addEventListener("mousemove", e => {
  if (drag) {
    yaw += (e.clientX - lx) * 0.01; pitch += (e.clientY - ly) * 0.01;
    pitch = Math.max(-1.45, Math.min(1.45, pitch));
    lx = e.clientX; ly = e.clientY; draw(); return;
  }
  const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
  let best = -1, bd = 14;
  DATA.forEach((d, i) => {
    const q = project(d.p), dist = Math.hypot(q[0] - mx, q[1] - my);
    if (dist < bd) { bd = dist; best = i; }
  });
  if (best !== hover) { hover = best; draw(); }
  if (best >= 0) {
    tip.innerHTML = "<b>" + DATA[best].name + "</b><br>" + DATA[best].combo;
    tip.style.left = (mx + 14) + "px"; tip.style.top = (my - 8) + "px"; tip.style.opacity = 1;
  } else { tip.style.opacity = 0; }
});
cv.addEventListener("wheel", e => {
  e.preventDefault(); zoom *= e.deltaY < 0 ? 1.08 : 0.926;
  zoom = Math.max(0.35, Math.min(5, zoom)); draw();
}, { passive: false });

document.getElementById("lab").onclick = e => {
  showLab = !showLab; e.target.classList.toggle("on", showLab); draw(); };
document.getElementById("reset").onclick = () => {
  yaw = -0.6; pitch = 0.35; zoom = 1; draw(); };
const spinBtn = document.getElementById("spin");
spinBtn.onclick = () => { spin = !spin; spinBtn.classList.toggle("on", spin); tick(); };
function tick() { if (!spin) return; yaw += 0.004; draw(); requestAnimationFrame(tick); }
resize();
</script>
</body>
</html>
"""


# <repo>/results/distinguishability/; pass --out to keep runs apart, e.g.
# --out ../../results/distinguishability/lda_t0_21
OUT_DEFAULT = Path(__file__).resolve().parents[2] / "results" / "distinguishability"


def default_meta(features: Path) -> Path:
    """The metadata table that belongs to a feature table, beside it.

    features_t0_per_well.csv         -> metadata_t0_per_well.csv
    features_30min_compact_per_well.csv -> metadata_30min_per_well.csv

    so the same default works for either window and for either feature set,
    instead of naming the t0 file and silently mismatching at 30min.
    """
    return features.parent / (features.name
                              .replace("features_", "metadata_")
                              .replace("compact_", ""))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("features", type=Path,
                   help="per-well feature table (well_id + one column per feature)")
    p.add_argument("--meta", type=Path, default=None,
                   help="per-well metadata; default: the metadata table beside the "
                        "beside the feature table")
    p.add_argument("--out", type=Path, default=OUT_DEFAULT)
    return p.parse_args()


def load(features, meta):
    f = pd.read_csv(features).set_index("well_id").sort_index()
    meta = meta or default_meta(features)
    m = pd.read_csv(meta).set_index("well_id").sort_index()
    if not f.index.equals(m.index):
        raise SystemExit("feature and metadata wells do not match")
    m["combo"] = m.cell_line + " — " + m.condition
    return f, m


def virus_of(condition):
    return next(v for v in VIRUS if v.lower() in condition.lower())


def pca(X):
    """Plain PCA on z-scored features, by SVD.

    Z-scoring first means every feature arrives with the same weight; without
    it the axes would just follow whichever feature happens to have the largest
    units. Loadings are the right singular vectors (unit norm), scores are the
    wells projected onto them.
    """
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    var = S ** 2 / (S ** 2).sum()
    return U * S, Vt, var


def eta2(values, labels):
    """Share of a component's spread that sits between conditions rather than
    within them. The chance level is (k-1)/(n-1), printed alongside."""
    grand = values.mean()
    between = sum(len(g) * (g.mean() - grand) ** 2
                  for _, g in pd.Series(values).groupby(labels.values))
    return between / ((values - grand) ** 2).sum()


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("black")
    ax.tick_params(colors="black", labelcolor=TEXT, labelsize=9)


def groups_of(m):
    return [m.condition.map(virus_of), m.cell_line,
            m.condition.str.contains("inactive")]


def scatter(ax, m, Z, i, j, var):
    for (virus, cell, inactive), g in m.assign(x=Z[:, i], y=Z[:, j]).groupby(groups_of(m)):
        c = VIRUS[virus]
        ax.scatter(g.x, g.y, marker=MARKER[cell], s=95,
                   facecolor="white" if inactive else c, edgecolor=c,
                   linewidth=1.8, zorder=3)
    ax.axhline(0, color=FAINT, lw=0.8, zorder=0)
    ax.axvline(0, color=FAINT, lw=0.8, zorder=0)
    ax.set_xlabel(f"PC{i + 1} ({var[i]:.0%})", color=TEXT)
    ax.set_ylabel(f"PC{j + 1} ({var[j]:.0%})", color=TEXT)
    ax.set_aspect("equal", adjustable="datalim")
    style(ax)


def legend_handles(m):
    seen = {virus_of(c) for c in m.condition}
    h = [Line2D([], [], ls="", marker="o", ms=9, color=c, label=v)
         for v, c in VIRUS.items() if v in seen]
    h += [Line2D([], [], ls="", marker=mk, ms=9, color=TEXT_2, label=c)
          for c, mk in MARKER.items() if (m.cell_line == c).any()]
    h += [Line2D([], [], ls="", marker="o", ms=9, mfc="white", mec=TEXT_2,
                 mew=1.8, color="none", label="inactivated")]
    return h


def write_interactive_3d(m, scores, var, cols, out):
    """A rotatable PC1/PC2/PC3 scatter as a standalone HTML file.

    Self-contained on purpose: the data is embedded and the drawing is a few
    dozen lines of canvas code, so the file needs no plotting library, no
    network and no install, and it will still open years from now.
    """
    s = scores[:, :3]
    s = s / np.abs(s).max()          # a common scale, so no axis dominates the box
    data = []
    for k, (idx, row) in enumerate(m.iterrows()):
        data.append({"p": [float(s[k, 0]), float(s[k, 1]), float(s[k, 2])],
                     "name": str(idx), "combo": str(row.combo),
                     "color": VIRUS[virus_of(row.condition)],
                     "marker": "tri" if row.cell_line == "LLC" else "dot",
                     "filled": "inactive" not in row.condition})
    axes = []
    for a, lab in enumerate([f"PC1 ({var[0]:.0%})", f"PC2 ({var[1]:.0%})",
                             f"PC3 ({var[2]:.0%})"]):
        lo, hi = [0, 0, 0], [0, 0, 0]
        lo[a], hi[a] = -1.15, 1.15
        axes.append({"from": lo, "to": hi, "label": lab})

    seen = {virus_of(c) for c in m.condition}
    vkey = "".join(f'<div class="key"><span class="sw" style="background:{c};'
                   f'border-color:{c}"></span>{v}</div>'
                   for v, c in VIRUS.items() if v in seen)
    vkey += ('<div class="key"><span class="sw" style="background:#fff;'
             'border-color:#666"></span>inactivated (hollow)</div>')
    ckey = ('<div class="key"><span class="sw" style="background:#666;'
            'border-color:#666"></span>Calu-3</div>'
            '<div class="key"><span class="tri"></span>LLC</div>')

    html = (HTML_TEMPLATE
            .replace("__TITLE__", f"PCA of {len(cols)} features, {len(m)} wells")
            .replace("__SUB__", f"PC1 {var[0]:.0%}, PC2 {var[1]:.0%}, PC3 {var[2]:.0%} "
                                f"— {var[:3].sum():.0%} of the variance between them.")
            .replace("__VIRUSKEY__", vkey).replace("__CELLKEY__", ckey)
            .replace("__DATA__", json.dumps(data))
            .replace("__AXES__", json.dumps(axes)))
    (out / "pca_3d.html").write_text(html)


def main():
    a = parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    f, m = load(a.features, a.meta)
    cols = list(f.columns)
    scores, load_, var = pca(f.values.astype(float))

    n, k = len(m), m.combo.nunique()
    print(f"{n} wells, {len(cols)} features, {k} conditions")
    print(f"variance explained: " +
          ", ".join(f"PC{i + 1} {var[i]:.1%}" for i in range(4)) +
          f"   (first 3: {var[:3].sum():.1%})")
    print(f"\nshare of each axis that sits between conditions rather than within "
          f"(chance {(k - 1) / (n - 1):.3f}):")
    for i in range(3):
        print(f"  PC{i + 1}   condition {eta2(scores[:, i], m.combo):.3f}"
              f"   cell line {eta2(scores[:, i], m.cell_line):.3f}"
              f"   plate {eta2(scores[:, i], m.replicate):.3f}")

    fig = plt.figure(figsize=(13.5, 6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.75, 1], hspace=0.4, wspace=0.25)
    big = fig.add_subplot(gs[:, 0])
    scatter(big, m, scores, 0, 1, var)
    big.legend(handles=legend_handles(m), frameon=False, fontsize=8.5,
               labelcolor=TEXT, loc="best")
    scatter(fig.add_subplot(gs[0, 1]), m, scores, 0, 2, var)

    ax = fig.add_subplot(gs[1, 1])
    ax.bar(range(1, 9), var[:8] * 100, color=FAINT, edgecolor="white", lw=0.5)
    ax.set_xlabel("component", color=TEXT)
    ax.set_ylabel("% of variance", color=TEXT)
    style(ax)

    fig.suptitle("PCA: the conditions were not used to build these axes",
                 fontsize=12, color=TEXT, x=0.005, ha="left")
    fig.savefig(a.out / "pca_scores.png", facecolor="white", dpi=200,
                bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 6.5))
    for ax, i in zip(axes, range(3)):
        s = pd.Series(load_[i], index=cols).sort_values()
        ax.barh(range(len(s)), s.values,
                color=["#f47230" if x < 0 else "#257de0" for x in s.values],
                edgecolor="black", lw=0.5)
        ax.set_yticks(range(len(s)))
        ax.set_yticklabels(s.index, fontsize=7)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel(f"loading on PC{i + 1} ({var[i]:.0%})", color=TEXT)
        style(ax)
    fig.suptitle("What each axis is made of (z-scored features)",
                 fontsize=12, color=TEXT, x=0.005, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(a.out / "pca_loadings.png", facecolor="white", dpi=200,
                bbox_inches="tight")
    plt.close(fig)

    write_interactive_3d(m, scores, var, cols, a.out)
    print(f"\nwrote pca_scores.png, pca_loadings.png, pca_3d.html to {a.out}")
    print("  (pca_3d.html opens in any browser -- drag to rotate, scroll to zoom)")


if __name__ == "__main__":
    main()
