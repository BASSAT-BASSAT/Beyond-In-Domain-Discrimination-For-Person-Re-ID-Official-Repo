"""Forest plot of the paired-bootstrap results (paper Sec. 5.4).

Reads reports/review_response/significance/bootstrap_results.csv (four-benchmark average mAP)
and writes figures/significance_forest.pdf.
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "reports/review_response/significance/bootstrap_results.csv"
OUT = ROOT / "figures/significance_forest.pdf"

rows = {}
with open(CSV, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["metric"] == "mAP" and r["benchmark"] == "avg":
            rows[(r["A"], r["B"])] = r

# (label, A, B, sign): sign=-1 flips A-B so every row reads "effect of the named change"
ITEMS = [
    ("ArcFace vs. default", None, None, None),
    ("Strong Baseline", "B2", "R0", 1),
    ("OSNet", "OSNet_B2", "OSNet_R0", 1),
    ("ConvNeXt-S", "ConvNeXtS_B2", "ConvNeXtS_R0", 1),
    ("Strong Baseline, both + triplet", "B3", "R0", 1),
    ("Adding triplet loss (Strong Baseline)", None, None, None),
    ("Linear softmax", "B0", "B1", -1),
    ("ArcFace", "B2", "B3", -1),
    ("Sub-center ArcFace", "B5", "B4", 1),
    ("SphereFace2", "B7", "B6", 1),
]

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
INK, MARK, MUTED = "#1f1f1f", "#2a5d9f", "#8a8a8a"

fig, ax = plt.subplots(figsize=(4.8, 2.55))
y, ticks, labels = 0, [], []
for label, a, b, sign in ITEMS:
    y -= 1
    if a is None:  # group header
        ax.text(-6.35, y, label, ha="left", va="center", fontweight="bold", color=INK)
        continue
    r = rows[(a, b)]
    d = sign * float(r["delta"])
    lo, hi = sorted(sign * float(r[k]) for k in ("ci_lo", "ci_hi"))
    hlo, hhi = sorted(sign * float(r[k]) for k in ("hier_ci_lo", "hier_ci_hi"))
    ax.plot([hlo, hhi], [y, y], color=MARK, lw=0.9, solid_capstyle="butt", zorder=2)
    ax.plot([lo, hi], [y, y], color=MARK, lw=3.2, solid_capstyle="butt", zorder=3)
    ax.plot(d, y, "o", ms=4.2, color="white", mec=MARK, mew=1.1, zorder=4)
    ax.text(7.05, y, f"{d:+.2f}", ha="right", va="center", color=INK)
    ax.text(-6.1, y, label, ha="left", va="center", color=INK)

ax.axvline(0, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)
ax.set_xlim(-6.4, 7.1)
ax.set_ylim(y - 0.7, 0.1)
ax.set_xticks([-2, 0, 2, 4])
ax.set_yticks([])
ax.set_xlabel(r"$\Delta$ average mAP (points)", labelpad=2)
for s in ("left", "right", "top"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_bounds(-2.4, 5.2)
ax.tick_params(axis="x", length=2.5, width=0.6, pad=1.5)

# legend drawn by hand, in the free right half of the first header row
ly = -1
ax.plot([0.35, 0.95], [ly, ly], color=MARK, lw=3.2, solid_capstyle="butt")
ax.text(1.05, ly, "95% CI, queries", va="center", fontsize=7, color=INK)
ax.plot([3.55, 4.15], [ly, ly], color=MARK, lw=0.9)
ax.text(4.25, ly, "queries + seeds", va="center", fontsize=7, color=INK)
ax.text(7.05, -0.2, r"$\Delta$mAP", ha="right", va="center", fontsize=7, color=MUTED)

fig.tight_layout(pad=0.2)
OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, bbox_inches="tight")
fig.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight")
print("wrote", OUT)
