"""Redraw main-text Fig. 1 (atlas overview) so that it shows exactly the quantities of Table 1.

Panel B plots dead features as 4,608 minus the alive count, the definition used in Table 1
and the text (features never activating on the 100K held-out positions), and panel D uses
the alignment labels of Table 1 ("Aligned" / "Non-aligned"). Values and style come from the
original figure script; only those two panels differ.

Writes paper/scientific_reports_revision/figures/gb_fig1_atlas_overview.pdf.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper/scientific_reports_revision/figures/gb_fig1_atlas_overview.pdf"
N_FEATURES = 4608

sys.path.insert(0, str(ROOT / "paper"))
import generate_figures_v2 as g  # noqa: E402  (style, colours and per-layer values)
import matplotlib.pyplot as plt  # noqa: E402

D = g.LAYER_DATA
layers = D["layers"]
dead = [N_FEATURES - a for a in D["alive"]]
n_aligned = sum(D["svd_aligned"])
pct_non_aligned = 100 * (1 - n_aligned / sum(D["alive"]))

fig, axes = plt.subplots(2, 2, figsize=(7, 5.5))
ticks = [0, 3, 6, 9, 12, 15, 17]

ax = axes[0, 0]
ax.plot(layers, [v * 100 for v in D["var_expl"]], "o-", color=g.COLORS["blue"],
        markersize=4, linewidth=1.5)
ax.set_xlabel("Layer")
ax.set_ylabel("Variance explained (%)")
ax.set_title("A  SAE reconstruction quality", fontweight="bold", loc="left")
ax.set_ylim(74, 88)
ax.set_xticks(ticks)
ax.axhline(80, color=g.COLORS["gray"], linestyle="--", alpha=0.3, linewidth=0.8)

ax = axes[0, 1]
ax.bar(layers, dead, color=g.COLORS["red"], alpha=0.7, width=0.8)
ax.set_xlabel("Layer")
ax.set_ylabel("Dead features (of 4,608)")
ax.set_title("B  Dead features by layer", fontweight="bold", loc="left")
ax.set_xticks(ticks)

ax = axes[1, 0]
ax.plot(layers, D["ann_pct"], "s-", color=g.COLORS["green"], markersize=4, linewidth=1.5)
ax.fill_between(layers, D["ann_pct"], alpha=0.15, color=g.COLORS["green"])
ax.set_xlabel("Layer")
ax.set_ylabel("Annotated features (%)")
ax.set_title("C  Biological annotation rate", fontweight="bold", loc="left")
ax.set_ylim(42, 62)
ax.set_xticks(ticks)
i = int(np.argmin(D["ann_pct"]))
ax.annotate(f"L{i}: {D['ann_pct'][i]}%", xy=(i, D["ann_pct"][i]),
            xytext=(i + 2.5, D["ann_pct"][i] - 2),
            arrowprops=dict(arrowstyle="->", color=g.COLORS["gray"]),
            fontsize=7, color=g.COLORS["gray"])

ax = axes[1, 1]
ax.bar(layers, D["svd_aligned"], color=g.COLORS["orange"], alpha=0.8, width=0.8)
ax.set_xlabel("Layer")
ax.set_ylabel("Aligned features")
ax.set_title("D  Single-axis alignment (top-50 axes)", fontweight="bold", loc="left")
ax.set_xticks(ticks)
ax.set_ylim(0, 50)
ax.text(0.98, 0.95, f"{pct_non_aligned:.1f}% non-aligned\nacross all layers",
        transform=ax.transAxes, ha="right", va="top", fontsize=7,
        color=g.COLORS["gray"], style="italic")

plt.tight_layout()
fig.savefig(OUT)
plt.close(fig)
print(f"wrote {OUT}  (dead L0={dead[0]}, L16={dead[16]}, L17={dead[17]}; "
      f"non-aligned {pct_non_aligned:.1f}%)")
