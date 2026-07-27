import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import numpy as np

fig, ax = plt.subplots(figsize=(14, 5))
ax.set_xlim(0, 14); ax.set_ylim(0, 5)
ax.axis('off')

def box(x, y, w, h, text, fc, ec='#333333', fs=9.5, fw='bold', tcolor='white'):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
                        linewidth=1.4, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(b)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fs,
             fontweight=fw, color=tcolor, zorder=3, linespacing=1.35)
    return b

def arrow(x1, y1, x2, y2, color='#444444'):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=16,
                         linewidth=1.8, color=color, zorder=1)
    ax.add_patch(a)

# ---- Stage 1: raw data ----
box(0.2, 2.9, 2.0, 1.6, "All.csv\n50,654 macrocycles\n50 descriptors + SMILES", '#4C72B0', fs=8.7)
box(0.2, 0.6, 2.0, 1.6, "Biological_Activities.csv\n99,014 records\nIC50 / EC50 / Ki / Kd / Potency", '#4C72B0', fs=8.3)

arrow(2.25, 3.4, 2.9, 2.7)
arrow(2.25, 1.6, 2.9, 2.3)

# ---- Stage 2: merge & clean ----
box(2.95, 1.85, 2.15, 1.7, "Merge on MCD_ID\nclean + dedupe (median)\nfilter placeholders", '#55A868', fs=8.8)
arrow(5.15, 2.7, 5.75, 2.7)

# ---- Stage 3: modeling ----
box(5.8, 1.85, 2.35, 1.7, "50 target models\nHistGB / RF / Ridge\non 26k macrocycles\n5-fold CV", '#DD8452', fs=8.6)
arrow(8.2, 2.7, 8.8, 2.7)

# ---- Stage 4: interpretation ----
box(8.85, 1.85, 2.25, 1.7, "Interpretability\npermutation importance\n+ SHAP (TreeExplainer)", '#C44E52', fs=8.6)
arrow(11.15, 2.7, 11.75, 2.7)

# ---- Stage 5: deployment ----
box(11.8, 1.85, 2.0, 1.7, "MLflow\nregistry + REST\nserving (50 models)", '#8172B2', fs=8.6)

# ---- bottom strip: key numbers ----
ax.text(7, 0.15, "median CV R\u00b2 = 0.44   |   59,403 measurements   |   27,601 compounds   |   2,168 targets   |   50 deployable models",
        ha='center', va='center', fontsize=9.3, color='#222222', style='italic')

ax.text(7, 4.65, "Macrocycle Bioactivity Prediction: from raw assay data to deployed models",
        ha='center', va='center', fontsize=13.5, fontweight='bold', color='#111111')

plt.tight_layout()
plt.savefig("figures/TOC_graphic.png", dpi=200, bbox_inches='tight', facecolor='white')
print("saved TOC_graphic.png")
