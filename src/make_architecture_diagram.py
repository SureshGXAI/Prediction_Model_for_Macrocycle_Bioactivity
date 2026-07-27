import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(13, 9))
ax.set_xlim(0, 13); ax.set_ylim(0, 9)
ax.axis('off')

def box(x, y, w, h, text, fc, ec='#333333', fs=8.6, tcolor='white'):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.1",
                        linewidth=1.3, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(b)
    ax.text(x+w/2, y+h/2, text, ha='center', va='center', fontsize=fs,
            fontweight='bold', color=tcolor, zorder=3, linespacing=1.3)

def layer_label(x, y, text):
    ax.text(x, y, text, fontsize=9.5, fontweight='bold', color='#555555', style='italic')

def arrow(x1,y1,x2,y2,color='#444444',style='-|>'):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2), arrowstyle=style, mutation_scale=14,
                                  linewidth=1.5, color=color, zorder=1))

# Layer 1: Sources
layer_label(0.1, 8.6, "1. DATA SOURCES")
box(0.2, 7.6, 2.6, 0.8, "All.csv\n(structures + descriptors)", '#4C72B0')
box(3.0, 7.6, 2.9, 0.8, "Biological_Activities.csv\n(raw assay records)", '#4C72B0')

# Layer 2: Ingestion / ETL
layer_label(0.1, 7.0, "2. DATA ENGINEERING (ETL)")
box(0.2, 5.9, 5.7, 0.8, "process_and_merge_data.py -- clean, dedupe (median), filter, join on MCD_ID -> merged_all_endpoints.csv", '#55A868', fs=8.2)
arrow(1.5, 7.6, 1.5, 6.7)
arrow(4.4, 7.6, 4.4, 6.7)

# Layer 3: Feature/target selection
layer_label(0.1, 5.3, "3. TARGET SELECTION & FEATURIZATION")
box(0.2, 4.2, 5.7, 0.8, "target_candidates.csv (>=30 cpds/target) -> 50 descriptor feature matrix + one-hot M_type", '#DD8452', fs=8.2)
arrow(3.0, 5.9, 3.0, 5.0)

# Layer 4: Training
layer_label(0.1, 3.6, "4. MODEL TRAINING (pipeline.py)")
box(0.2, 2.4, 5.7, 0.9, "50x [HistGB / RandomForest / Ridge]\n5-fold CV + cluster-holdout robustness check\nbest model refit on all data", '#C44E52', fs=8.3)
arrow(3.0, 4.2, 3.0, 3.3)

# Layer 5: Registry
layer_label(6.4, 6.5, "5. MODEL REGISTRY / MLOPS")
box(6.5, 5.5, 5.8, 0.9, "MLflow Tracking + Model Registry\n(params, metrics, versioned artifacts)\nregister_models.py", '#8172B2', fs=8.3)
arrow(5.9, 2.9, 6.5, 5.7)

# Layer 6: Serving
layer_label(6.4, 4.9, "6. SERVING")
box(6.5, 3.8, 2.6, 0.9, "mlflow models serve\n(single-model, dev/test)", '#8172B2', fs=8.0)
box(9.4, 3.8, 2.9, 0.9, "serve_router.py\nFastAPI multi-model router\n(lazy-load + cache, 50 models)", '#8172B2', fs=7.8)
arrow(7.4, 5.5, 7.4, 4.7)
arrow(10.8, 5.5, 10.8, 4.7)

# Layer 7: Interpretability (side branch)
layer_label(6.4, 3.3, "INTERPRETABILITY (cross-cutting)")
box(6.5, 2.2, 5.8, 0.9, "interpret.py (permutation importance, all 50 models)\nshap_analysis.py (TreeExplainer / LinearExplainer)", '#4C72B0', fs=8.0)
arrow(9.4, 2.4, 9.4, 3.1, color='#999999', style='-')

# Layer 8: Consumers / monitoring
layer_label(6.4, 1.6, "7. CONSUMERS & GOVERNANCE")
box(6.5, 0.3, 2.6, 0.9, "Client apps\n(REST /predict)", '#333333', fs=8.2)
box(9.4, 0.3, 2.9, 0.9, "Monitoring: CV R2 drift,\ninput-schema validation,\nretraining triggers", '#333333', fs=7.6)
arrow(7.8, 3.8, 7.8, 1.2)
arrow(10.8, 3.8, 10.8, 1.2)

ax.text(6.5, 8.6, "Macrocycle Bioactivity Prediction -- System Architecture",
        fontsize=13, fontweight='bold', color='#111111')

plt.tight_layout()
plt.savefig("figures/architecture_diagram.png", dpi=200, bbox_inches='tight', facecolor='white')
print("saved")
