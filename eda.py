"""
Exploratory data analysis on merged_all_endpoints.csv.
Produces summary statistics (CSV) and a set of figures (histograms, bar
charts, boxplots, correlation heatmap) into eda_figures/.
"""
import pandas as pd, numpy as np, warnings, os
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
OUT = "eda_figures"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv("data/merged_all_endpoints.csv")
df['pX'] = 9 - np.log10(df['A_value'].clip(lower=1e-3))

PALETTE = {'IC50':'#4C72B0','EC50':'#DD8452','Ki':'#55A868','Kd':'#C44E52','Potency':'#8172B2','Activity':'#937860','DC50':'#DA8BC3'}

# ---------- 1. Endpoint type distribution ----------
fig, ax = plt.subplots(figsize=(7,4.5))
order = df['A_type'].value_counts().index
counts = df['A_type'].value_counts()
ax.bar(order, counts.values, color=[PALETTE.get(x,'#999') for x in order])
for i,v in enumerate(counts.values):
    ax.text(i, v+400, f"{v:,}", ha='center', fontsize=9)
ax.set_ylabel("Number of measurements")
ax.set_title("Distribution of endpoint (assay) types (n=59,403 total)")
plt.tight_layout(); plt.savefig(f"{OUT}/01_endpoint_distribution.png", dpi=150); plt.close()

# ---------- 2. Macrocycle type distribution ----------
fig, ax = plt.subplots(figsize=(7,4.5))
mt = df.drop_duplicates('MCD_ID')['M_type'].value_counts()
ax.barh(mt.index[::-1], mt.values[::-1], color='#4C72B0')
for i,v in enumerate(mt.values[::-1]):
    ax.text(v+300, i, f"{v:,}", va='center', fontsize=9)
ax.set_xlabel("Number of unique compounds")
ax.set_title(f"Macrocycle class distribution ({df['MCD_ID'].nunique():,} unique compounds)")
plt.tight_layout(); plt.savefig(f"{OUT}/02_macrocycle_type_distribution.png", dpi=150); plt.close()

# ---------- 3. pX distribution overall + by endpoint ----------
fig, axes = plt.subplots(1, 2, figsize=(13,4.5))
axes[0].hist(df['pX'], bins=60, color='#4C72B0', edgecolor='white', linewidth=0.3)
axes[0].axvline(df['pX'].median(), color='red', linestyle='--', linewidth=1.2, label=f"median={df['pX'].median():.2f}")
axes[0].set_xlabel("pX  (9 \u2212 log10(value in nM))"); axes[0].set_ylabel("Count")
axes[0].set_title("Overall potency distribution (all endpoints pooled)")
axes[0].legend()

for ep in PALETTE:
    sub = df[df['A_type']==ep]['pX']
    if len(sub) > 20:
        axes[1].hist(sub, bins=40, alpha=0.5, label=f"{ep} (n={len(sub):,})", color=PALETTE[ep], density=True)
axes[1].set_xlabel("pX"); axes[1].set_ylabel("Density")
axes[1].set_title("Potency distribution by endpoint (normalized)")
axes[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/03_potency_distribution.png", dpi=150); plt.close()

# ---------- 4. Boxplot of pX by endpoint ----------
fig, ax = plt.subplots(figsize=(8,5))
order2 = [e for e in PALETTE if e in df['A_type'].unique()]
sns.boxplot(data=df, x='A_type', y='pX', order=order2, palette=PALETTE, ax=ax, fliersize=2)
ax.set_xlabel("Endpoint"); ax.set_ylabel("pX")
ax.set_title("Potency (pX) spread by endpoint type")
plt.tight_layout(); plt.savefig(f"{OUT}/04_potency_boxplot_by_endpoint.png", dpi=150); plt.close()

# ---------- 5. Top 15 most-measured targets ----------
fig, ax = plt.subplots(figsize=(8,6))
top_targets = df['Target'].value_counts().head(15)
ax.barh([t[:35] for t in top_targets.index[::-1]], top_targets.values[::-1], color='#55A868')
ax.set_xlabel("Number of measurements")
ax.set_title("Top 15 most-measured targets (across all endpoints)")
plt.tight_layout(); plt.savefig(f"{OUT}/05_top15_targets.png", dpi=150); plt.close()

# ---------- 6. Long tail: compounds per target ----------
fig, ax = plt.subplots(figsize=(7,4.5))
tc = df.groupby(['Target'])['MCD_ID'].nunique()
ax.hist(tc, bins=np.logspace(0, np.log10(tc.max()), 40), color='#C44E52', edgecolor='white', linewidth=0.3)
ax.set_xscale('log')
ax.set_xlabel("Unique compounds per target (log scale)"); ax.set_ylabel("Number of targets")
ax.set_title(f"Long-tail target distribution ({df['Target'].nunique():,} unique targets;\nmedian={int(tc.median())} compound(s)/target, max={int(tc.max())})")
plt.tight_layout(); plt.savefig(f"{OUT}/06_target_long_tail.png", dpi=150); plt.close()

# ---------- 7. Key descriptor histograms ----------
desc = ['MW','LogP','PSA','HBD','HBA','RotB','Largest Ring Size','DOU']
fig, axes = plt.subplots(2, 4, figsize=(16,7))
compounds = df.drop_duplicates('MCD_ID')
for ax, col in zip(axes.flat, desc):
    ax.hist(compounds[col].dropna(), bins=40, color='#4C72B0', edgecolor='white', linewidth=0.3)
    ax.set_title(col, fontsize=10)
    ax.set_ylabel("Compounds", fontsize=8)
plt.suptitle(f"Key descriptor distributions ({compounds.shape[0]:,} unique compounds)", y=1.02, fontsize=13)
plt.tight_layout(); plt.savefig(f"{OUT}/07_descriptor_histograms.png", dpi=150, bbox_inches='tight'); plt.close()

# ---------- 8. Correlation heatmap ----------
corr_cols = ['MW','LogP','HBA','HBD','RotB','PSA','DOU','FSP3 Ratio','TotalOxygen_HA',
             'TotalNitrogen_HA','Largest Ring Size','sRot','Max_Gap_Size','Mean_Gap_Size']
corr = compounds[corr_cols].corr()
fig, ax = plt.subplots(figsize=(10,8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', center=0, ax=ax, annot_kws={"size":7}, cbar_kws={"shrink":0.8})
ax.set_title("Descriptor correlation matrix")
plt.tight_layout(); plt.savefig(f"{OUT}/08_descriptor_correlation.png", dpi=150); plt.close()

# ---------- 9. MW vs LogP chemical space, colored by macrocycle type ----------
fig, ax = plt.subplots(figsize=(8,6))
mtypes = compounds['M_type'].unique()
colors9 = sns.color_palette("tab10", len(mtypes))
for mt_, c in zip(mtypes, colors9):
    sub = compounds[compounds['M_type']==mt_]
    ax.scatter(sub['MW'], sub['LogP'], s=6, alpha=0.4, label=f"{mt_} (n={len(sub):,})", color=c)
ax.set_xlabel("Molecular Weight"); ax.set_ylabel("LogP")
ax.set_title("Chemical space: MW vs LogP by macrocycle class")
ax.legend(fontsize=8, markerscale=3)
plt.tight_layout(); plt.savefig(f"{OUT}/09_MW_vs_LogP_chemspace.png", dpi=150); plt.close()

# ---------- 10. Max_Phase (development stage) distribution ----------
fig, ax = plt.subplots(figsize=(7,4.5))
mp = compounds['Max_Phase'].value_counts().sort_index()
ax.bar(mp.index.astype(str), mp.values, color='#8172B2')
for i,v in enumerate(mp.values):
    ax.text(i, v+200, f"{v:,}", ha='center', fontsize=9)
ax.set_xlabel("Max clinical phase reached"); ax.set_ylabel("Number of compounds")
ax.set_title("Compound development-stage distribution")
plt.tight_layout(); plt.savefig(f"{OUT}/10_max_phase_distribution.png", dpi=150); plt.close()

print("All EDA figures saved to", OUT)
print(sorted(os.listdir(OUT)))

# ---------- Summary statistics tables ----------
summary_endpoint = df.groupby('A_type').agg(
    n_measurements=('A_value','count'),
    n_compounds=('MCD_ID','nunique'),
    n_targets=('Target','nunique'),
    median_value_nM=('A_value','median'),
    mean_pX=('pX','mean'),
    std_pX=('pX','std'),
).round(2).sort_values('n_measurements', ascending=False)
summary_endpoint.to_csv(f"{OUT}/summary_by_endpoint.csv")

desc_stats = compounds[corr_cols + ['MW','LogP']].describe().T.round(2)
desc_stats.to_csv(f"{OUT}/summary_descriptor_stats.csv")

print(summary_endpoint)
