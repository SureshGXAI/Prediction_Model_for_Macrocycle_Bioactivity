"""
Per-endpoint EDA: for each of the 7 endpoint types (IC50, EC50, Ki, Kd,
Potency, Activity, DC50), produce a 2x2 figure panel (potency histogram,
top-10 targets, macrocycle-class mix, MW distribution) plus per-endpoint
summary statistics, and a cross-endpoint target-concentration comparison.
"""
import pandas as pd, numpy as np, warnings, os
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
OUT = "eda_figures/by_endpoint"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv("data/merged_all_endpoints.csv")
df['pX'] = 9 - np.log10(df['A_value'].clip(lower=1e-3))

PALETTE = {'IC50':'#4C72B0','EC50':'#DD8452','Ki':'#55A868','Kd':'#C44E52',
           'Potency':'#8172B2','Activity':'#937860','DC50':'#DA8BC3'}
ENDPOINTS = ['IC50','EC50','Ki','Kd','Potency','Activity','DC50']

summary_rows = []

for ep in ENDPOINTS:
    sub = df[df['A_type']==ep].copy()
    if len(sub) == 0:
        continue
    color = PALETTE[ep]
    n_meas, n_cpd, n_targ = len(sub), sub['MCD_ID'].nunique(), sub['Target'].nunique()

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # 1. potency histogram
    ax = axes[0,0]
    ax.hist(sub['pX'], bins=min(40, max(10,n_meas//5)), color=color, edgecolor='white', linewidth=0.3)
    ax.axvline(sub['pX'].median(), color='black', linestyle='--', linewidth=1.1,
               label=f"median={sub['pX'].median():.2f}")
    ax.set_xlabel("pX"); ax.set_ylabel("Count"); ax.legend(fontsize=8)
    ax.set_title(f"Potency distribution (n={n_meas:,})", fontsize=10)

    # 2. top-10 targets
    ax = axes[0,1]
    tt = sub['Target'].value_counts().head(10)
    ax.barh([t[:28] for t in tt.index[::-1]], tt.values[::-1], color=color)
    ax.set_xlabel("Measurements"); ax.set_title(f"Top targets ({n_targ:,} total)", fontsize=10)
    ax.tick_params(labelsize=8)

    # 3. macrocycle class mix
    ax = axes[1,0]
    mc = sub.drop_duplicates('MCD_ID')['M_type'].value_counts()
    ax.pie(mc.values, labels=mc.index, autopct='%1.0f%%', textprops={'fontsize':7.5},
           colors=sns.color_palette("Set2", len(mc)))
    ax.set_title(f"Macrocycle class mix ({n_cpd:,} compounds)", fontsize=10)

    # 4. MW distribution
    ax = axes[1,1]
    mw = sub.drop_duplicates('MCD_ID')['MW']
    ax.hist(mw, bins=30, color=color, edgecolor='white', linewidth=0.3, alpha=0.85)
    ax.axvline(mw.median(), color='black', linestyle='--', linewidth=1.1, label=f"median={mw.median():.0f}")
    ax.set_xlabel("MW"); ax.set_ylabel("Compounds"); ax.legend(fontsize=8)
    ax.set_title("Molecular weight distribution", fontsize=10)

    plt.suptitle(f"{ep} -- EDA panel", fontsize=14, fontweight='bold', y=1.0)
    plt.tight_layout()
    plt.savefig(f"{OUT}/{ep}_panel.png", dpi=150, bbox_inches='tight')
    plt.close()

    top5_share = sub['Target'].value_counts().head(5).sum() / n_meas * 100
    summary_rows.append({
        'endpoint': ep, 'n_measurements': n_meas, 'n_compounds': n_cpd, 'n_targets': n_targ,
        'median_nM': round(sub['A_value'].median(),2), 'mean_pX': round(sub['pX'].mean(),2),
        'std_pX': round(sub['pX'].std(),2), 'skew_pX': round(sub['pX'].skew(),2),
        'median_MW': round(sub.drop_duplicates('MCD_ID')['MW'].median(),1),
        'top5_target_share_pct': round(top5_share,1),
        'targets_ge30cpds': int((sub['Target'].value_counts()>=30).sum())
    })
    print(f"{ep}: panel saved, n={n_meas}, top-5 targets = {top5_share:.1f}% of measurements")

summary = pd.DataFrame(summary_rows)
summary.to_csv(f"{OUT}/per_endpoint_summary.csv", index=False)
print()
print(summary.to_string(index=False))

# Cross-endpoint target-concentration comparison
fig, ax = plt.subplots(figsize=(8,4.5))
ax.bar(summary['endpoint'], summary['top5_target_share_pct'], color=[PALETTE[e] for e in summary['endpoint']])
for i,v in enumerate(summary['top5_target_share_pct']):
    ax.text(i, v+1, f"{v:.0f}%", ha='center', fontsize=9)
ax.set_ylabel("% of measurements from top-5 targets")
ax.set_title("Target concentration by endpoint\n(how dominated is each endpoint by its biggest targets?)")
plt.tight_layout()
plt.savefig(f"{OUT}/target_concentration_comparison.png", dpi=150)
plt.close()
print("\nSaved target_concentration_comparison.png")
