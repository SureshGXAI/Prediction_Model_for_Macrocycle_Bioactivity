import pandas as pd, numpy as np, joblib, warnings, os
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge

os.makedirs("figures", exist_ok=True)
merged = pd.read_csv("data/merged_all_endpoints.csv")
res = pd.read_csv("models/model_results_final.csv")
imp_all = pd.read_csv("results/feature_importance_all_models.csv")

DESC_COLS = [c for c in merged.columns if c not in
             ['MCD_ID','Target','A_type','A_value','M_type','SMILES','InChI Key','Molecular Formula','Max_Phase']]
def build_features(df):
    X = df[DESC_COLS].copy()
    X = pd.concat([X, pd.get_dummies(df['M_type'], prefix='mtype')], axis=1)
    return X.fillna(X.median(numeric_only=True))

# ---------- 1. Aggregate global feature importance (SHAP-summary-style) ----------
agg = (imp_all[imp_all.importance_mean > 0]
       .groupby('feature')['importance_mean'].agg(['mean','count'])
       .sort_values('mean', ascending=False).head(15))
fig, ax = plt.subplots(figsize=(8,6))
ax.barh(agg.index[::-1], agg['mean'][::-1], color='#4C72B0')
ax.set_xlabel("Mean permutation importance (Δ R²), averaged across 50 models")
ax.set_title("Globally most influential descriptors\n(permutation importance, aggregated across all target models)")
plt.tight_layout()
plt.savefig("figures/global_feature_importance.png", dpi=150)
plt.close()

# ---------- 2. Per-model importance for top 8 best-R2 models ----------
top8 = res.sort_values('best_CV_R2', ascending=False).head(8)
fig, axes = plt.subplots(4, 2, figsize=(12, 16))
for ax, (_, row) in zip(axes.flat, top8.iterrows()):
    sub_imp = (imp_all[(imp_all.endpoint==row.endpoint) & (imp_all.target==row.target)]
               .sort_values('importance_mean', ascending=False).head(8))
    ax.barh(sub_imp['feature'][::-1], sub_imp['importance_mean'][::-1], color='#55A868')
    ax.set_title(f"{row.target[:30]} ({row.endpoint}) R²={row.best_CV_R2:.2f}", fontsize=10)
    ax.tick_params(labelsize=8)
plt.suptitle("Top feature importances for the 8 best-performing models", y=1.0, fontsize=13)
plt.tight_layout()
plt.savefig("figures/top8_feature_importance.png", dpi=150)
plt.close()

# ---------- 3. Predicted vs actual scatter for top 6 models (5-fold OOF) ----------
MODELS = {
    'HistGB': lambda: HistGradientBoostingRegressor(max_iter=150, max_depth=6, learning_rate=0.08, random_state=42),
    'RandomForest': lambda: RandomForestRegressor(n_estimators=150, min_samples_leaf=2, random_state=42, n_jobs=1),
    'Ridge': lambda: Ridge(alpha=2.0)
}
top6 = res.sort_values('best_CV_R2', ascending=False).head(6)
fig, axes = plt.subplots(2, 3, figsize=(14,9))
for ax, (_, row) in zip(axes.flat, top6.iterrows()):
    sub = merged[(merged['A_type']==row.endpoint) & (merged['Target']==row.target)].copy()
    sub['pX'] = 9 - np.log10(sub['A_value'].clip(lower=1e-3))
    sub = sub[np.isfinite(sub['pX'])]
    X = build_features(sub); y = sub['pX'].values
    oof = np.zeros_like(y)
    kf = KFold(5, shuffle=True, random_state=0)
    for tr, te in kf.split(X):
        m = MODELS[row.best_model]()
        m.fit(X.iloc[tr], y[tr])
        oof[te] = m.predict(X.iloc[te])
    ax.scatter(y, oof, alpha=0.5, s=15, color='#C44E52')
    lims = [min(y.min(),oof.min()), max(y.max(),oof.max())]
    ax.plot(lims, lims, 'k--', linewidth=1)
    ax.set_xlabel("Actual pX"); ax.set_ylabel("Predicted pX (5-fold OOF)")
    ax.set_title(f"{row.target[:28]} ({row.endpoint})\nR²={row.best_CV_R2:.2f}", fontsize=10)
plt.suptitle("Predicted vs. actual potency — top 6 models (out-of-fold CV predictions)", y=1.02, fontsize=13)
plt.tight_layout()
plt.savefig("figures/predicted_vs_actual_top6.png", dpi=150, bbox_inches='tight')
plt.close()

# ---------- 4. Leaderboard (regenerate, nicer) ----------
res_sorted = res.sort_values(['endpoint','best_CV_R2'])
colors = {'IC50':'#4C72B0','EC50':'#DD8452','Ki':'#55A868','Kd':'#C44E52','Potency':'#8172B2'}
fig, ax = plt.subplots(figsize=(9, 13))
y_pos = range(len(res_sorted))
bar_colors = [colors[e] for e in res_sorted['endpoint']]
ax.barh(y_pos, res_sorted['best_CV_R2'], color=bar_colors)
labels = [f"{t[:35]} ({e})" for t, e in zip(res_sorted['target'], res_sorted['endpoint'])]
ax.set_yticks(y_pos); ax.set_yticklabels(labels, fontsize=7.5)
ax.axvline(0, color='black', linewidth=0.8)
ax.axvline(0.5, color='gray', linewidth=0.6, linestyle='--')
ax.set_xlabel("5-fold CV R² (predicting pIC50/pEC50/pKi/pKd/pPotency)")
ax.set_title("Per-target model performance (50 target-endpoint models)")
from matplotlib.patches import Patch
handles = [Patch(color=c, label=e) for e,c in colors.items()]
ax.legend(handles=handles, loc='lower right', fontsize=9)
plt.tight_layout()
plt.savefig("figures/model_leaderboard.png", dpi=150)
plt.close()

print("All figures saved to figures/")
print(os.listdir("figures"))
