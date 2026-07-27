import pandas as pd, numpy as np, joblib, os, warnings, time, glob
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge

merged = pd.read_csv("merged_all_endpoints.csv")
res = pd.read_csv("model_results_final.csv")
DESC_COLS = [c for c in merged.columns if c not in
             ['MCD_ID','Target','A_type','A_value','M_type','SMILES','InChI Key','Molecular Formula','Max_Phase']]

def build_features(df):
    X = df[DESC_COLS].copy()
    X = pd.concat([X, pd.get_dummies(df['M_type'], prefix='mtype')], axis=1)
    return X.fillna(X.median(numeric_only=True))

os.makedirs("figures", exist_ok=True)
MODELS = {
    'HistGB': lambda: HistGradientBoostingRegressor(max_iter=150, max_depth=6, learning_rate=0.08, random_state=42),
    'RandomForest': lambda: RandomForestRegressor(n_estimators=150, min_samples_leaf=2, random_state=42, n_jobs=1),
    'Ridge': lambda: Ridge(alpha=2.0)
}

all_importances = []
oof_records = {}  # for scatter plots, top targets only
t0 = time.time()

for i, row in res.iterrows():
    ep, targ = row['endpoint'], row['target']
    fname = f"{ep}_{targ}".replace('/','-').replace(' ','_')[:150] + ".joblib"
    bundle = joblib.load(f"models/{fname}")
    model, feat_cols = bundle['model'], bundle['feature_columns']

    sub = merged[(merged['A_type']==ep) & (merged['Target']==targ)].copy()
    sub['pX'] = 9 - np.log10(sub['A_value'].clip(lower=1e-3))
    sub = sub[np.isfinite(sub['pX'])]
    X = build_features(sub).reindex(columns=feat_cols, fill_value=0)
    y = sub['pX'].values

    # permutation importance on the final (all-data-fit) model -- in-sample ranking, fast
    pi = permutation_importance(model, X, y, n_repeats=5, random_state=0, scoring='r2', n_jobs=1)
    imp = pd.DataFrame({'feature': feat_cols, 'importance_mean': pi.importances_mean, 'importance_std': pi.importances_std})
    imp['endpoint'] = ep; imp['target'] = targ
    all_importances.append(imp)

    print(f"[{i+1}/{len(res)}] {ep}/{targ[:30]} perm-importance done, elapsed={time.time()-t0:.0f}s", flush=True)

imp_all = pd.concat(all_importances, ignore_index=True)
imp_all.to_csv("feature_importance_all_models.csv", index=False)
print("Saved feature_importance_all_models.csv, total time", time.time()-t0)
