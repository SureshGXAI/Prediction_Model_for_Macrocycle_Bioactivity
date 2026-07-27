import pandas as pd, numpy as np, joblib, os, warnings, time, sys
warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import spearmanr

merged = pd.read_csv("data/merged_all_endpoints.csv")
candidates = pd.read_csv("data/target_candidates.csv")

DESC_COLS = [c for c in merged.columns if c not in
             ['MCD_ID','Target','A_type','A_value','M_type','SMILES','InChI Key','Molecular Formula','Max_Phase']]

def build_features(df):
    X = df[DESC_COLS].copy()
    X = pd.concat([X, pd.get_dummies(df['M_type'], prefix='mtype')], axis=1)
    return X.fillna(X.median(numeric_only=True))

def cluster_holdout_r2(X, y, seed=42):
    Xs = StandardScaler().fit_transform(X)
    k = min(6, max(2, len(X)//15))
    labels = KMeans(n_clusters=k, n_init=3, random_state=seed).fit_predict(Xs)
    counts = pd.Series(labels).value_counts()
    order = list(counts.index); rng = np.random.RandomState(seed); rng.shuffle(order)
    test_mask = np.zeros(len(X), dtype=bool)
    n_target = int(len(X)*0.2)
    acc = 0
    for c in order:
        if acc >= n_target: break
        m = labels == c
        test_mask |= m; acc += m.sum()
    if test_mask.sum() < 5 or test_mask.sum() > len(X)-5:
        return np.nan
    m = HistGradientBoostingRegressor(max_iter=150, max_depth=6, learning_rate=0.08, random_state=seed)
    m.fit(X[~test_mask], y[~test_mask])
    return r2_score(y[test_mask], m.predict(X[test_mask]))

MODELS = {
    'HistGB': lambda: HistGradientBoostingRegressor(max_iter=150, max_depth=6, learning_rate=0.08, random_state=42),
    'RandomForest': lambda: RandomForestRegressor(n_estimators=150, min_samples_leaf=2, random_state=42, n_jobs=1),
    'Ridge': lambda: Ridge(alpha=2.0)
}

os.makedirs("models", exist_ok=True)
TOPN = 10
selected = (candidates[candidates['endpoint'].isin(['IC50','EC50','Ki','Kd','Potency'])]
            .sort_values(['endpoint','n'], ascending=[True,False]).groupby('endpoint').head(TOPN))

out_path = "models/model_results_final.csv"
if os.path.exists(out_path):
    os.remove(out_path)
header_written = False

t0=time.time()
for i, row in enumerate(selected.itertuples()):
    ep, targ, n = row.endpoint, row.target, row.n
    sub = merged[(merged['A_type']==ep) & (merged['Target']==targ)].copy()
    if len(sub) < 30:
        continue
    sub['pX'] = 9 - np.log10(sub['A_value'].clip(lower=1e-3))
    sub = sub[np.isfinite(sub['pX'])]
    X = build_features(sub); y = sub['pX'].values

    kf = KFold(5, shuffle=True, random_state=0)
    cv_scores = {name: {'r2':[], 'rmse':[], 'sp':[]} for name in MODELS}
    for tr, te in kf.split(X):
        for name, ctor in MODELS.items():
            m = ctor()
            m.fit(X.iloc[tr], y[tr])
            pred = m.predict(X.iloc[te])
            cv_scores[name]['r2'].append(r2_score(y[te], pred))
            cv_scores[name]['rmse'].append(np.sqrt(mean_squared_error(y[te], pred)))
            sp = spearmanr(y[te], pred).correlation
            cv_scores[name]['sp'].append(sp if sp==sp else np.nan)

    row_res = {'endpoint': ep, 'target': targ, 'n': len(sub), 'y_std': round(y.std(),2)}
    best_name, best_r2 = None, -1e9
    for name in MODELS:
        r2m = np.nanmean(cv_scores[name]['r2'])
        row_res[f'{name}_CV_R2'] = round(r2m, 3)
        row_res[f'{name}_CV_RMSE'] = round(np.nanmean(cv_scores[name]['rmse']), 3)
        row_res[f'{name}_CV_Spearman'] = round(np.nanmean(cv_scores[name]['sp']), 3)
        if r2m > best_r2:
            best_r2, best_name = r2m, name
    row_res['best_model'] = best_name
    row_res['best_CV_R2'] = round(best_r2, 3)
    row_res['cluster_holdout_R2'] = round(cluster_holdout_r2(X, y), 3)

    final_model = MODELS[best_name]()
    final_model.fit(X, y)
    fname = f"models/{ep}_{targ}".replace('/','-').replace(' ','_')[:150] + ".joblib"
    joblib.dump({'model': final_model, 'feature_columns': X.columns.tolist(),
                 'endpoint': ep, 'target': targ, 'best_model_type': best_name,
                 'cv_r2': best_r2}, f"models/{fname}")

    pd.DataFrame([row_res]).to_csv(out_path, mode='a', header=not header_written, index=False)
    header_written = True
    print(f"[{i+1}/{len(selected)}] {ep} / {targ[:40]} n={n} best={best_name} CV_R2={best_r2:.3f} elapsed={time.time()-t0:.0f}s", flush=True)

print("DONE", time.time()-t0)
