"""
True SHAP analysis for the macrocycle potency models.

This uses the real `shap` library (TreeExplainer for HistGB/RandomForest,
LinearExplainer for Ridge) to compute exact/approximate Shapley additive
feature attributions per prediction -- NOT the permutation-importance
substitute in interpret.py, which was used only because this sandbox has
no internet access to install `shap`.

Run this in an environment where you can `pip install shap`.

Usage
-----
    pip install shap matplotlib pandas numpy scikit-learn joblib
    python shap_analysis.py --endpoint IC50 --target "GTPase KRas"
    python shap_analysis.py --all          # run for every one of the 50 models

Outputs (per model), written to shap_figures/{endpoint}_{target}/:
    - summary_bar.png        mean |SHAP value| per feature (global importance)
    - beeswarm.png           SHAP summary/beeswarm plot (distribution + direction)
    - dependence_<feat>.png  dependence plot for the single most important feature
    - shap_values.csv        raw per-compound, per-feature SHAP values
"""
import argparse
import os

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import Ridge

MODELS_DIR = "models"
DATA_CSV = "data/merged_all_endpoints.csv"
RESULTS_CSV = "models/model_results_final.csv"
OUT_DIR = "shap_figures"

DESC_COLS_EXCLUDE = {"MCD_ID", "Target", "A_type", "A_value", "M_type",
                     "SMILES", "InChI Key", "Molecular Formula", "Max_Phase"}


def build_features(df, feature_columns):
    X = df[[c for c in df.columns if c not in DESC_COLS_EXCLUDE]].copy()
    X = pd.concat([X, pd.get_dummies(df["M_type"], prefix="mtype")], axis=1)
    return X.reindex(columns=feature_columns, fill_value=0).fillna(0)


def run_one(endpoint, target, merged, max_background=200):
    fname = f"models-{endpoint}_{target}".replace("/", "-").replace(" ", "_")[:150] + ".joblib"
    bundle = joblib.load(os.path.join(MODELS_DIR, fname))
    model, feat_cols = bundle["model"], bundle["feature_columns"]

    sub = merged[(merged["A_type"] == endpoint) & (merged["Target"] == target)].copy()
    X = build_features(sub, feat_cols)
    if len(X) > max_background:
        X_bg = X.sample(max_background, random_state=0)
    else:
        X_bg = X

    # Pick the right explainer for the model type
    if isinstance(model, Ridge):
        explainer = shap.LinearExplainer(model, X_bg)
    else:
        # Works for HistGradientBoostingRegressor and RandomForestRegressor
        explainer = shap.TreeExplainer(model, X_bg)

    shap_values = explainer(X_bg)

    out_dir = os.path.join(OUT_DIR, f"{endpoint}_{target}".replace("/", "-").replace(" ", "_")[:150])
    os.makedirs(out_dir, exist_ok=True)

    # Global importance bar plot
    shap.plots.bar(shap_values, show=False, max_display=15)
    plt.title(f"SHAP feature importance: {target} ({endpoint})")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "summary_bar.png"), dpi=150)
    plt.close()

    # Beeswarm (distribution + direction of effect)
    shap.plots.beeswarm(shap_values, show=False, max_display=15)
    plt.title(f"SHAP summary: {target} ({endpoint})")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "beeswarm.png"), dpi=150)
    plt.close()

    # Dependence plot for the single most important feature
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    top_feat_idx = int(np.argmax(mean_abs))
    top_feat = feat_cols[top_feat_idx]
    shap.plots.scatter(shap_values[:, top_feat], show=False)
    plt.title(f"SHAP dependence: {top_feat} -- {target} ({endpoint})")
    plt.tight_layout()
    safe_feat = top_feat.replace("/", "-").replace(" ", "_")
    plt.savefig(os.path.join(out_dir, f"dependence_{safe_feat}.png"), dpi=150)
    plt.close()

    # Raw values
    sv_df = pd.DataFrame(shap_values.values, columns=feat_cols)
    sv_df.insert(0, "MCD_ID", sub.loc[X_bg.index, "MCD_ID"].values)
    sv_df.to_csv(os.path.join(out_dir, "shap_values.csv"), index=False)

    print(f"[{endpoint}/{target}] SHAP done -> {out_dir}  (top feature: {top_feat})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint")
    ap.add_argument("--target")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    merged = pd.read_csv(DATA_CSV)
    os.makedirs(OUT_DIR, exist_ok=True)

    if args.all:
        res = pd.read_csv(RESULTS_CSV)
        for _, row in res.iterrows():
            run_one(row["endpoint"], row["target"], merged)
    elif args.endpoint and args.target:
        run_one(args.endpoint, args.target, merged)
    else:
        ap.error("Pass --all, or both --endpoint and --target")


if __name__ == "__main__":
    main()
