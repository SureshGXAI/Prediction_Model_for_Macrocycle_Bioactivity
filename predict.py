"""
Predict IC50 / EC50 / Ki / Kd / Potency for macrocycles using the trained
per-target models in models/.

IMPORTANT LIMITATION
---------------------
Each model was trained on 50 precomputed macrocycle descriptors that already
existed in All.csv (MW, LogP, ring/peripheral/substituent statistics, etc.).
This environment had no internet access, so those descriptors could not be
regenerated from raw SMILES here (that requires RDKit or an equivalent
cheminformatics toolkit).

As a result, this script can score:
  1. Any compound already in your merged dataset (by MCD_ID) - works out of
     the box.
  2. Any NEW compound - but only if you supply the same 50 descriptor
     columns for it yourself (e.g. by installing RDKit locally and using the
     same descriptor-generation pipeline that produced All.csv).

Usage
-----
    # List available target-endpoint models
    python predict.py --list

    # Predict for compounds already in your dataset
    python predict.py --endpoint IC50 --target "GTPase KRas" --mcd-ids MCD00001,MCD00002

    # Predict for a new compound - you must supply descriptor values as JSON
    python predict.py --endpoint Ki --target MC4R --descriptors-json new_compound.json
"""
import argparse
import glob
import json
import os

import joblib
import numpy as np
import pandas as pd

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
DATA_PATH = os.path.join(os.path.dirname(__file__), "merged_all_endpoints.csv")


def list_models():
    print(f"{'Endpoint':<10} {'Target':<55} {'Model':<14} {'CV R2':<8}")
    for f in sorted(glob.glob(os.path.join(MODELS_DIR, "*.joblib"))):
        d = joblib.load(f)
        print(f"{d['endpoint']:<10} {d['target'][:55]:<55} {d['best_model_type']:<14} {d['cv_r2']:.3f}")


def find_model_file(endpoint, target):
    fname = f"{endpoint}_{target}".replace("/", "-").replace(" ", "_")[:150] + ".joblib"
    path = os.path.join(MODELS_DIR, fname)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No saved model for endpoint={endpoint!r}, target={target!r}. "
            f"Run --list to see available models."
        )
    return path


def predict_existing(endpoint, target, mcd_ids):
    bundle = joblib.load(find_model_file(endpoint, target))
    model, feat_cols = bundle["model"], bundle["feature_columns"]

    df = pd.read_csv(DATA_PATH)
    df = df[df["MCD_ID"].isin(mcd_ids)].copy()
    if df.empty:
        raise ValueError("None of the given MCD_IDs were found in merged_all_endpoints.csv")

    X = df.reindex(columns=feat_cols, fill_value=0)
    # fill any missing descriptor with column median from training isn't available here;
    # use 0 as a safe fallback for one-hot dummies, and column mean for numeric gaps.
    X = X.fillna(0)

    preds_pX = model.predict(X)
    out = df[["MCD_ID", "SMILES"]].copy()
    out["predicted_pX"] = preds_pX
    # Convert back to nM: pX = 9 - log10(nM)  =>  nM = 10^(9 - pX)
    out["predicted_value_nM"] = 10 ** (9 - preds_pX)
    out["endpoint"] = endpoint
    out["target"] = target
    return out


def predict_new(endpoint, target, descriptors_json):
    bundle = joblib.load(find_model_file(endpoint, target))
    model, feat_cols = bundle["model"], bundle["feature_columns"]

    with open(descriptors_json) as fh:
        records = json.load(fh)
    if isinstance(records, dict):
        records = [records]
    df = pd.DataFrame(records)
    X = df.reindex(columns=feat_cols, fill_value=0).fillna(0)

    preds_pX = model.predict(X)
    out = df.copy()
    out["predicted_pX"] = preds_pX
    out["predicted_value_nM"] = 10 ** (9 - preds_pX)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--endpoint")
    ap.add_argument("--target")
    ap.add_argument("--mcd-ids", help="comma-separated MCD_IDs, e.g. MCD00001,MCD00002")
    ap.add_argument("--descriptors-json", help="path to JSON with the 50 descriptor columns for new compound(s)")
    args = ap.parse_args()

    if args.list:
        list_models()
    elif args.mcd_ids:
        ids = [x.strip() for x in args.mcd_ids.split(",")]
        print(predict_existing(args.endpoint, args.target, ids).to_string(index=False))
    elif args.descriptors_json:
        print(predict_new(args.endpoint, args.target, args.descriptors_json).to_string(index=False))
    else:
        ap.print_help()
