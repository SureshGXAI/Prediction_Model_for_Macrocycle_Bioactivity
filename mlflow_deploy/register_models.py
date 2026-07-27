"""
Register all 50 macrocycle potency models into MLflow.

Run this from the mlflow_deploy/ directory, with the sibling `models/`
folder (the 50 .joblib bundles) and `model_results_final.csv` /
`merged_all_endpoints.csv` copied alongside it (they're all in the same
zip you downloaded).

Usage
-----
    pip install -r requirements.txt
    export MLFLOW_TRACKING_URI="file:./mlruns"   # or a real tracking server URI
    python register_models.py

For each of the 50 models this will:
  1. Start an MLflow run
  2. Log params (endpoint, target, algorithm, n_compounds)
  3. Log metrics (5-fold CV R2/RMSE/Spearman, cluster-holdout R2)
  4. Log the model as a pyfunc model (via MacrocyclePotencyModel) with an
     inferred signature and a real input example
  5. Register it in the Model Registry as
     "macrocycle_{endpoint}_{target}" (sanitized)

At the end it writes `registered_models.json` mapping each
(endpoint, target) to its registered model name + version + run_id, so you
can look up exactly what to load later.
"""
import json
import os
import re

import joblib
import pandas as pd
import mlflow
from mlflow.models.signature import infer_signature

from wrapper import MacrocyclePotencyModel

MODELS_DIR = "../models"
RESULTS_CSV = "../models/model_results_final.csv"
DATA_CSV = "../models/merged_all_endpoints.csv"
EXPERIMENT_NAME = "macrocycle_potency_models"

DESC_COLS_EXCLUDE = {"MCD_ID", "Target", "A_type", "A_value", "M_type",
                     "SMILES", "InChI Key", "Molecular Formula", "Max_Phase"}


def sanitize(name: str) -> str:
    """MLflow registered model names must be simple identifiers."""
    name = re.sub(r"[^A-Za-z0-9_]+", "_", name)
    return re.sub(r"_+", "_", name).strip("_")[:120]


def main():
    mlflow.set_experiment(EXPERIMENT_NAME)

    res = pd.read_csv(RESULTS_CSV)
    merged = pd.read_csv(DATA_CSV)
    raw_desc_cols = [c for c in merged.columns if c not in DESC_COLS_EXCLUDE]

    registry = {}

    for _, row in res.iterrows():
        ep, targ = row["endpoint"], row["target"]
        fname = f"models-{ep}_{targ}".replace("/", "-").replace(" ", "_")[:150] + ".joblib"
        bundle = joblib.load(os.path.join(MODELS_DIR, fname))

        wrapper = MacrocyclePotencyModel(
            sk_model=bundle["model"],
            feature_columns=bundle["feature_columns"],
            endpoint=bundle["endpoint"],
            target=bundle["target"],
            best_model_type=bundle["best_model_type"],
            cv_r2=float(bundle["cv_r2"]),
        )

        # Build a real, small input example (raw descriptor columns + M_type)
        # from the source data so MLflow can infer an accurate signature.
        sample = merged[(merged["A_type"] == ep) & (merged["Target"] == targ)]
        example_input = sample[raw_desc_cols + ["M_type"]].head(3).reset_index(drop=True)
        example_output = wrapper.predict(None, example_input)
        signature = infer_signature(example_input, example_output)

        registered_name = f"macrocycle_{sanitize(ep)}_{sanitize(targ)}"

        with mlflow.start_run(run_name=registered_name) as run:
            mlflow.log_params({
                "endpoint": ep,
                "target": targ,
                "algorithm": bundle["best_model_type"],
                "n_compounds": int(row["n"]),
            })
            mlflow.log_metrics({
                "cv_r2": float(row["best_CV_R2"]),
                "cv_rmse": float(row.get(f"{bundle['best_model_type']}_CV_RMSE", float("nan"))),
                "cv_spearman": float(row.get(f"{bundle['best_model_type']}_CV_Spearman", float("nan"))),
                "cluster_holdout_r2": float(row["cluster_holdout_R2"]),
            })
            mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=wrapper,
                signature=signature,
                input_example=example_input,
                registered_model_name=registered_name,
                pip_requirements="requirements.txt",
            )
            registry[f"{ep}::{targ}"] = {
                "registered_model_name": registered_name,
                "run_id": run.info.run_id,
                "cv_r2": float(row["best_CV_R2"]),
            }
            print(f"Registered {registered_name}  (run_id={run.info.run_id}, CV R2={row['best_CV_R2']:.3f})")

    with open("registered_models.json", "w") as f:
        json.dump(registry, f, indent=2)
    print(f"\nDone. {len(registry)} models registered. See registered_models.json for the full mapping.")
    print("Launch the UI with:  mlflow ui --backend-store-uri $MLFLOW_TRACKING_URI")


if __name__ == "__main__":
    main()
