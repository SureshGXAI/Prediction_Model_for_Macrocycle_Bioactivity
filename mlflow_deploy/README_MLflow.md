# Deploying the macrocycle potency models with MLflow

**This sandbox has no internet access, so `mlflow` couldn't be installed or
run here** — everything below is written against the current MLflow pyfunc
API and is ready to run, but hasn't been executed in this environment.
Run it wherever you have MLflow installed (locally, on a server, in CI).

## 1. Setup

```bash
cd mlflow_deploy/
pip install -r requirements.txt

# Local file-based tracking store (simplest option):
export MLFLOW_TRACKING_URI="file:./mlruns"
# Note: recent MLflow versions support the Model Registry on a local file
# store. If `register_models.py` errors on registration with your MLflow
# version, switch to a database-backed store instead:
#   export MLFLOW_TRACKING_URI="sqlite:///mlflow.db"

# OR point at a real tracking server / Databricks / managed MLflow:
# export MLFLOW_TRACKING_URI="http://your-mlflow-server:5000"
```

Make sure `models/` (the 50 `.joblib` files), `model_results_final.csv`,
and `merged_all_endpoints.csv` are in this same directory (they ship
together in the zip you downloaded).

## 2. Register all 50 models

```bash
python register_models.py
```

This logs each model as an MLflow run (params: endpoint/target/algorithm;
metrics: CV R²/RMSE/Spearman + the cluster-holdout R²) and registers it in
the Model Registry as `macrocycle_{endpoint}_{target}`, e.g.
`macrocycle_IC50_GTPase_KRas`. A `registered_models.json` file is written
mapping every (endpoint, target) pair to its registered name — keep this,
`serve_router.py` depends on it.

View everything in the UI:

```bash
mlflow ui --backend-store-uri $MLFLOW_TRACKING_URI
```

## 3. Serving — two options

**Option A: MLflow's built-in server (one model at a time)**

Good for testing a single target:

```bash
mlflow models serve -m "models:/macrocycle_IC50_GTPase_KRas/latest" -p 5000 --no-conda
curl -X POST localhost:5000/invocations -H "Content-Type: application/json" \
  -d '{"dataframe_records": [{"MW": 717.9, "LogP": 3.1, "HBA": 9, "HBD": 4, "M_type": "Cyclic Peptide"}]}'
```

**Option B: `serve_router.py` (all 50 models, one process)** — recommended,
since running 50 separate `mlflow models serve` processes/ports isn't
practical:

```bash
pip install fastapi uvicorn
uvicorn serve_router:app --host 0.0.0.0 --port 8000

# list what's available
curl localhost:8000/models

# predict
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "endpoint": "IC50",
  "target": "GTPase KRas",
  "compounds": [{"MW": 717.9, "LogP": 3.1, "HBA": 9, "HBD": 4, "M_type": "Cyclic Peptide"}]
}'
```

It lazy-loads and caches each model on first request, from the Model
Registry (`models:/{name}/latest`), so cold-start is per-target, not
per-request.

## 4. Docker (optional)

Once registered, build a servable image for a single model with MLflow's
own builder:

```bash
mlflow models build-docker -m "models:/macrocycle_IC50_GTPase_KRas/latest" -n macrocycle-kras-ic50
docker run -p 5001:8080 macrocycle-kras-ic50
```

For all 50 models behind one container, containerize `serve_router.py`
instead (standard FastAPI + uvicorn Dockerfile), mounting/copying
`mlruns/`, `registered_models.json`, and setting `MLFLOW_TRACKING_URI`
inside the image.

## Important input-data caveat (carried over from training)

These models take the **50 precomputed macrocycle descriptors** (MW, LogP,
PSA, ring/peripheral statistics, etc. — the same columns as in `All.csv`)
plus `M_type`, not raw SMILES. If your production input is a SMILES string,
you need a descriptor-generation step (RDKit or equivalent) upstream of
these models — see the main `README.md` for details. Missing descriptor
columns are filled with 0 rather than erroring, so malformed input won't
crash the service, but predictions will silently degrade — validate your
input schema before trusting output at scale.

## Model quality reminder

Reported CV R² ranges from ~0.0 (Potency endpoints, several targets) to
~0.8 (best EC50/Ki targets); see `model_results_final.csv` for the number
before trusting any specific target's predictions in a real workflow, and
note the `cluster_holdout_R2` column — these models are validated to
interpolate well within known chemical series, not to extrapolate to
structurally novel scaffolds.
