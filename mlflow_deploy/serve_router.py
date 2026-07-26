"""
Serve all 50 registered models behind a single REST API.

Why this exists: `mlflow models serve` starts one server per model, which
is impractical for 50 targets (50 ports/processes). This is a thin FastAPI
router that lazily loads the right MLflow-registered model on request and
caches it in memory, so all 50 models are reachable through one process.

Run
---
    pip install -r requirements.txt fastapi uvicorn
    export MLFLOW_TRACKING_URI="file:./mlruns"   # match what register_models.py used
    python register_models.py                    # if not already run
    uvicorn serve_router:app --host 0.0.0.0 --port 8000

Endpoints
---------
    GET  /models
        -> list all registered (endpoint, target) pairs and their CV R2

    POST /predict
        body: {
          "endpoint": "IC50",
          "target": "GTPase KRas",
          "compounds": [ { "MW": 585.7, "LogP": 4.67, ... , "M_type": "Synthetic Macrocycle" } ]
        }
        -> predicted_pX / predicted_value_nM for each compound

Example
-------
    curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
      "endpoint": "IC50",
      "target": "GTPase KRas",
      "compounds": [{"MW": 585.7, "LogP": 4.67, "HBA": 8, "HBD": 3, "M_type": "Synthetic Macrocycle"}]
    }'
"""
import json
import os

import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Macrocycle Potency Model Router")

with open("registered_models.json") as f:
    REGISTRY = json.load(f)  # "{endpoint}::{target}" -> {registered_model_name, run_id, cv_r2}

_model_cache = {}


def get_model(endpoint: str, target: str):
    key = f"{endpoint}::{target}"
    if key not in REGISTRY:
        raise HTTPException(404, f"No model for endpoint={endpoint!r} target={target!r}. See GET /models.")
    if key not in _model_cache:
        name = REGISTRY[key]["registered_model_name"]
        _model_cache[key] = mlflow.pyfunc.load_model(f"models:/{name}/latest")
    return _model_cache[key]


class PredictRequest(BaseModel):
    endpoint: str
    target: str
    compounds: list[dict]


@app.get("/models")
def list_models():
    return [
        {"endpoint": k.split("::")[0], "target": k.split("::")[1], **v}
        for k, v in REGISTRY.items()
    ]


@app.post("/predict")
def predict(req: PredictRequest):
    model = get_model(req.endpoint, req.target)
    df = pd.DataFrame(req.compounds)
    result = model.predict(df)
    return result.to_dict(orient="records")


@app.get("/health")
def health():
    return {"status": "ok", "n_models_registered": len(REGISTRY), "n_models_loaded": len(_model_cache)}
