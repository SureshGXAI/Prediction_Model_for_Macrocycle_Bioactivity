"""
MLflow pyfunc wrapper for a single (endpoint, target) macrocycle potency
model, e.g. "IC50 vs GTPase KRas".

Wraps a plain scikit-learn regressor (HistGradientBoostingRegressor /
RandomForestRegressor / Ridge) trained on the 50 macrocycle descriptors
from All.csv, and exposes it through the standard MLflow pyfunc interface
so it can be logged, registered, versioned, and served like any other
MLflow model.

Input contract
--------------
`predict()` expects a pandas DataFrame where each row is one compound,
with columns matching (a subset of) the 50 descriptor columns used in
training, e.g. MW, LogP, HBA, HBD, RotB, PSA, ... and optionally `M_type`
(macrocycle class: "Cyclic Peptide", "Macrolide", etc. -- one-hot encoded
internally). Any expected column that's missing is filled with 0 so the
model degrades gracefully rather than erroring on partial input, but
predictions will be less reliable the more columns are missing.

Output
------
A DataFrame with:
  - predicted_pX          : predicted pIC50 / pEC50 / pKi / pKd / pPotency
  - predicted_value_nM    : converted back to nM (10^(9 - pX))
  - endpoint, target      : which assay/target this model predicts

NOTE ON SCOPE: this model predicts from the 50 precomputed macrocycle
descriptors, not directly from SMILES. If you need SMILES -> descriptors,
generate them with RDKit (or whatever pipeline produced All.csv) before
calling predict(). See README_MLflow.md.
"""
import numpy as np
import pandas as pd
import mlflow.pyfunc


class MacrocyclePotencyModel(mlflow.pyfunc.PythonModel):
    def __init__(self, sk_model, feature_columns, endpoint, target, best_model_type, cv_r2):
        self.sk_model = sk_model
        self.feature_columns = feature_columns
        self.endpoint = endpoint
        self.target = target
        self.best_model_type = best_model_type
        self.cv_r2 = cv_r2

    def _build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df.copy()
        if "M_type" in X.columns:
            dummies = pd.get_dummies(X["M_type"], prefix="mtype")
            X = pd.concat([X.drop(columns=["M_type"]), dummies], axis=1)
        X = X.reindex(columns=self.feature_columns, fill_value=0)
        return X.apply(pd.to_numeric, errors="coerce").fillna(0)

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        X = self._build_features(model_input)
        pred_pX = self.sk_model.predict(X)
        return pd.DataFrame({
            "predicted_pX": pred_pX,
            "predicted_value_nM": 10 ** (9 - pred_pX),
            "endpoint": self.endpoint,
            "target": self.target,
        })
