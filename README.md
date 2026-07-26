# Macrocycle Bioactivity Prediction Models

Per-target QSAR models predicting IC50 / EC50 / Ki / Kd / Potency for
macrocycles, built from a merged macrocycle structure + bioactivity
dataset (MCD).

![Graphical abstract](figures/TOC_graphic.png)

## Summary

- **59,403** compound-target-endpoint measurements, **27,601** unique
  macrocycles, **2,168** unique targets, merged from `data/All.csv`
  (structures + 50 macrocycle descriptors) and
  `data/Biological_Activities.csv` (raw activity records).
- **50 trained models**, one per (endpoint, target) pair, covering the
  10 best-powered targets each for IC50, EC50, Ki, Kd, and Potency.
- Median 5-fold CV R² across all 50 models: **0.44** (best: AVPR2 EC50
  R²=0.84; weakest endpoint overall: Potency, median R²≈0.04 — see caveats
  below).
- Feature interpretation via permutation importance (all 50 models) and a
  ready-to-run true-SHAP script for when you have internet access.
- Deployable via a provided MLflow registration + serving package.

## Repo structure

```
data/                        raw + merged datasets
  All.csv                      raw: 50,654 compounds, SMILES + 50 descriptors
  Biological_Activities.csv    raw: 99,014 activity records
  merged_all_endpoints.csv     cleaned, merged, deduplicated (output of src/process_and_merge_data.py)
  target_candidates.csv        targets with >=30 compounds per endpoint

src/                          all pipeline code
  process_and_merge_data.py    Step 1: raw CSVs -> merged_all_endpoints.csv
  pipeline.py                  Step 2: train the 50 target models (5-fold CV)
  interpret.py                 Step 3a: permutation importance for all 50 models
  shap_analysis.py             Step 3b: TRUE SHAP analysis (needs `pip install shap`)
  make_figures.py              Step 4: leaderboard / importance / predicted-vs-actual plots
  make_toc_graphic.py          generates figures/TOC_graphic.png
  predict.py                   CLI to score compounds already in the dataset

models/                       50 trained model bundles (.joblib)
results/                      model_results_final.csv, feature_importance_all_models.csv
figures/                      leaderboard, feature importance, predicted-vs-actual, TOC graphic
shap_figures/                 populated by src/shap_analysis.py (empty until you run it)
mlflow_deploy/                MLflow registration + FastAPI multi-model serving
requirements.txt
```

## Quickstart

```bash
git clone <this-repo-url>
cd mcd-macrocycle-models
pip install -r requirements.txt

# (optional) re-run the full pipeline from scratch:
python src/process_and_merge_data.py --all-csv data/All.csv --bio-csv data/Biological_Activities.csv --out-dir data/
python src/pipeline.py
python src/interpret.py
python src/make_figures.py

# score compounds already in the dataset:
python src/predict.py --list
python src/predict.py --endpoint IC50 --target "GTPase KRas" --mcd-ids MCD20689,MCD20700
```

The `models/`, `results/`, and `figures/` directories already contain the
outputs of a full pipeline run, so you don't need to retrain anything to
use or inspect the results — the commands above are for reproducing or
extending them.

## Methodology

- Values converted to **pX = 9 − log10(value in nM)** (pIC50, pKi, etc.),
  the standard QSAR scale — this assumes reported values are in nM; verify
  against your source if that matters for your use case.
- Duplicate measurements for the same compound/target/endpoint collapsed
  to their **median**.
- Features: the 50 precomputed macrocycle descriptors in `All.csv` (MW,
  LogP, PSA, ring/peripheral/substituent statistics, gap-size features)
  plus one-hot encoded macrocycle type.
- Three algorithms tried per target (scikit-learn `HistGradientBoostingRegressor`,
  `RandomForestRegressor`, `Ridge`); best of the three by 5-fold CV R² is
  kept and refit on all data for the saved model.
- A secondary **cluster-holdout R²** (in `results/model_results_final.csv`)
  evaluates each model on a structurally distinct cluster of compounds —
  a proxy for "new chemical series." These scores are much lower (often
  negative), meaning **these models interpolate well within a known
  chemical series but should not be trusted to extrapolate to a novel
  scaffold**. Flag predictions on structurally unusual compounds as low
  confidence.

## Environment constraint this repo was built under

The sandbox used to build these models had **no internet access**, so
RDKit, XGBoost, SHAP, and MLflow could not be installed there. Concretely:

- Models use the *precomputed* descriptors already in `All.csv` rather
  than fingerprints computed fresh from SMILES (scikit-learn
  `HistGradientBoostingRegressor` was used in place of XGBoost).
- **New, external SMILES cannot be scored by `predict.py` directly** — you
  need to regenerate the same 50 descriptor columns (via RDKit or
  whatever pipeline produced `All.csv`) for any brand-new compound first.
- `src/interpret.py` (permutation importance) was used in place of real
  SHAP. `src/shap_analysis.py` contains genuine SHAP code
  (`TreeExplainer`/`LinearExplainer`) ready to run once you `pip install
  shap` — the saved `.joblib` models are plain scikit-learn objects, fully
  compatible.
- `mlflow_deploy/` is untested in this sandbox for the same reason — see
  `mlflow_deploy/README_MLflow.md` for setup instructions.

## License

MIT — see `LICENSE`.
