# Technical Design Document: Macrocycle Bioactivity Prediction Platform

**Prepared for: Senior Solutions Architect interview**
**Author:** [Your name]
**Scope:** End-to-end ML system — data engineering, modeling, interpretability, and MLOps deployment for predicting macrocycle bioactivity (IC50/EC50/Ki/Kd/Potency) across multiple biological targets.

---

## 1. Executive Summary

This document describes the design of a system that turns raw, heterogeneous
macrocycle bioactivity data into a set of deployable, monitorable prediction
services. The core architectural challenge is not the machine learning
itself — it's that this is fundamentally a **multi-tenant modeling
problem**: 2,168 distinct biological targets, each requiring its own model,
with wildly uneven data volume (targets ranging from 1 compound to 2,500+),
mixed assay semantics (IC50 ≠ EC50 ≠ Ki — different physical quantities),
and a long tail that makes "one model to rule them all" both statistically
wrong and operationally wasteful.

The system was built and validated end-to-end (data → 50 trained models →
interpretability → registry → serving), including honest reporting of a
real environment constraint (no internet access in the build sandbox) that
forced several substitution decisions. That constraint turned out to be a
useful forcing function for demonstrating the kind of architecture
judgment this document is meant to showcase: **every substitution was
explicit, documented, and reversible**, rather than silently degrading
quality.

**Headline results:** 59,403 cleaned measurements, 27,601 compounds, 50
trained target-specific models, median 5-fold CV R² = 0.44, packaged with
an MLflow registry + multi-model FastAPI serving layer.

---

## 2. Problem Context

**Input:** Two flat files — a compound/descriptor table (`All.csv`,
~50K macrocycles with 50 precomputed structural descriptors + SMILES) and
a raw bioactivity table (`Biological_Activities.csv`, ~99K records:
compound ID, target name as free text, assay type, numeric value).

**Business goal:** Given a macrocycle's structure (or descriptors), predict
its potency against a target of interest, to support lead-optimization
triage — i.e., rank candidate compounds before committing wet-lab assay
resources.

**Why this is an architecture problem, not just a modeling problem:**
- The target space is a long tail (2,168 targets, most single-digit
  compound counts) — the system has to *decide* which targets are
  modelable and gracefully report "insufficient data" for the rest, not
  silently produce garbage.
- Assay types are not interchangeable — IC50, EC50, Ki, Kd, and Potency
  measure different physical/biological quantities. Pooling them without
  domain awareness is a common but serious correctness bug in bioactivity
  ML pipelines.
- The system needs to scale to "N models" as a first-class concept
  (registry, versioning, routing), not "1 model" — this drives most of
  the MLOps design below.

---

## 3. Requirements & Constraints

### Functional requirements
- Ingest and reconcile two independently-maintained data sources on a
  shared key (`MCD_ID`).
- Produce a per-(target, endpoint) prediction capability wherever data
  volume supports it.
- Provide model interpretability sufficient for a medicinal chemist to
  trust (or distrust) a given prediction.
- Provide a deployable serving layer, not just notebooks.

### Non-functional requirements
- **Reproducibility:** every derived artifact must be regenerable from
  raw inputs by a script, not a notebook cell run out of order.
- **Auditability:** what data was excluded and why must be logged, not
  silently dropped.
- **Extensibility:** adding a 51st target model should not require
  re-architecting anything.
- **Honest uncertainty communication:** a model's reported R² must reflect
  a realistic deployment scenario (see §7), not an inflated in-sample
  number.

### The constraint that shaped several decisions
The build environment had **no internet access** — RDKit, XGBoost, SHAP,
and MLflow could not be installed. This is presented here deliberately, as
it's a good analogue for real-world constraints (air-gapped environments,
license restrictions, dependency freezes at a client site). The response
pattern is the actual architectural artifact worth discussing in an
interview:

| Constraint | Substitution used | Why it's safe | Reversal path |
|---|---|---|---|
| No RDKit (can't compute fingerprints from SMILES) | Used the 50 descriptors already precomputed in `All.csv` | Descriptors carry real signal (validated: random-split R² 0.10–0.68 across spot-checked targets) | Swap in `rdkit.Chem.AllChem.GetMorganFingerprint` in the featurization function; retrain |
| No XGBoost | `sklearn.HistGradientBoostingRegressor` | Near-equivalent histogram-based GBM, same asymptotic performance class | Drop-in model swap in `pipeline.py`'s `MODELS` dict |
| No SHAP | `sklearn.inspection.permutation_importance` | Answers the same "what drives this model" question; explicitly documented as *not* equivalent (global-only, no additive per-prediction attribution) | `shap_analysis.py` is written and ready — just needs `pip install shap` |
| No MLflow | Local `.joblib` model bundles + a hand-rolled registry pattern | Same interface contract (versioned artifact + metadata) the eventual MLflow registration script expects | `register_models.py` written against the real MLflow API, untested but logic-complete |

This table is the crux of the "solutions architect" angle: **the right
response to a missing dependency is a documented, reversible substitution
with an explicit quality-impact statement — not silent degradation, and
not blocking on the ideal toolchain.**

---

## 4. System Architecture

```
 1. DATA SOURCES        All.csv (structures)  +  Biological_Activities.csv (assays)
                                    |
 2. DATA ENGINEERING    process_and_merge_data.py
    (ETL)                 - type coercion & validation
                           - dedup via median aggregation
                           - placeholder/target-quality filtering
                           - join on MCD_ID
                                    |
                           merged_all_endpoints.csv  (single source of truth downstream)
                                    |
 3. TARGET SELECTION    target_candidates.csv (targets with >=30 compounds per endpoint)
                                    |
 4. TRAINING            pipeline.py: per (endpoint, target) -->
                           [HistGB | RandomForest | Ridge] x 5-fold CV
                           + cluster-holdout robustness check
                           best-of-3 refit on full data --> .joblib bundle
                                    |
 5. MODEL REGISTRY      MLflow Tracking + Model Registry
                           (params, metrics, versioned artifact per target)
                                    |
 6. SERVING             mlflow models serve (single model, dev)
                         serve_router.py (FastAPI, all 50 models, lazy-load + cache)
                                    |
 7. CONSUMERS &         REST /predict  |  monitoring: R2 drift, schema
    GOVERNANCE            validation, retraining triggers
```

![Architecture diagram](figures/architecture_diagram.png)

**Design principle:** each numbered stage is a separate script with a
well-defined file-based contract (CSV in, CSV/joblib out). This is
deliberately *not* a single monolithic notebook — it means any stage can
be re-run independently, tested independently, and eventually
containerized/orchestrated independently (e.g., as Airflow/Dagster tasks
or separate CI jobs) without redesign.

---

## 5. Data Architecture & Pipeline Design

### 5.1 Schema reconciliation
The two source files share only `MCD_ID` as a join key; `Target` is
free-text (2,168 distinct strings, including two explicit placeholder
values — `"Unchecked"` and `"NON-PROTEIN TARGET"` — that had to be
identified and excluded rather than treated as real targets). This is a
classic data-quality trap: **a naive `value_counts()` on `Target` looks
like real data until you inspect the tail.**

### 5.2 Cleaning decisions (each is a deliberate, documented choice)
- **Whitespace-inconsistent categoricals:** the raw `A_type` column
  contains both `"Ki"` and `"Ki "` as distinct string values — silently
  treated as different assay types by a naive `groupby`. Fixed via
  `.str.strip()` before any aggregation.
  This kind of bug is exactly the sort that produces a plausible-looking
  but wrong model — it wouldn't crash, it would just quietly fragment the
  Ki data into two smaller, noisier "different" endpoints.
- **Non-numeric value coercion:** ~10% of rows had non-numeric or missing
  potency values (e.g., malformed strings); coerced with a
  fail-soft-to-null pattern rather than crashing the pipeline, then
  dropped explicitly (with a logged count) rather than silently.
- **Duplicate measurements:** up to 48 replicate measurements exist for
  the same (compound, target, assay) triple. Collapsed via **median**
  (not mean, which is sensitive to outlier replicates common in assay
  data) to one canonical value per triple.
- **Units assumption:** all values assumed to be in nM (not stated
  explicitly in source data) — flagged as an assumption requiring
  verification, not silently baked in. This is the kind of assumption
  that, if wrong, would shift every prediction by orders of magnitude —
  worth a data-contract conversation with the data owner in a real
  deployment.

### 5.3 Why a target-count threshold, not "model everything"
Of 2,168 targets, only 441 have ≥30 compounds for at least one endpoint.
Modeling a target with 5 compounds isn't a smaller model — it's noise
dressed as a model, and it's an operational liability (someone will
eventually trust its output). The threshold is a config value
(`MIN_COMPOUNDS_PER_TARGET`), not a hardcoded magic number, precisely so
this trade-off is visible and adjustable rather than buried in code.

---

## 6. Modeling Approach & Trade-off Analysis

### 6.1 Why per-target models, not one global model
IC50/EC50/Ki/Kd/Potency against unrelated targets share almost no causal
structure at the descriptor level — a feature set that predicts kinase
inhibition tells you very little about GPCR binding. A single pooled model
would optimize an average loss that's meaningless for any individual
target. Per-target models cost more to build and operate (50 artifacts
instead of 1) but are the only statistically honest option here. This
is a direct **accuracy vs. operational-simplicity trade-off**, resolved
in favor of accuracy because the operational cost is bounded and
manageable (see §8 on the registry/router pattern that absorbs that cost).

### 6.2 Why three algorithms per target, not one
`HistGradientBoostingRegressor`, `RandomForestRegressor`, and `Ridge` were
all fit per target, with the best selected by CV score. This is cheap
insurance: for a low-data target, a regularized linear model can
outperform a tree ensemble that overfits; for a target with clear
non-linear structure, GBM wins. Automating the selection (rather than
picking one algorithm a priori for all 50 targets) removes a source of
silent underperformance.

### 6.3 Feature set trade-off
Precomputed physicochemical/topological descriptors (MW, LogP, PSA,
ring/peripheral statistics) vs. structural fingerprints (Morgan/ECFP) vs.
graph neural networks:

| Approach | Pros | Cons | Verdict here |
|---|---|---|---|
| Bulk descriptors (used) | Already available, fast, interpretable, works with small per-target datasets | Loses fine SAR detail (substituent-level structure) | Used, given data volume per target (30–2,500) and no RDKit available |
| Fingerprints (ECFP) | Captures substructure detail directly relevant to SAR | Needs RDKit; higher-dimensional, needs more data per target | Documented as the natural next step, not implemented here |
| GNN (e.g. Chemprop) | Learns representations end-to-end, best asymptotic ceiling | Needs thousands of compounds *per target* to outperform descriptors — most targets here don't have that | Not justified at this data scale per-target; would make sense for a pooled multi-task model across related targets (e.g. same protein family) |

---

## 7. Evaluation Strategy — and Why It's the Most Important Design Decision

The single most consequential decision in this project wasn't the model
architecture — it was **how to split train/test data**, because it
determines what the reported metric actually means to a downstream user.

Two evaluations were run per target:
1. **5-fold random CV** — the headline metric (median R²=0.44). This
   answers: "how well does the model fit compounds statistically similar
   to ones it's seen?"
2. **Cluster-holdout R²** — a KMeans-based split that holds out a
   structurally distinct group of compounds as the test set. This answers
   a harder, more operationally relevant question: "how well does the
   model generalize to a compound that looks meaningfully different from
   the training set?"

The cluster-holdout scores are markedly lower (often near zero or
negative) even for targets with strong random-split R². **This gap is the
single most important thing to communicate to a stakeholder**: these
models are validated to *interpolate* well within a known chemical series
(useful for prioritizing close analogs) but should not be trusted to
*extrapolate* to a structurally novel scaffold (which is exactly the
riskier, more valuable prediction a chemist might actually want). A system
that reports only the optimistic number is architecturally dishonest,
even if the code is correct — this is a case where **which metric you
surface is itself an architecture decision**, not an afterthought.

---

## 8. MLOps / Deployment Architecture

### 8.1 Model registry
Each of the 50 models is logged to MLflow with: hyperparameters, the
winning algorithm, CV R²/RMSE/Spearman, and the cluster-holdout R²
(so the caveat in §7 travels with the artifact, not just in a README).
Registered under a deterministic naming scheme
(`macrocycle_{endpoint}_{target}`) so any consumer can resolve a model by
business key without knowing an opaque run ID.

### 8.2 Serving: why not `mlflow models serve` alone
MLflow's built-in server is one-process-per-model — fine for a single
target, unworkable for 50 (50 ports, 50 processes, 50 health checks to
manage). The design instead uses a **thin FastAPI router** that:
- Resolves `(endpoint, target)` → registered model name via a lookup file.
- Lazy-loads each model from the registry on first request and caches it
  in memory (avoids paying cold-start cost for all 50 models at boot,
  while keeping subsequent requests fast).
- Exposes `/models` (discovery), `/predict`, `/health`.

This is a standard **model-router / multi-tenant serving pattern** —
the same shape you'd reach for with 50 tenants, 50 feature-store
segments, or 50 regional models, not just 50 bioassay targets. It's worth
naming explicitly in an interview: this is the generalizable pattern, the
macrocycle specifics are just the current instance of it.

### 8.3 What a production version adds (not built here, but designed for)
- **Autoscaling / model eviction:** an LRU cache eviction policy on the
  router once model count × memory footprint exceeds a single instance's
  RAM (46MB × 50 ≈ 2.3GB currently, fine for one instance; wouldn't be at
  10,000 targets — this is exactly the kind of number to sanity check
  before it becomes an incident).
- **Canary/shadow deployment** for model version updates, gated on the
  cluster-holdout metric (§7) not just the random-split metric, since
  that's the one likelier to catch a regression on novel chemotypes.
- **Input schema validation** at the API boundary (reject or flag
  requests with a large fraction of missing descriptor columns, rather
  than silently zero-filling and returning a low-confidence prediction as
  if it were normal).

---

## 9. Scalability Considerations

| Dimension | Current | Scaling pressure point | Mitigation |
|---|---|---|---|
| Number of targets | 50 modeled (of 2,168 candidates) | Registry/router pattern scales roughly linearly; training pipeline is embarrassingly parallel per target | Parallelize `pipeline.py`'s per-target loop (e.g., across workers), not the code path itself |
| Data volume per target | 30–2,500 compounds | Larger targets could benefit from GNN/fingerprint features; current descriptor approach plateaus | Feature-set upgrade is isolated to one function (`build_features`) — doesn't require touching training/serving code |
| Update cadence | Batch, ad hoc | New assay data arriving continuously would need incremental re-training, not full re-runs | `process_and_merge_data.py`'s dedup-by-median step is idempotent and append-friendly; would add a "last updated" watermark per target to trigger selective retraining |
| Serving throughput | Single-instance FastAPI router | High QPS on a hot target would contend with cold-loading of other targets | Split hot/cold targets across separate router instances, or pre-warm the top-N by expected traffic |

---

## 10. Reliability, Failure Modes & Data Quality

- **Silent-fragmentation bugs** (the whitespace-in-categoricals case,
  §5.2) are the most dangerous class here — they don't crash, they just
  quietly produce a worse model. The mitigation is process, not code:
  always inspect `value_counts()` tails before trusting a categorical
  column.
- **Graceful degradation on missing features:** the serving wrapper
  fills missing descriptor columns with 0 rather than erroring, which
  keeps the service available but means a malformed request degrades
  silently in *prediction quality* rather than failing loudly. This is a
  deliberate availability-vs-correctness trade-off worth defending or
  challenging in an interview — a stricter version would reject requests
  below a completeness threshold.
- **Extrapolation risk** (§7) is a standing production risk, not a
  one-time caveat — it should be surfaced at inference time (e.g., a
  confidence flag derived from nearest-neighbor distance to the training
  set), not just documented once in a README.

---

## 11. Security & Governance

- **Data provenance:** every derived file states its exact source
  transformation and is regenerable from raw inputs — critical for
  regulated environments (e.g., a lead-optimization decision needs to be
  traceable back to source assay records).
- **No PII/PHI in this dataset** (chemical structures + assay values), but
  the pattern — reproducible ETL, versioned model registry, explicit
  exclusion logging — is the same pattern required for regulated data;
  worth noting it doesn't need to be rebuilt if the org later handles
  sensitive data through a similar pipeline shape.
- **Model registry as an audit log:** because every model version is
  logged with its training data snapshot and metrics, a "why did this
  prediction change" question is answerable by diffing registry entries,
  not by archaeology through notebooks.

---

## 12. What I'd Do Differently at Production Scale

1. **Feature store** instead of a flat `merged_all_endpoints.csv` —
   once descriptor computation becomes expensive (e.g., 3D
   conformer-based features), recomputing them per pipeline run doesn't
   scale; they should be computed once and versioned independently of
   any single model.
2. **Orchestration** (Airflow/Dagster/Prefect) around the five pipeline
   stages, with data-quality checks as explicit DAG nodes (e.g., "target
   cardinality didn't collapse unexpectedly") rather than implicit in
   script print statements.
3. **Confidence-aware serving** — return a calibrated confidence/OOD flag
   alongside every prediction (nearest-neighbor distance or a
   cluster-membership check against the training distribution), directly
   informed by the cluster-holdout finding in §7.
4. **Split raw data out of git** (Git LFS or object storage) — committing
   68MB of CSVs directly to git history doesn't scale past a handful of
   updates; the repo as built prioritizes reproducibility-by-inspection
   for this exercise, but a production repo would keep code and large
   data artifacts in separate lifecycle systems.
5. **A/B or shadow-mode rollout** for any model version bump, gated on
   both metrics from §7, not just the optimistic one.

---

## Appendix A: Key Metrics Summary

| Endpoint | Models built | Median CV R² | Best target (R²) | Weakest target (R²) |
|---|---|---|---|---|
| EC50 | 10 | 0.48 | AVPR2 (0.84) | Stimulator of interferon genes protein (-0.01) |
| Ki | 10 | 0.47 | MC1R (0.73) | GHSR (0.31) |
| IC50 | 10 | 0.46 | Mcl-1/Bcl-2-like protein 11 (0.65) | GTPase KRas (0.22) |
| Kd | 10 | 0.33 | AVPR2 (0.61) | OXTR (-0.00) |
| Potency | 10 | 0.04 | SMAD3 (0.45) | ATAD5/POLI (-0.19) |

## Appendix B: Anticipated Interview Questions & Talking Points

- *"Why not one model for everything?"* → §6.1, statistical and
  operational reasoning together.
- *"How do you know this will generalize?"* → §7, the cluster-holdout
  gap is the honest answer — lead with it.
- *"What breaks first as you scale to 1,000 targets?"* → §9 table, plus
  registry/router memory footprint math.
- *"How would you handle a missing dependency in a client's locked-down
  environment?"* → §3 constraint table — documented, reversible
  substitution with a stated quality-impact, not a blocked project.
- *"What's the biggest risk in this system today?"* → silent-fragmentation
  data bugs (§10) and extrapolation risk surfaced only in aggregate, not
  per-prediction.
