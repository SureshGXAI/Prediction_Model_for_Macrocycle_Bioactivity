"""
Merge and clean the two raw MCD files into the dataset used for modeling.

Inputs
------
    All.csv                    50,654 compounds: MCD_ID, SMILES, M_type, and
                                50 precomputed macrocycle descriptors (MW,
                                LogP, PSA, ring/peripheral stats, etc.)
    Biological_Activities.csv  99,014 activity records: MCD_ID, Target,
                                A_type (IC50/EC50/Ki/Kd/Potency/Activity/DC50),
                                A_value (assumed nM), doi

Output
------
    merged_all_endpoints.csv   One row per (compound, target, endpoint)
                                measurement, joined with SMILES + all 50
                                descriptors. This is the file every
                                downstream script (pipeline.py, interpret.py,
                                shap_analysis.py, predict.py) reads.
    target_candidates.csv      For each endpoint type, every target with
                                >=30 compounds (the pool candidate
                                target-endpoint models are picked from).

What this script does, in order
--------------------------------
1. Load both CSVs, drop the stray empty "Unnamed" column in All.csv.
2. Clean A_type: strip whitespace (raw file has both "Ki" and "Ki "),
   coerce placeholder values ("-", "", "nan") to missing.
3. Coerce A_value to numeric; rows that fail (e.g. "??4.0") become missing.
4. Drop rows with missing A_type or A_value.
5. Keep only the 7 endpoint types we model: IC50, EC50, Ki, Kd, Potency,
   Activity, DC50.
6. Drop placeholder/non-target rows: Target in {"Unchecked", "NON-PROTEIN
   TARGET"} -- these are data-entry placeholders, not real targets.
7. Collapse duplicate measurements for the same (MCD_ID, Target, A_type) to
   their median -- the raw file has up to 48 replicate measurements for
   some compound/target/assay combinations.
8. Left-join onto All.csv on MCD_ID to attach SMILES + descriptors.
9. Write merged_all_endpoints.csv, and a per-endpoint target-count summary
   (target_candidates.csv) for targets with >=30 compounds, which is what
   pipeline.py uses to pick which target-endpoint models to train.

Usage
-----
    python process_and_merge_data.py \
        --all-csv All.csv \
        --bio-csv Biological_Activities.csv \
        --out-dir .
"""
import argparse
import os

import pandas as pd

ENDPOINTS = ["IC50", "EC50", "Ki", "Kd", "Potency", "Activity", "DC50"]
PLACEHOLDER_TARGETS = ["Unchecked", "NON-PROTEIN TARGET"]
MIN_COMPOUNDS_PER_TARGET = 30


def load_all(all_csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(all_csv_path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    return df


def clean_value(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return pd.NA


def load_and_clean_bio(bio_csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(bio_csv_path)

    # Raw file has inconsistent whitespace, e.g. "Ki" vs "Ki ", and "-" as
    # a placeholder for "no assay type recorded".
    df["A_type"] = df["A_type"].astype(str).str.strip()
    df.loc[df["A_type"].isin(["nan", "-", ""]), "A_type"] = pd.NA

    df["A_value"] = df["A_value"].apply(clean_value)

    before = len(df)
    df = df.dropna(subset=["A_type", "A_value"])
    print(f"Dropped {before - len(df)} rows with missing/unparseable A_type or A_value "
          f"({len(df)} remain)")

    df = df[df["A_type"].isin(ENDPOINTS)]
    print(f"After restricting to {ENDPOINTS}: {len(df)} rows")

    before = len(df)
    df = df[~df["Target"].isin(PLACEHOLDER_TARGETS)]
    print(f"Dropped {before - len(df)} rows with placeholder targets {PLACEHOLDER_TARGETS} "
          f"({len(df)} remain)")

    return df


def aggregate_duplicates(bio_clean: pd.DataFrame) -> pd.DataFrame:
    before = len(bio_clean)
    agg = (bio_clean.groupby(["MCD_ID", "Target", "A_type"], as_index=False)["A_value"]
           .median())
    print(f"Collapsed {before} raw measurements into {len(agg)} unique "
          f"(compound, target, endpoint) rows via median")
    return agg


def merge_with_descriptors(agg: pd.DataFrame, all_df: pd.DataFrame) -> pd.DataFrame:
    merged = agg.merge(all_df, on="MCD_ID", how="left")
    missing_smiles = merged["SMILES"].isna().sum()
    if missing_smiles:
        print(f"WARNING: {missing_smiles} rows have no matching SMILES/descriptors "
              f"(MCD_ID not found in All.csv) -- dropping them")
        merged = merged.dropna(subset=["SMILES"])
    return merged


def build_target_candidates(merged: pd.DataFrame, min_compounds=MIN_COMPOUNDS_PER_TARGET) -> pd.DataFrame:
    rows = []
    for ep in ENDPOINTS:
        counts = merged.loc[merged["A_type"] == ep, "Target"].value_counts()
        qualified = counts[counts >= min_compounds]
        for target, n in qualified.items():
            rows.append({"endpoint": ep, "target": target, "n": n})
    return pd.DataFrame(rows).sort_values(["endpoint", "n"], ascending=[True, False])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-csv", default="All.csv")
    ap.add_argument("--bio-csv", default="Biological_Activities.csv")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--min-compounds-per-target", type=int, default=MIN_COMPOUNDS_PER_TARGET)
    args = ap.parse_args()

    all_df = load_all(args.all_csv)
    print(f"Loaded All.csv: {all_df.shape[0]} compounds, {all_df.shape[1]} columns")

    bio_clean = load_and_clean_bio(args.bio_csv)
    agg = aggregate_duplicates(bio_clean)
    merged = merge_with_descriptors(agg, all_df)
    print(f"Final merged dataset: {merged.shape[0]} rows, "
          f"{merged['MCD_ID'].nunique()} unique compounds, "
          f"{merged['Target'].nunique()} unique targets")

    os.makedirs(args.out_dir, exist_ok=True)
    merged_path = os.path.join(args.out_dir, "merged_all_endpoints.csv")
    merged.to_csv(merged_path, index=False)
    print(f"Wrote {merged_path}")

    candidates = build_target_candidates(merged, args.min_compounds_per_target)
    candidates_path = os.path.join(args.out_dir, "target_candidates.csv")
    candidates.to_csv(candidates_path, index=False)
    print(f"Wrote {candidates_path} ({len(candidates)} target-endpoint candidates "
          f"with >={args.min_compounds_per_target} compounds)")

    print("\nCandidates per endpoint:")
    print(candidates.groupby("endpoint").size())


if __name__ == "__main__":
    main()
