#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import argparse
import os
import numpy as np
import pandas as pd


# Columns that are identifiers or labels, never clinical predictors
NON_FEATURE_COLUMNS = {
    "patient",                     # 12-char patient id, redundant once sample is the index
    "sample",                      # becomes the index, not a feature column
    "paper_BRCA_Subtype_PAM50",    # the prediction label, must not leak into features
}


def load_clinical(path):
    df = pd.read_csv(path)
    missing = {"sample"} - set(df.columns)
    if missing:
        raise ValueError(f"Required column(s) missing from clinical file: {missing}")
    df["sample"] = df["sample"].astype(str).str.strip()
    return df


def drop_constant_columns(df, feature_cols):
    """Drop any feature column that has only one unique non-null value."""
    kept = []
    for c in feature_cols:
        nunique = df[c].dropna().nunique()
        if nunique <= 1:
            print(f"[drop] '{c}' is constant (or empty) across all patients, removing.")
        else:
            kept.append(c)
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clinical", required=True, help="Path to clinical metadata CSV.")
    ap.add_argument("--outdir", default="prepped")
    ap.add_argument("--tumor-only", action="store_true",
                    help="Keep only sample_type == 'Primary Tumor' (matches the COE cohort).")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    df = load_clinical(args.clinical)
    print(f"Loaded {df.shape[0]} rows from {args.clinical}, columns: {list(df.columns)}")

    if args.tumor_only and "sample_type" in df.columns:
        before = len(df)
        df = df[df["sample_type"] == "Primary Tumor"].copy()
        print(f"[filter] --tumor-only: kept {len(df)} of {before} rows "
              f"(Primary Tumor only, matching the COE cohort).")

    # split off the label before anything else touches the feature set
    if "paper_BRCA_Subtype_PAM50" in df.columns:
        labels = df[["sample", "paper_BRCA_Subtype_PAM50"]].copy()
        labels.to_csv(os.path.join(args.outdir, "cli_labels.csv"), index=False)
        print(f"[labels] wrote cli_labels.csv ({labels['paper_BRCA_Subtype_PAM50'].notna().sum()} "
              f"of {len(labels)} patients have a usable label).")

    # build the feature set: everything except identifiers and the label
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLUMNS]
    print(f"Candidate feature columns: {feature_cols}")

    feature_cols = drop_constant_columns(df, feature_cols)

    feat = df.set_index("sample")[feature_cols]
    feat.index.name = ""

    # normalise common "missing" text markers to real NaN
    # These are the actual bracketed/unbracketed markers TCGA BCR Biotab exports
    # use for genuinely missing data. NOTE: "Indeterminate (...)" for menopause
    # status is a real clinical category, not a missing-data marker, so it is
    # deliberately NOT included here.
    MISSING_MARKERS = ["Not Available", "Not Evaluated", "Unknown", "Discrepancy",
                       "[Not Available]", "[Not Evaluated]", "[Unknown]",
                       "[Discrepancy]", "NA", ""]
    feat = feat.replace(MISSING_MARKERS, np.nan)

    # drop patients with no usable clinical info at all
    before = len(feat)
    feat = feat.dropna(how="all")
    if len(feat) < before:
        print(f"[drop] removed {before - len(feat)} patients with zero usable clinical fields.")

    # handle remaining missing values WITHOUT dropping most of the cohort.
    # Dropping any patient with a single missing categorical field is far too
    # costly here: HER2 status alone is missing for ~16% of the BRCA cohort,
    # and with several categorical fields each missing a different subset of
    # patients, the UNION of "missing somewhere" rows can be a third of the
    # cohort. Categorical "missing" is itself informative (e.g. "HER2 status
    # was never evaluated for this patient") and Gower distance handles an
    # explicit "Missing" category natively, so impute categoricals as
    # "Missing" instead of dropping the patient.
    #
    # Numeric fields (e.g. Age) cannot be imputed this way, so patients
    # missing a numeric field are still dropped, but this is a much smaller
    # and harder-to-avoid loss than the categorical case.
    numeric_cols = feat.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in feat.columns if c not in numeric_cols]

    n_cat_missing = feat[cat_cols].isnull().sum()
    if n_cat_missing.sum() > 0:
        print("[impute] categorical missing-value counts before imputation:")
        for c in cat_cols:
            if n_cat_missing[c] > 0:
                print(f"           {c}: {n_cat_missing[c]} missing -> filled with 'Missing'")
        feat[cat_cols] = feat[cat_cols].fillna("Missing")

    before = len(feat)
    if numeric_cols:
        n_num_missing = feat[numeric_cols].isnull().any(axis=1).sum()
        if n_num_missing > 0:
            print(f"[drop] {n_num_missing} patients missing a numeric field "
                  f"({numeric_cols}) and will be dropped (cannot impute numeric "
                  f"fields safely without more context).")
            feat = feat.dropna(subset=numeric_cols)

    print(f"\nFinal cli_features.csv: {feat.shape[0]} patients x {feat.shape[1]} features")
    print("Feature columns:", list(feat.columns))
    print("\nPreview:")
    print(feat.head(5).to_string())

    out_path = os.path.join(args.outdir, "cli_features.csv")
    feat.to_csv(out_path)
    print(f"\nSaved: {out_path}")
    print("This file is now ready for:")
    print(f"  python build_patient_network.py --modality cli --infile {out_path} --outdir networks/")


if __name__ == "__main__":
    main()

