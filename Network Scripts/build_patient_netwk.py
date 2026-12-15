#!/usr/bin/env python
# coding: utf-8

# In[ ]:


"""
This script builds a patient-similarity network (node features + edge list) from a single
omics modality

Handles all seven modalities used in this project:
    cli, cna, coe, lnc, mir, met, mut

The correct similarity metric is selected automatically per modality:
    - Pearson   : continuous omics  (coe, cna, exp, lnc, mir, met)
    - Jaccard   : binary mutation   (mut)
    - Gower     : mixed-type clinical (cli)

USAGE (command line):
    python build_patient_netwk.py --modality coe --infile coe_features.csv --outdir networks/
    python build_patient_netwk.py --modality mut --infile mut_features.csv --outdir networks/
    python build_patient_netwk.py --modality cli --infile cli_features.csv --outdir networks/

INPUT FILE FORMAT (one CSV per modality):
    - Row 0 is a header.
    - Column 0 is the 16-character TCGA sample barcode (e.g. TCGA-A2-A0CM-01A).
    - Every other column is one feature for that modality.
    - One row per patient. No duplicate barcodes.
    - For 'mut': values must be 0/1 (mutation absent/present).
    - For 'cli': columns may mix numeric (age) and categorical (ER status) types.
    - For all continuous modalities: values should already be normalized
      (z-score) by the data provider, EXCEPT coe (eigengenes), cli, and mut,
      which are left as-is per the MOGAT protocol.

OUTPUT (three files per modality, written to --outdir):
    <modality>_features.csv     node feature matrix, 0-indexed patient order
    <modality>_edges.csv        [source, target, weight], integer node indices
    <modality>_patient_order.csv  index <-> barcode map (KEEP THIS)
"""

import argparse
import os
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

METRIC_FOR_MODALITY = {
    "coe": "pearson",
    "cna": "pearson",
    "exp": "pearson",
    "lnc": "pearson",
    "mir": "pearson",
    "met": "pearson",
    "mut": "jaccard",
    "cli": "gower",
}

K_NEIGHBOURS = 3   # top-k similar patients per patient (we will use 3)


def load_features(infile):
     # Load a modality CSV: barcode in column 0, features in the rest.
    df = pd.read_csv(infile, index_col=0)
    if df.index.duplicated().any():
        dupes = df.index[df.index.duplicated()].tolist()
        raise ValueError(f"Duplicate barcodes found: {dupes[:5]} "
                         f"Each patient must appear exactly once.")
    if df.isnull().values.any():
        raise ValueError("Missing values (NaN) detected. Impute or drop before "
                         "building the network.")
    return df


def similarity_pearson(X):
    # Patient x patient Pearson correlation. Rows = patients.
    # np.corrcoef treats rows as variables, so corrcoef(X) is patient-vs-patient.
    S = np.corrcoef(X)
    return S


def similarity_jaccard(X):
    # Patient x patient Jaccard similarity for binary (0/1) data.
    # pdist gives Jaccard DISTANCE; similarity = 1 - distance.
    # Jaccard distance = (#disagreements among non-both-zero) / (#non-both-zero).
    if not np.isin(np.unique(X), [0, 1]).all():
        raise ValueError("Mutation data must be strictly 0/1 for Jaccard.")
    D = squareform(pdist(X, metric="jaccard"))
    return 1.0 - D


def similarity_gower(df):
    """Patient x patient Gower similarity for mixed categorical+continuous data.

    Gower distance per feature:
      - numeric feature: |xi - xj| / range(feature)
      - categorical feature: 0 if equal, 1 if different
    Averaged across features, then similarity = 1 - distance.
    Implemented directly to avoid an extra dependency.
    """
    n = len(df)
    cols = df.columns
    # Classify columns: numeric vs categorical
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    cat_cols = [c for c in cols if c not in numeric_cols]

    dist = np.zeros((n, n), dtype=float)
    total_weight = 0.0

    # Numeric contributions
    for c in numeric_cols:
        vals = df[c].values.astype(float)
        rng = np.nanmax(vals) - np.nanmin(vals)
        if rng == 0:
            continue  # constant feature contributes nothing
        diff = np.abs(vals[:, None] - vals[None, :]) / rng
        dist += diff
        total_weight += 1.0

    # Categorical contributions
    for c in cat_cols:
        vals = np.asarray(df[c].astype(str), dtype=object)
        diff = (vals[:, None] != vals[None, :]).astype(float)
        dist += diff
        total_weight += 1.0

    if total_weight == 0:
        raise ValueError("No usable features for Gower distance.")
    dist /= total_weight
    return 1.0 - dist


def build_edges(S, k=K_NEIGHBOURS):
    # Top-k directed neighbours per patient, collapsed to unique undirected.
    n = S.shape[0]
    S = S.copy()
    np.fill_diagonal(S, -np.inf)   # never pick yourself

    rows = []
    for i in range(n):
        nn = np.argpartition(-S[i], k)[:k]
        nn = nn[np.argsort(-S[i, nn])]
        for j in nn:
            rows.append((i, int(j), float(S[i, j])))
    directed = pd.DataFrame(rows, columns=["source", "target", "weight"])

    # Collapse A->B and B->A into one undirected edge, keeping stronger weight
    directed["key"] = directed[["source", "target"]].apply(
        lambda r: tuple(sorted(r)), axis=1)
    directed = directed.sort_values("weight", ascending=False)
    undirected = (directed.drop_duplicates("key")[["source", "target", "weight"]]
                  .reset_index(drop=True))
    return undirected


def main():
    ap = argparse.ArgumentParser(description="Build a patient-similarity network for one modality.")
    ap.add_argument("--modality", required=True, choices=sorted(METRIC_FOR_MODALITY.keys()),
                    help="Which omics modality this file is.")
    ap.add_argument("--infile", required=True, help="Input CSV (barcode in col 0).")
    ap.add_argument("--outdir", default="networks", help="Output directory.")
    ap.add_argument("--k", type=int, default=K_NEIGHBOURS, help="Neighbours per patient.")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    metric = METRIC_FOR_MODALITY[args.modality]

    print(f"[{args.modality}] metric = {metric}")
    df = load_features(args.infile)
    print(f"[{args.modality}] loaded {df.shape[0]} patients x {df.shape[1]} features")

    if metric == "pearson":
        S = similarity_pearson(df.values.astype(float))
    elif metric == "jaccard":
        S = similarity_jaccard(df.values.astype(float))
    elif metric == "gower":
        S = similarity_gower(df)
    else:
        raise ValueError(f"Unknown metric {metric}")

    edges = build_edges(S, k=args.k)
    print(f"[{args.modality}] {args.k*df.shape[0]} directed -> {len(edges)} undirected edges")

    n_connected = len(set(edges["source"]) | set(edges["target"]))
    print(f"[{args.modality}] connected patients: {n_connected} / {df.shape[0]}")

    # Save, with a fixed 0-indexed patient order
    feat_out = os.path.join(args.outdir, f"{args.modality}_features.csv")
    edge_out = os.path.join(args.outdir, f"{args.modality}_edges.csv")
    order_out = os.path.join(args.outdir, f"{args.modality}_patient_order.csv")

    df.reset_index(drop=True).to_csv(feat_out, index=False)
    edges.to_csv(edge_out, index=False)
    pd.DataFrame({"index": range(len(df)), "barcode": df.index}).to_csv(order_out, index=False)

    print(f"[{args.modality}] saved: {feat_out}, {edge_out}, {order_out}")


if __name__ == "__main__":
    main()

