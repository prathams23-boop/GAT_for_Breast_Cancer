#!/usr/bin/env python
# coding: utf-8

# In[ ]:


"""
Runs AFTER build_patient_network.py has been run once per modality (so every
modality already has its own <tag>_features.csv and <tag>_patient_order.csv,
each on its own independent patient set and its own index ordering).

This script:
    1. Reads every modality's *_patient_order.csv to get its barcode list.
    2. Intersects all of them down to one common patient set.
    3. Picks one fixed, sorted barcode order: the MASTER ORDER for the whole
       project. Every modality will use this exact order from here on.
    4. For each modality, re-loads its ORIGINAL feature CSV (not the trimmed
       one build_patient_network.py wrote), subsets it to the common
       patients in the master order, and rebuilds the similarity graph
       FROM SCRATCH on that subset.

USAGE:
    python align_and_rebuild_networks.py \
        --modality coe coe_features.csv \
        --modality cli cli_features.csv \
        --modality mut mut_features.csv \
        --modality cna cna_features.csv \
        --modality lnc lnc_features.csv \
        --modality mir mir_features.csv \
        --outdir aligned_networks/

    Add one --modality <tag> <path> pair per omics you currently have ready.
    Run again with more pairs added as later modalities arrive; the common
    set will simply shrink or grow accordingly and everything rebuilds.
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

K_NEIGHBOURS = 3


def load_features(infile):
    df = pd.read_csv(infile, index_col=0)
    df.index = df.index.astype(str).str.strip()
    if df.index.duplicated().any():
        dupes = df.index[df.index.duplicated()].tolist()
        raise ValueError(f"Duplicate barcodes found in {infile}: {dupes[:5]}")
    return df


def similarity_pearson(X):
    return np.corrcoef(X)


def similarity_jaccard(X):
    if not np.isin(np.unique(X), [0, 1]).all():
        raise ValueError("Mutation data must be strictly 0/1 for Jaccard.")
    D = squareform(pdist(X, metric="jaccard"))
    return 1.0 - D


def similarity_gower(df):
    n = len(df)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    cat_cols = [c for c in df.columns if c not in numeric_cols]

    dist = np.zeros((n, n), dtype=float)
    total_weight = 0.0

    for c in numeric_cols:
        vals = df[c].values.astype(float)
        rng = np.nanmax(vals) - np.nanmin(vals)
        if rng == 0:
            continue
        dist += np.abs(vals[:, None] - vals[None, :]) / rng
        total_weight += 1.0

    for c in cat_cols:
        vals = np.asarray(df[c].astype(str), dtype=object)
        dist += (vals[:, None] != vals[None, :]).astype(float)
        total_weight += 1.0

    if total_weight == 0:
        raise ValueError("No usable features for Gower distance.")
    dist /= total_weight
    return 1.0 - dist


def build_edges(S, k=K_NEIGHBOURS):
    n = S.shape[0]
    S = S.copy()
    np.fill_diagonal(S, -np.inf)

    rows = []
    for i in range(n):
        nn = np.argpartition(-S[i], k)[:k]
        nn = nn[np.argsort(-S[i, nn])]
        for j in nn:
            rows.append((i, int(j), float(S[i, j])))
    directed = pd.DataFrame(rows, columns=["source", "target", "weight"])

    directed["key"] = directed[["source", "target"]].apply(
        lambda r: tuple(sorted(r)), axis=1)
    directed = directed.sort_values("weight", ascending=False)
    undirected = (directed.drop_duplicates("key")[["source", "target", "weight"]]
                  .reset_index(drop=True))
    return undirected


def main():
    ap = argparse.ArgumentParser(
        description="Intersect all modalities to a common patient set, then "
                    "rebuild every modality's similarity network on that set.")
    ap.add_argument("--modality", nargs=2, action="append", required=True,
                    metavar=("TAG", "FEATURES_CSV"),
                    help="One modality tag + its original features CSV. "
                        "Repeat this flag once per modality, e.g. "
                        "--modality coe coe_features.csv --modality cli cli_features.csv")
    ap.add_argument("--outdir", default="aligned_networks")
    ap.add_argument("--k", type=int, default=K_NEIGHBOURS)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # ---- load every modality's full feature table
    tables = {}
    for tag, path in args.modality:
        if tag not in METRIC_FOR_MODALITY:
            raise ValueError(f"Unknown modality tag '{tag}'. "
                             f"Must be one of {sorted(METRIC_FOR_MODALITY)}.")
        tables[tag] = load_features(path)
        print(f"[{tag}] loaded {tables[tag].shape[0]} patients, "
              f"{tables[tag].shape[1]} features, from {path}")

    # ---- intersect all barcode sets
    common = None
    for tag, df in tables.items():
        common = set(df.index) if common is None else common & set(df.index)
    common = sorted(common)

    print(f"\nCommon patients across all {len(tables)} modalities: {len(common)}")
    for tag, df in tables.items():
        dropped = df.shape[0] - len(common)
        print(f"  [{tag}] drops {dropped} patient(s) not in the common set "
              f"({df.shape[0]} -> {len(common)})")

    if len(common) == 0:
        raise ValueError("No patients are common to all modalities. Check barcode "
                         "formats match exactly (16-char, same dash style) across files.")

    # ---- save the master patient order, the single source of truth from here on
    master_order = pd.DataFrame({"index": range(len(common)), "barcode": common})
    master_order.to_csv(os.path.join(args.outdir, "master_patient_order.csv"), index=False)
    print(f"\nSaved master_patient_order.csv ({len(common)} patients). "
          f"Every modality below is now indexed against this exact order.")

    # ---- rebuild each modality's network on the common, ordered set
    for tag, df in tables.items():
        sub = df.loc[common]   # reindex to the common set, in the master order

        metric = METRIC_FOR_MODALITY[tag]
        print(f"\n[{tag}] rebuilding on {sub.shape[0]} patients (metric={metric})")

        if metric == "pearson":
            S = similarity_pearson(sub.values.astype(float))
        elif metric == "jaccard":
            S = similarity_jaccard(sub.values.astype(float))
        elif metric == "gower":
            S = similarity_gower(sub)
        else:
            raise ValueError(f"Unknown metric {metric}")

        edges = build_edges(S, k=args.k)
        n_connected = len(set(edges["source"]) | set(edges["target"]))
        print(f"  [{tag}] {args.k * sub.shape[0]} directed -> {len(edges)} undirected edges")
        print(f"  [{tag}] connected patients: {n_connected} / {sub.shape[0]}")

        sub.reset_index(drop=True).to_csv(
            os.path.join(args.outdir, f"{tag}_features.csv"), index=False)
        edges.to_csv(os.path.join(args.outdir, f"{tag}_edges.csv"), index=False)

        print(f"  [{tag}] saved {tag}_features.csv, {tag}_edges.csv")

    print(f"\nAll modalities rebuilt on the common {len(common)}-patient set. "
         f"Every <tag>_patient_order.csv-equivalent is now master_patient_order.csv, "
         f"shared by all of them.")


if __name__ == "__main__":
    main()

