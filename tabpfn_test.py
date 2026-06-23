#!/usr/bin/env python
# coding: utf-8

# In[ ]:


"""

Proof-of-concept: how much PAM50 subtype signal does the COE (WGCNA module
eigengene) modality carry on its own, using TabPFN as a strong tabular baseline?

Single-modality baseline. Just:
    X = COE eigengene matrix  (patients x module-eigengenes)
    y = PAM50 subtype label
    -> TabPFN classifier -> cross-validated metrics + figures

Inputs:

  --features coe_features.csv
        col 0  = 16-char TCGA barcode (e.g. TCGA-BH-A18H-01A), header is blank
        cols   = the signed-network module eigengenes, ONE COLUMN PER MODULE
                 (in the current run: turquoise, yellow, black, blue, green,
                  red, magenta, brown, pink -> 9 modules)
        values = eigengene scores as-is (NOT re-normalised)
        rows   = one per tumour patient (1065)

  --labels TCGA-BRCA_clinical_metadata.csv
        This is the clinical metadata table from data retrieval. It has MANY
        columns; the script picks the barcode and subtype columns BY NAME:
            --barcode-col  (default: sample)
            --subtype-col  (default: paper_BRCA_Subtype_PAM50)
        A simple 2-column labels file also works: if the named columns are not
        found, the script falls back to "barcode in col 0, subtype in col 1".

  NOTE ON CLASSES: the tumour matrix had PAM50 Normal-like samples removed
  during retrieval, so this is a 4-class problem (LumA, LumB, Basal, Her2),
  not 5. The script adapts to whatever classes are present.
------------------------------------------------------------------------------

USAGE:
  # Hosted Prior Labs API:
  set TABPFN_API_KEY=your_key_here          # Windows;  use export on Linux/Mac
  python tabpfn_coe_baseline.py --features coe_features.csv --labels TCGA-BRCA_clinical_metadata.csv --backend client

  # Local model (no key):
  python tabpfn_coe_baseline.py --features coe_features.csv --labels TCGA-BRCA_clinical_metadata.csv --backend local
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             confusion_matrix, roc_auc_score, classification_report)


def get_classifier(backend):
    """Return a TabPFN classifier from either the hosted client or local model."""
    if backend == "client":
        from tabpfn_client import TabPFNClassifier, init
        init()                      # picks up TABPFN_API_KEY, or prompts once
        return TabPFNClassifier()
    else:
        from tabpfn import TabPFNClassifier
        return TabPFNClassifier()


def load_and_align(features_csv, labels_csv, barcode_col, subtype_col):
    """Load COE features + PAM50 labels, align on barcode, encode labels.

    Features: barcode is the (blank-header) first column -> index.
    Labels  : may be the full clinical metadata table; barcode and subtype
              columns are selected BY NAME, with positional fallback.
    """
    # ---- features: first column is the barcode, even though its header is blank
    X = pd.read_csv(features_csv, index_col=0)
    X.index = X.index.astype(str).str.strip()

    # ---- labels: pick barcode + subtype columns by name, else by position
    lab = pd.read_csv(labels_csv)
    if barcode_col in lab.columns:
        bc = lab[barcode_col].astype(str).str.strip()
    else:
        print(f"[warn] barcode column '{barcode_col}' not found; "
              f"using first column '{lab.columns[0]}' instead.")
        bc = lab.iloc[:, 0].astype(str).str.strip()

    if subtype_col in lab.columns:
        sub = lab[subtype_col].astype(str).str.strip()
    else:
        print(f"[warn] subtype column '{subtype_col}' not found; "
              f"using second column '{lab.columns[1]}' instead.")
        print(f"       available columns were: {list(lab.columns)}")
        sub = lab.iloc[:, 1].astype(str).str.strip()

    # treat textual NA markers as missing
    sub = sub.replace({"NA": np.nan, "nan": np.nan, "": np.nan, "Not Available": np.nan})
    y_series = pd.Series(sub.values, index=bc.values)
    y_series = y_series[~y_series.index.duplicated(keep="first")]

    # ---- align on barcode
    common = X.index.intersection(y_series.dropna().index)
    if len(common) == 0:
        raise ValueError(
            "No barcodes matched between features and labels.\n"
            f"  example feature barcodes: {list(X.index[:3])}\n"
            f"  example label barcodes  : {list(y_series.index[:3])}\n"
            "Check that both use the same 16-character format (e.g. TCGA-BH-A18H-01A)."
        )
    if len(common) < len(X):
        print(f"[info] {len(X) - len(common)} of {len(X)} feature patients had no "
              f"usable label and were dropped.")

    X = X.loc[common]
    y_raw = y_series.loc[common]

    le = LabelEncoder()
    y = le.fit_transform(y_raw.astype(str))
    print(f"Aligned: {X.shape[0]} patients x {X.shape[1]} features, "
          f"{len(le.classes_)} classes: {list(le.classes_)}")
    print("Class counts:", dict(zip(le.classes_, np.bincount(y).tolist())))
    return X.values.astype(float), y, le, X.index


def run_cv(X, y, le, backend, n_splits=5, seed=404):
    """Stratified k-fold CV, collecting out-of-fold predictions + probabilities."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    n_classes = len(le.classes_)

    oof_pred = np.zeros(len(y), dtype=int)
    oof_prob = np.zeros((len(y), n_classes), dtype=float)
    fold_metrics = []

    for fold, (tr, te) in enumerate(skf.split(X, y), 1):
        clf = get_classifier(backend)
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[te])
        prob = clf.predict_proba(X[te])

        oof_pred[te] = pred
        oof_prob[te] = prob

        acc = accuracy_score(y[te], pred)
        bacc = balanced_accuracy_score(y[te], pred)
        mf1 = f1_score(y[te], pred, average="macro")
        fold_metrics.append((fold, acc, bacc, mf1))
        print(f"  fold {fold}: acc={acc:.3f}  balanced_acc={bacc:.3f}  macro_F1={mf1:.3f}")

    return oof_pred, oof_prob, fold_metrics


def summarize(y, oof_pred, oof_prob, le, fold_metrics, outdir):
    os.makedirs(outdir, exist_ok=True)
    n_classes = len(le.classes_)

    overall_acc = accuracy_score(y, oof_pred)
    overall_bacc = balanced_accuracy_score(y, oof_pred)
    overall_mf1 = f1_score(y, oof_pred, average="macro")
    overall_wf1 = f1_score(y, oof_pred, average="weighted")

    # AUROC (one-vs-rest, macro). Guard against degenerate cases.
    try:
        auroc = roc_auc_score(y, oof_prob, multi_class="ovr", average="macro")
    except Exception as e:
        auroc = float("nan")
        print("AUROC could not be computed:", e)

    print("\nOut-of-fold summary (COE -> PAM50)")
    print(f"Accuracy        : {overall_acc:.3f}")
    print(f"Balanced acc    : {overall_bacc:.3f}")
    print(f"Macro F1        : {overall_mf1:.3f}")
    print(f"Weighted F1     : {overall_wf1:.3f}")
    print(f"Macro AUROC     : {auroc:.3f}")
    print("\nPer-class report:")
    print(classification_report(y, oof_pred, target_names=le.classes_, digits=3))

    # Figure 1: confusion matrix (row-normalized)
    cm = confusion_matrix(y, oof_pred)
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n_classes)); ax.set_yticks(range(n_classes))
    ax.set_xticklabels(le.classes_, rotation=45, ha="right")
    ax.set_yticklabels(le.classes_)
    ax.set_xlabel("Predicted subtype"); ax.set_ylabel("True subtype")
    ax.set_title("COE -> PAM50: Confusion Matrix (row-normalized)")
    for i in range(n_classes):
        for j in range(n_classes):
            ax.text(j, i, f"{cm_norm[i,j]:.2f}", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(f"{outdir}/coe_confusion_matrix.png", dpi=200)
    plt.close(fig)

    # Figure 2: per-class F1 bar chart
    per_class_f1 = f1_score(y, oof_pred, average=None)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(le.classes_, per_class_f1, color="steelblue", edgecolor="black", alpha=0.85)
    ax.set_ylim(0, 1); ax.set_ylabel("F1 score")
    ax.set_title("COE -> PAM50: Per-class F1")
    for i, v in enumerate(per_class_f1):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout(); fig.savefig(f"{outdir}/coe_per_class_f1.png", dpi=200)
    plt.close(fig)

    # Figure 3: per-fold metric stability
    folds = [m[0] for m in fold_metrics]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(folds, [m[1] for m in fold_metrics], "o-", label="accuracy")
    ax.plot(folds, [m[2] for m in fold_metrics], "s-", label="balanced acc")
    ax.plot(folds, [m[3] for m in fold_metrics], "^-", label="macro F1")
    ax.set_xlabel("fold"); ax.set_ylabel("score"); ax.set_ylim(0, 1)
    ax.set_title("COE -> PAM50: per-fold stability"); ax.legend()
    ax.set_xticks(folds)
    fig.tight_layout(); fig.savefig(f"{outdir}/coe_fold_stability.png", dpi=200)
    plt.close(fig)

    # save metric tables
    pd.DataFrame(fold_metrics, columns=["fold", "accuracy", "balanced_acc", "macro_f1"]).to_csv(
        f"{outdir}/coe_fold_metrics.csv", index=False)
    pd.DataFrame([{
        "accuracy": overall_acc, "balanced_acc": overall_bacc,
        "macro_f1": overall_mf1, "weighted_f1": overall_wf1, "macro_auroc": auroc
    }]).to_csv(f"{outdir}/coe_overall_metrics.csv", index=False)

    print(f"\nFigures + metrics saved to {outdir}/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--barcode-col", default="sample",
                    help="Name of the barcode column in the labels file.")
    ap.add_argument("--subtype-col", default="paper_BRCA_Subtype_PAM50",
                    help="Name of the PAM50 subtype column in the labels file.")
    ap.add_argument("--backend", choices=["client", "local"], default="client")
    ap.add_argument("--outdir", default="tabpfn_coe_out")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    X, y, le, barcodes = load_and_align(args.features, args.labels,
                                        args.barcode_col, args.subtype_col)
    oof_pred, oof_prob, fold_metrics = run_cv(X, y, le, args.backend, n_splits=args.folds)
    summarize(y, oof_pred, oof_prob, le, fold_metrics, args.outdir)


if __name__ == "__main__":
    main()

