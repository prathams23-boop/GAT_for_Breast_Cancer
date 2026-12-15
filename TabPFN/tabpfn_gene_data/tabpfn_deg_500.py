#!/usr/bin/env python
# coding: utf-8

# In[ ]:


"""
TabPFN on DEG expression (top 500 version):

Where the COE baseline used 9 module eigengenes (each a single number
summarising a whole co-expression module), this script feeds TabPFN the
actual per-gene VST expression values, restricted to the differentially
expressed genes (DEGs).:
    X = VST expression matrix  (patients x selected DEG genes)
    y = PAM50 subtype label
    -> TabPFN classifier -> cross-validated metrics + figures
    -> multi-seed robustness check

WHY NOT ALL 5,157 DEGs:
  TabPFN is architecturally designed for <= 500 features; it is not built to
  take thousands of columns, and feeding it ~5,000 will at best be unreliable
  and at worst error out. So by default this script selects the TOP
  --n-genes DEGs (default 500) ranked by DESeq2 significance (smallest padj,
  ties broken by larger |log2FoldChange|), using the DE results file. We can,
  however, try a different range of n values to see how the results change

Inputs:

  --expression filtered_tumor_vst.csv
        The VST-transformed tumour expression matrix from the WGCNA step
        (filtered_tumor): genes as ROWS (Ensembl IDs with version suffix,
        e.g. ENSG00000000005.6), patients as COLUMNS (16-char TCGA barcodes,
        e.g. TCGA-BH-A18H-01A). 5,157 genes x 1,065 patients in the current
        run. This script transposes it internally to patients x genes.

  --degs TCGA-BRCA_sig_DEGs_list.csv
        One column of DEG Ensembl IDs (with version suffix). Defines the gene
        universe this script is allowed to draw from.

  --de-results TCGA-BRCA_DE_results_tumor_vs_normal.csv
        The DESeq2 results table (gene rows; baseMean, log2FoldChange, padj,
        ...). Used ONLY to rank the DEGs so the top --n-genes can be chosen
        by significance. NOT used as features (it has no per-patient values;
        it is statistics computed across patients).

  --labels TCGA-BRCA_clinical_metadata.csv
        Clinical metadata table; barcode + subtype columns chosen BY NAME
        (--barcode-col default 'sample', --subtype-col default
        'paper_BRCA_Subtype_PAM50').

  NOTE ON CLASSES: matches the COE baseline -- the VST tumour matrix had
  Normal-like removed upstream, so this is the 4-class problem (Basal, Her2,
  LumA, LumB). The script adapts to whatever classes are actually present.

  NOTE ON GENE IDs: all files here use the SAME versioned Ensembl form
  (ENSG...N), so matching is done directly with no suffix stripping. (Suffix
  stripping is only needed for tools like enrichGO/org.Hs.eg.db, not here.)


USAGE:
  python tabpfn_deg_500.py --expression filtered_tumor_vst.csv --degs TCGA-BRCA_sig_DEGs_list.csv --de-results TCGA-BRCA_DE_results_tumor_vs_normal.csv --labels TCGA-BRCA_clinical_metadata.csv --backend client

  # multi-seed robustness:
  python tabpfn_deg_500.py --expression filtered_tumor_vst.csv --degs TCGA-BRCA_sig_DEGs_list.csv --de-results TCGA-BRCA_DE_results_tumor_vs_normal.csv --labels TCGA-BRCA_clinical_metadata.csv --backend client --seeds 404 0 1 7 42

  # change how many top DEGs to use:
  python tabpfn_deg_500.py --expression filtered_tumor_vst.csv --degs TCGA-BRCA_sig_DEGs_list.csv --de-results TCGA-BRCA_DE_results_tumor_vs_normal.csv --labels TCGA-BRCA_clinical_metadata.csv --backend client --n-genes 500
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

TABPFN_FEATURE_SOFT_CAP = 500


def get_classifier(backend):
    """Return a TabPFN classifier from either the hosted client or local model."""
    if backend == "client":
        from tabpfn_client import TabPFNClassifier, init
        init()
        return TabPFNClassifier()
    else:
        from tabpfn import TabPFNClassifier
        return TabPFNClassifier()


def select_top_degs(deg_ids, de_results_csv, n_genes):
    """Rank DEGs by DESeq2 significance and return the top n_genes Ensembl IDs.

    Ranking: smallest padj first; ties broken by larger |log2FoldChange|.
    Only DEGs that are present in the DE results table can be ranked; any
    that are missing there (should be none in the current data) fall to the
    end in their original order so they are still usable if n_genes is large.
    """
    de = pd.read_csv(de_results_csv, index_col=0)
    de.index = de.index.astype(str).str.strip()

    deg_set = [g for g in deg_ids]
    de_sub = de.loc[de.index.intersection(deg_set)].copy()

    missing = [g for g in deg_set if g not in de_sub.index]
    if missing:
        print(f"[warn] {len(missing)} DEGs not found in the DE results table; "
              f"they cannot be significance-ranked and are placed last.")

    de_sub["abs_lfc"] = de_sub["log2FoldChange"].abs()
    # padj can have NaN (independent filtering); push those to the bottom.
    de_sub["padj_sort"] = de_sub["padj"].fillna(np.inf)
    de_sub = de_sub.sort_values(["padj_sort", "abs_lfc"], ascending=[True, False])

    ranked = list(de_sub.index) + missing
    selected = ranked[:n_genes]
    print(f"Selected top {len(selected)} DEGs by significance "
          f"(of {len(deg_set)} available).")
    return selected


def load_and_align(expression_csv, degs_csv, de_results_csv, labels_csv,
                   barcode_col, subtype_col, n_genes):
    """Load VST expression, restrict to top-n DEGs, align with PAM50 labels.

    Returns: X (patients x genes float array), y, le, barcodes, gene_names
    """
    # ---- expression: genes x patients -> transpose to patients x genes
    expr = pd.read_csv(expression_csv, index_col=0)
    expr.index = expr.index.astype(str).str.strip()      # gene IDs
    expr.columns = expr.columns.astype(str).str.strip()  # patient barcodes

    # ---- DEG universe + significance-based selection
    degs = pd.read_csv(degs_csv)
    deg_ids = degs.iloc[:, 0].astype(str).str.strip().tolist()

    present = [g for g in deg_ids if g in expr.index]
    if len(present) < len(deg_ids):
        print(f"[info] {len(deg_ids) - len(present)} of {len(deg_ids)} DEGs not "
              f"in the expression matrix; using the {len(present)} that are present.")

    selected = select_top_degs(present, de_results_csv, n_genes)

    if len(selected) > TABPFN_FEATURE_SOFT_CAP:
        print(f"[warn] {len(selected)} genes selected, which is above TabPFN's "
              f"~{TABPFN_FEATURE_SOFT_CAP}-feature design range. TabPFN may be "
              f"unreliable or error; consider lowering --n-genes.")

    expr = expr.loc[selected]               # genes x patients (subset)
    X_df = expr.T                           # patients x genes
    gene_names = list(X_df.columns)

    # ---- labels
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
        sub = lab.iloc[:, 1].astype(str).str.strip()

    sub = sub.replace({"NA": np.nan, "nan": np.nan, "": np.nan, "Not Available": np.nan})
    y_series = pd.Series(sub.values, index=bc.values)
    y_series = y_series[~y_series.index.duplicated(keep="first")]

    # ---- align on barcode
    common = X_df.index.intersection(y_series.dropna().index)
    if len(common) == 0:
        raise ValueError(
            "No barcodes matched between expression and labels.\n"
            f"  example expression barcodes: {list(X_df.index[:3])}\n"
            f"  example label barcodes      : {list(y_series.index[:3])}"
        )
    if len(common) < len(X_df):
        print(f"[info] {len(X_df) - len(common)} of {len(X_df)} patients had no "
              f"usable label and were dropped.")

    X_df = X_df.loc[common]
    y_raw = y_series.loc[common]

    le = LabelEncoder()
    y = le.fit_transform(y_raw.astype(str))
    print(f"Aligned: {X_df.shape[0]} patients x {X_df.shape[1]} genes, "
          f"{len(le.classes_)} classes: {list(le.classes_)}")
    print("Class counts:", dict(zip(le.classes_, np.bincount(y).tolist())))
    return X_df.values.astype(float), y, le, X_df.index, gene_names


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


def summarize(y, oof_pred, oof_prob, le, fold_metrics, outdir, tag="DEG"):
    os.makedirs(outdir, exist_ok=True)
    n_classes = len(le.classes_)

    overall_acc = accuracy_score(y, oof_pred)
    overall_bacc = balanced_accuracy_score(y, oof_pred)
    overall_mf1 = f1_score(y, oof_pred, average="macro")
    overall_wf1 = f1_score(y, oof_pred, average="weighted")

    try:
        auroc = roc_auc_score(y, oof_prob, multi_class="ovr", average="macro")
    except Exception as e:
        auroc = float("nan")
        print("AUROC could not be computed:", e)

    print(f"\nOut-of-fold summary ({tag} -> PAM50)")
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
    ax.set_title(f"{tag} -> PAM50: Confusion Matrix (row-normalized)")
    for i in range(n_classes):
        for j in range(n_classes):
            ax.text(j, i, f"{cm_norm[i,j]:.2f}", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(f"{outdir}/deg500_confusion_matrix.png", dpi=200)
    plt.close(fig)

    # Figure 2: per-class F1 bar chart
    per_class_f1 = f1_score(y, oof_pred, average=None)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(le.classes_, per_class_f1, color="steelblue", edgecolor="black", alpha=0.85)
    ax.set_ylim(0, 1); ax.set_ylabel("F1 score")
    ax.set_title(f"{tag} -> PAM50: Per-class F1")
    for i, v in enumerate(per_class_f1):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout(); fig.savefig(f"{outdir}/deg500_per_class_f1.png", dpi=200)
    plt.close(fig)

    # Figure 3: per-fold metric stability
    folds = [m[0] for m in fold_metrics]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(folds, [m[1] for m in fold_metrics], "o-", label="accuracy")
    ax.plot(folds, [m[2] for m in fold_metrics], "s-", label="balanced acc")
    ax.plot(folds, [m[3] for m in fold_metrics], "^-", label="macro F1")
    ax.set_xlabel("fold"); ax.set_ylabel("score"); ax.set_ylim(0, 1)
    ax.set_title(f"{tag} -> PAM50: per-fold stability"); ax.legend()
    ax.set_xticks(folds)
    fig.tight_layout(); fig.savefig(f"{outdir}/deg500_fold_stability.png", dpi=200)
    plt.close(fig)

    pd.DataFrame(fold_metrics, columns=["fold", "accuracy", "balanced_acc", "macro_f1"]).to_csv(
        f"{outdir}/deg_fold_metrics.csv", index=False)
    pd.DataFrame([{
        "accuracy": overall_acc, "balanced_acc": overall_bacc,
        "macro_f1": overall_mf1, "weighted_f1": overall_wf1, "macro_auroc": auroc
    }]).to_csv(f"{outdir}/deg_overall_metrics.csv", index=False)

    print(f"\nFigures + metrics saved to {outdir}/")

    return {
        "accuracy": overall_acc, "balanced_acc": overall_bacc,
        "macro_f1": overall_mf1, "weighted_f1": overall_wf1, "macro_auroc": auroc
    }


def run_multiseed(X, y, le, backend, seeds, n_splits, outdir, tag="DEG"):
    """Repeat the full stratified k-fold CV across several seeds."""
    rows = []
    for seed in seeds:
        print(f"\n=== multi-seed CV: seed={seed} ===")
        oof_pred, oof_prob, fold_metrics = run_cv(X, y, le, backend, n_splits=n_splits, seed=seed)

        acc = accuracy_score(y, oof_pred)
        bacc = balanced_accuracy_score(y, oof_pred)
        mf1 = f1_score(y, oof_pred, average="macro")
        wf1 = f1_score(y, oof_pred, average="weighted")
        try:
            auroc = roc_auc_score(y, oof_prob, multi_class="ovr", average="macro")
        except Exception as e:
            auroc = float("nan")
            print("AUROC could not be computed:", e)

        rows.append({
            "seed": seed, "accuracy": acc, "balanced_acc": bacc,
            "macro_f1": mf1, "weighted_f1": wf1, "macro_auroc": auroc
        })
        print(f"  seed {seed} overall: acc={acc:.3f}  balanced_acc={bacc:.3f}  "
              f"macro_F1={mf1:.3f}  macro_AUROC={auroc:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(f"{outdir}/deg_multiseed_metrics.csv", index=False)

    metric_cols = ["accuracy", "balanced_acc", "macro_f1", "weighted_f1", "macro_auroc"]
    means = df[metric_cols].mean()
    stds = df[metric_cols].std()

    print(f"\nMulti-seed summary over {len(seeds)} seeds ({seeds})")
    for m in metric_cols:
        print(f"  {m:14s}: {means[m]:.3f} +/- {stds[m]:.3f}")

    pd.DataFrame([{**{"n_seeds": len(seeds)},
                   **{f"{m}_mean": means[m] for m in metric_cols},
                   **{f"{m}_std": stds[m] for m in metric_cols}}]).to_csv(
        f"{outdir}/deg_multiseed_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(seeds))
    markers = ["o", "s", "^", "D", "v"]
    for i, m in enumerate(metric_cols):
        ax.plot(x, df[m].values, marker=markers[i % len(markers)], label=m)
        ax.hlines(means[m], x[0], x[-1], linestyles="dashed", alpha=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in seeds])
    ax.set_xlabel("seed"); ax.set_ylabel("score"); ax.set_ylim(0, 1)
    ax.set_title(f"{tag} -> PAM50: multi-seed stability (dashed = mean)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{outdir}/deg500_multiseed_stability.png", dpi=200)
    plt.close(fig)

    print(f"Multi-seed figure + tables saved to {outdir}/")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expression", required=True,
                    help="VST tumour expression matrix, genes x patients "
                         "(filtered_tumor_vst.csv).")
    ap.add_argument("--degs", required=True,
                    help="DEG Ensembl ID list (one column).")
    ap.add_argument("--de-results", required=True,
                    help="DESeq2 results table, used to rank DEGs by significance.")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--barcode-col", default="sample")
    ap.add_argument("--subtype-col", default="paper_BRCA_Subtype_PAM50")
    ap.add_argument("--backend", choices=["client", "local"], default="client")
    ap.add_argument("--outdir", default="tabpfn_deg_500_out")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-genes", type=int, default=500,
                    help="Number of top DEGs (by DESeq2 significance) to use as "
                         "features. Default 500 (TabPFN's design range). Going far "
                         "above this is outside what TabPFN is built for.")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="If given, also repeat the full CV across these seeds and "
                         "report mean +/- std plus a multi-seed stability figure.")
    args = ap.parse_args()

    X, y, le, barcodes, gene_names = load_and_align(
        args.expression, args.degs, args.de_results, args.labels,
        args.barcode_col, args.subtype_col, args.n_genes
    )

    oof_pred, oof_prob, fold_metrics = run_cv(X, y, le, args.backend, n_splits=args.folds)
    summarize(y, oof_pred, oof_prob, le, fold_metrics, args.outdir, tag="DEG")

    if args.seeds:
        run_multiseed(X, y, le, args.backend, args.seeds, args.folds, args.outdir, tag="DEG")


if __name__ == "__main__":
    main()

