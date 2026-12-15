#!/usr/bin/env python
# coding: utf-8

# In[ ]:


"""
TabPFN for CLI data (reduced version_1):

This is another reduced version of the 7-feature CLI baseline
(tabpfn_cli.py). The full feature version's shapley analysis showed that the race mattered more than age (the first reduced version took er/pr/her2 and age) 
This one takes er/pr/her2 and race:
    X = [ER_Status, PR_Status, HER2_Status, Race]
    y = PAM50 subtype label, Normal-like EXCLUDED (4-class: Basal/Her2/LumA/LumB)
    -> TabPFN classifier -> cross-validated metrics + figures
    -> multi-seed robustness check
    -> SHAP feature-importance analysis on the 4 retained features

The change is that I saw that the race data is very skewed, so the fix for that is now included here. (I doubted it mattered more than age,
so I had a look at the data)

Inputs:

  --features cli_features.csv
        Same 7-column file as the full CLI baseline (ER_Status, PR_Status,
        HER2_Status, Age, Menopause_Status, Tumor_Stage, Race). This script
        reads all 7 but then KEEPS ONLY ER_Status, PR_Status, HER2_Status,
        Race before anything else happens; the other three are dropped, not
        used anywhere downstream. As written by build_patient_network.py /
        prep_cli_features.py: row order fixed and 0-indexed, NO barcode
        column.

  --patient-order cli_patient_order.csv
        Same index-to-barcode map as before. Required unless --features
        already has barcodes as its row index.

  --labels TCGA-BRCA_clinical_metadata.csv
        Same clinical metadata table. Barcode and subtype columns selected
        BY NAME (--barcode-col, --subtype-col).

  NOTE ON NORMAL-LIKE: patients whose PAM50 label is exactly "Normal" are
  dropped immediately after alignment, before the train/test split or any
  CV fold is built, so they never leak into training or evaluation. This
  matches the COE baseline's 4-class protocol (Basal/Her2/LumA/LumB) and
  keeps the two modalities comparable.

  NOTE ON RARE-CATEGORY COLLAPSING (the fix): Race in this cohort is
  heavily skewed (WHITE ~69%, BLACK OR AFRICAN AMERICAN ~17%, then a long
  tail: ASIAN ~6%, "Missing" ~9%, and AMERICAN INDIAN OR ALASKA NATIVE with
  a SINGLE patient). A single-patient category has zero statistical power
  but TabPFN/SHAP can still treat it as a strong predictor based on that one
  observation, which inflates this feature's SHAP importance without any
  real biological backing. This will now be verified

  Before any encoding happens, every categorical column listed in
  COLLAPSE_RARE_CATEGORIES is passed through collapse_rare_categories():
  any category with fewer than --min-category-count patients gets merged
  into a single "Other" bucket (and any category with 0 patients after
  Normal-removal is dropped automatically, nothing special needed there).
  This does NOT change ER_Status/PR_Status/HER2_Status, only Race, since
  those three are clinically near-binary and not skewed the same way (see
  cli_category_mapping.csv from a prior run to confirm category counts for
  any new column before assuming it needs collapsing too).


USAGE:
  python tabpfn_cli_reduced_1.py --features cli_features.csv --patient-order cli_patient_order.csv --labels TCGA-BRCA_clinical_metadata.csv --backend client

  # with multi-seed robustness check:
  python tabpfn_cli_reduced_1.py --features cli_features.csv --patient-order cli_patient_order.csv --labels TCGA-BRCA_clinical_metadata.csv --backend client --seeds 404 0 1 7 42

  # skip SHAP (saves extra TabPFN calls):
  python tabpfn_cli_reduced_1.py --features cli_features.csv --patient-order cli_patient_order.csv --labels TCGA-BRCA_clinical_metadata.csv --backend client --no-shap

  # change the rare-category threshold (default 30 patients minimum):
  python tabpfn_cli_reduced_1.py --features cli_features.csv --patient-order cli_patient_order.csv --labels TCGA-BRCA_clinical_metadata.csv --backend client --min-category-count 50
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             confusion_matrix, roc_auc_score, classification_report)

KEEP_FEATURES = ["ER_Status", "PR_Status", "HER2_Status", "Race"]
NORMAL_LABEL = "Normal"

# Columns to rare-category-collapse before encoding. Only Race needs this in
# the current data (see NOTE ON RARE-CATEGORY COLLAPSING above) -- ER/PR/HER2
# are clinically near-binary (Positive/Negative/Indeterminate/Equivocal/
# Missing) and don't have a single-digit-count category the way Race does.
COLLAPSE_RARE_CATEGORIES = ["Race"]
OTHER_LABEL = "Other"
DEFAULT_MIN_CATEGORY_COUNT = 30


def collapse_rare_categories(series, min_count, other_label=OTHER_LABEL):
    """Merge any category with fewer than min_count occurrences into a single
    other_label bucket. This is the actual fix for the skew problem: it
    prevents a near-singleton category (e.g. n=1 AMERICAN INDIAN OR ALASKA
    NATIVE) from being treated by TabPFN/SHAP as a confident predictor based
    on essentially no data. Returns (collapsed_series, info_dict) where
    info_dict records exactly what got merged, for transparency/logging.
    """
    counts = series.value_counts(dropna=False)
    rare = counts[counts < min_count].index.tolist()
    if not rare:
        return series, {"collapsed": [], "kept": list(counts.index)}

    collapsed = series.where(~series.isin(rare), other_label)
    info = {
        "collapsed": [(cat, int(counts[cat])) for cat in rare],
        "kept": [cat for cat in counts.index if cat not in rare],
    }
    return collapsed, info


def get_classifier(backend):
    """Return a TabPFN classifier from either the hosted client or local model."""
    if backend == "client":
        from tabpfn_client import TabPFNClassifier, init
        init()                      # picks up TABPFN_API_KEY, or prompts once
        return TabPFNClassifier()
    else:
        from tabpfn import TabPFNClassifier
        return TabPFNClassifier()


def load_and_align(features_csv, labels_csv, barcode_col, subtype_col, patient_order_csv=None,
                   min_category_count=DEFAULT_MIN_CATEGORY_COUNT):
    """Load CLI features, restrict to KEEP_FEATURES, align with PAM50 labels,
    drop Normal-like patients, collapse rare categories, encode labels.

    Returns: X (float array), y (int array), le (LabelEncoder for y),
             barcodes, feature_names (== KEEP_FEATURES), category_maps
    """
    # ---- features
    if patient_order_csv:
        X_df = pd.read_csv(features_csv)
        order = pd.read_csv(patient_order_csv)
        if "barcode" not in order.columns:
            raise ValueError(
                f"--patient-order file '{patient_order_csv}' has no 'barcode' "
                f"column. Found columns: {list(order.columns)}"
            )
        if len(order) != len(X_df):
            raise ValueError(
                f"--features has {len(X_df)} rows but --patient-order has "
                f"{len(order)} rows; they must match 1-to-1 in row order."
            )
        X_df.index = order["barcode"].astype(str).str.strip().values
    else:
        X_df = pd.read_csv(features_csv, index_col=0)
        X_df.index = X_df.index.astype(str).str.strip()

    missing_cols = [c for c in KEEP_FEATURES if c not in X_df.columns]
    if missing_cols:
        raise ValueError(
            f"--features is missing required columns {missing_cols}. "
            f"Columns found: {list(X_df.columns)}"
        )
    X_df = X_df[KEEP_FEATURES].copy()
    feature_names = list(X_df.columns)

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

    sub = sub.replace({"NA": np.nan, "nan": np.nan, "": np.nan, "Not Available": np.nan})
    y_series = pd.Series(sub.values, index=bc.values)
    y_series = y_series[~y_series.index.duplicated(keep="first")]

    # ---- align on barcode
    common = X_df.index.intersection(y_series.dropna().index)
    if len(common) == 0:
        raise ValueError(
            "No barcodes matched between features and labels.\n"
            f"  example feature barcodes: {list(X_df.index[:3])}\n"
            f"  example label barcodes  : {list(y_series.index[:3])}\n"
            "Check that both use the same 16-character format (e.g. TCGA-BH-A18H-01A)."
        )
    if len(common) < len(X_df):
        print(f"[info] {len(X_df) - len(common)} of {len(X_df)} feature patients had no "
              f"usable label and were dropped.")

    X_df = X_df.loc[common]
    y_raw = y_series.loc[common]

    # ---- drop Normal-like BEFORE encoding y, so it never enters any split
    keep_mask = y_raw != NORMAL_LABEL
    n_dropped = int((~keep_mask).sum())
    if n_dropped:
        print(f"[info] dropping {n_dropped} PAM50 '{NORMAL_LABEL}' patients "
              f"to match the 4-class protocol.")
    X_df = X_df.loc[keep_mask]
    y_raw = y_raw.loc[keep_mask]

    # ---- collapse rare categories BEFORE encoding, so the skew/n=1 problem
    # never reaches TabPFN or SHAP in the first place (see NOTE ON
    # RARE-CATEGORY COLLAPSING in the module docstring for why this matters).
    for col in COLLAPSE_RARE_CATEGORIES:
        if col not in X_df.columns:
            continue
        collapsed, info = collapse_rare_categories(
            X_df[col].astype(str).str.strip(), min_category_count
        )
        if info["collapsed"]:
            details = ", ".join(f"{cat} (n={n})" for cat, n in info["collapsed"])
            print(f"[info] collapsing rare '{col}' categories into "
                  f"'{OTHER_LABEL}' (threshold={min_category_count}): {details}")
        X_df[col] = collapsed

    # ---- ordinal-encode categorical columns (ER/PR/HER2/Race, post-collapse)
    category_maps = {}
    for col in feature_names:
        if not pd.api.types.is_numeric_dtype(X_df[col]):
            X_df[col] = X_df[col].astype(str).str.strip()
            codes, uniques = pd.factorize(X_df[col], sort=True)
            X_df[col] = codes.astype(float)
            category_maps[col] = {i: label for i, label in enumerate(uniques)}

    le = LabelEncoder()
    y = le.fit_transform(y_raw.astype(str))
    print(f"Aligned: {X_df.shape[0]} patients x {X_df.shape[1]} features "
          f"({', '.join(feature_names)}), {len(le.classes_)} classes: {list(le.classes_)}")
    print("Class counts:", dict(zip(le.classes_, np.bincount(y).tolist())))
    return X_df.values.astype(float), y, le, X_df.index, feature_names, category_maps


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

    try:
        auroc = roc_auc_score(y, oof_prob, multi_class="ovr", average="macro")
    except Exception as e:
        auroc = float("nan")
        print("AUROC could not be computed:", e)

    print("\nOut-of-fold summary (CLI-reduced -> PAM50)")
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
    ax.set_title("CLI-reduced -> PAM50: Confusion Matrix (row-normalized)")
    for i in range(n_classes):
        for j in range(n_classes):
            ax.text(j, i, f"{cm_norm[i,j]:.2f}", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(f"{outdir}/cli_reduced_confusion_matrix.png", dpi=200)
    plt.close(fig)

    # Figure 2: per-class F1 bar chart
    per_class_f1 = f1_score(y, oof_pred, average=None)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(le.classes_, per_class_f1, color="steelblue", edgecolor="black", alpha=0.85)
    ax.set_ylim(0, 1); ax.set_ylabel("F1 score")
    ax.set_title("CLI-reduced -> PAM50: Per-class F1")
    for i, v in enumerate(per_class_f1):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout(); fig.savefig(f"{outdir}/cli_reduced_per_class_f1.png", dpi=200)
    plt.close(fig)

    # Figure 3: per-fold metric stability
    folds = [m[0] for m in fold_metrics]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(folds, [m[1] for m in fold_metrics], "o-", label="accuracy")
    ax.plot(folds, [m[2] for m in fold_metrics], "s-", label="balanced acc")
    ax.plot(folds, [m[3] for m in fold_metrics], "^-", label="macro F1")
    ax.set_xlabel("fold"); ax.set_ylabel("score"); ax.set_ylim(0, 1)
    ax.set_title("CLI-reduced -> PAM50: per-fold stability"); ax.legend()
    ax.set_xticks(folds)
    fig.tight_layout(); fig.savefig(f"{outdir}/cli_reduced_fold_stability.png", dpi=200)
    plt.close(fig)

    pd.DataFrame(fold_metrics, columns=["fold", "accuracy", "balanced_acc", "macro_f1"]).to_csv(
        f"{outdir}/cli_reduced_fold_metrics.csv", index=False)
    pd.DataFrame([{
        "accuracy": overall_acc, "balanced_acc": overall_bacc,
        "macro_f1": overall_mf1, "weighted_f1": overall_wf1, "macro_auroc": auroc
    }]).to_csv(f"{outdir}/cli_reduced_overall_metrics.csv", index=False)

    print(f"\nFigures + metrics saved to {outdir}/")

    return {
        "accuracy": overall_acc, "balanced_acc": overall_bacc,
        "macro_f1": overall_mf1, "weighted_f1": overall_wf1, "macro_auroc": auroc
    }


def run_multiseed(X, y, le, backend, seeds, n_splits, outdir):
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
    df.to_csv(f"{outdir}/cli_reduced_multiseed_metrics.csv", index=False)

    metric_cols = ["accuracy", "balanced_acc", "macro_f1", "weighted_f1", "macro_auroc"]
    means = df[metric_cols].mean()
    stds = df[metric_cols].std()

    print(f"\nMulti-seed summary over {len(seeds)} seeds ({seeds})")
    for m in metric_cols:
        print(f"  {m:14s}: {means[m]:.3f} +/- {stds[m]:.3f}")

    pd.DataFrame([{**{"n_seeds": len(seeds)},
                   **{f"{m}_mean": means[m] for m in metric_cols},
                   **{f"{m}_std": stds[m] for m in metric_cols}}]).to_csv(
        f"{outdir}/cli_reduced_multiseed_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(seeds))
    markers = ["o", "s", "^", "D", "v"]
    for i, m in enumerate(metric_cols):
        ax.plot(x, df[m].values, marker=markers[i % len(markers)], label=m)
        ax.hlines(means[m], x[0], x[-1], linestyles="dashed", alpha=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in seeds])
    ax.set_xlabel("seed"); ax.set_ylabel("score"); ax.set_ylim(0, 1)
    ax.set_title("CLI-reduced -> PAM50: multi-seed stability (dashed = mean)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{outdir}/cli_reduced_multiseed_stability.png", dpi=200)
    plt.close(fig)

    print(f"Multi-seed figure + tables saved to {outdir}/")
    return df


def run_shap_analysis(X, y, le, feature_names, category_maps, backend, outdir,
                      seed=404, test_size=0.2, background_size=100, n_test_explain=120):
    """SHAP analysis via KernelExplainer (TabPFN is a black box: no tree
    structure, no gradient access through the client API). Fit ONCE on a
    train split, explained on a held-out test split, same protocol as the
    full-feature CLI script's SHAP analysis (kept identical so the two are
    comparable)."""
    import shap

    print(f"\n=== SHAP analysis (single train/test split, seed={seed}) ===")
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    print(f"  train: {X_tr.shape[0]} patients, test (to explain): {X_te.shape[0]} patients")

    clf = get_classifier(backend)
    clf.fit(X_tr, y_tr)

    pred = clf.predict(X_te)
    acc = accuracy_score(y_te, pred)
    bacc = balanced_accuracy_score(y_te, pred)
    print(f"  held-out split check: acc={acc:.3f}  balanced_acc={bacc:.3f} "
          f"(sanity check only, NOT the headline CV result above)")

    rng = np.random.RandomState(seed)
    bg_idx = rng.choice(X_tr.shape[0], size=min(background_size, X_tr.shape[0]), replace=False)
    background = X_tr[bg_idx]

    if X_te.shape[0] > n_test_explain:
        ex_idx = rng.choice(X_te.shape[0], size=n_test_explain, replace=False)
        X_explain = X_te[ex_idx]
    else:
        X_explain = X_te

    def predict_proba_fn(data):
        return clf.predict_proba(data)

    explainer = shap.KernelExplainer(predict_proba_fn, background)
    shap_values = explainer.shap_values(X_explain, nsamples="auto")
    if isinstance(shap_values, list):
        sv = np.stack(shap_values, axis=0)
    else:
        sv = np.asarray(shap_values)
        if sv.ndim == 3 and sv.shape[-1] == len(le.classes_):
            sv = np.moveaxis(sv, -1, 0)

    os.makedirs(outdir, exist_ok=True)
    display_names = list(feature_names)

    # Figure A: global mean |SHAP| importance, averaged across classes
    mean_abs_sv = np.mean(np.abs(sv), axis=(0, 1))
    order = np.argsort(mean_abs_sv)[::-1]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh([display_names[i] for i in order][::-1], mean_abs_sv[order][::-1],
            color="seagreen", edgecolor="black", alpha=0.85)
    ax.set_xlabel("mean |SHAP value| (avg over classes)")
    ax.set_title("CLI-reduced -> PAM50: global feature importance (SHAP)")
    fig.tight_layout(); fig.savefig(f"{outdir}/cli_reduced_shap_global_importance.png", dpi=200)
    plt.close(fig)

    # Figure B: per-class mean |SHAP| importance (grouped bar chart)
    n_classes = len(le.classes_)
    per_class_mean_abs = np.mean(np.abs(sv), axis=1)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bar_w = 0.8 / n_classes
    x = np.arange(len(feature_names))
    for ci in range(n_classes):
        ax.bar(x + ci * bar_w, per_class_mean_abs[ci], width=bar_w, label=le.classes_[ci])
    ax.set_xticks(x + bar_w * (n_classes - 1) / 2)
    ax.set_xticklabels(display_names, rotation=45, ha="right")
    ax.set_ylabel("mean |SHAP value|")
    ax.set_title("CLI-reduced -> PAM50: per-class feature importance (SHAP)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{outdir}/cli_reduced_shap_per_class_importance.png", dpi=200)
    plt.close(fig)

    # Figure C: SHAP summary/beeswarm for the most SHAP-influential class
    top_class_idx = int(np.argmax(np.mean(per_class_mean_abs, axis=1)))
    try:
        fig = plt.figure(figsize=(7, 4))
        shap.summary_plot(sv[top_class_idx], X_explain, feature_names=display_names,
                          show=False, plot_size=None)
        plt.title(f"CLI-reduced -> PAM50: SHAP summary, class = {le.classes_[top_class_idx]}")
        plt.tight_layout()
        plt.savefig(f"{outdir}/cli_reduced_shap_summary_{le.classes_[top_class_idx]}.png", dpi=200)
        plt.close(fig)
    except Exception as e:
        print(f"  [warn] shap.summary_plot failed ({e}); skipping beeswarm figure, "
              f"bar-chart figures above are unaffected.")

    np.save(f"{outdir}/cli_reduced_shap_values.npy", sv)
    pd.DataFrame(X_explain, columns=feature_names).to_csv(
        f"{outdir}/cli_reduced_shap_explained_rows.csv", index=False)

    map_rows = []
    for col, mapping in category_maps.items():
        for code, label in mapping.items():
            map_rows.append({"feature": col, "code": code, "original_label": label})
    if map_rows:
        pd.DataFrame(map_rows).to_csv(f"{outdir}/cli_reduced_category_mapping.csv", index=False)

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs_sv
    }).sort_values("mean_abs_shap", ascending=False)
    importance_df.to_csv(f"{outdir}/cli_reduced_shap_importance_ranked.csv", index=False)

    print("\nSHAP global importance ranking (mean |SHAP|, avg over classes):")
    print(importance_df.to_string(index=False))
    print(f"\nSHAP figures + tables saved to {outdir}/")
    return importance_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--patient-order", default=None,
                    help="Index-to-barcode map written by build_patient_network.py "
                         "(X_patient_order.csv, columns: index, barcode). Pass this "
                         "when --features has no barcode column of its own; omit it "
                         "if --features already has the barcode as column 0.")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--barcode-col", default="sample",
                    help="Name of the barcode column in the labels file.")
    ap.add_argument("--subtype-col", default="paper_BRCA_Subtype_PAM50",
                    help="Name of the PAM50 subtype column in the labels file.")
    ap.add_argument("--backend", choices=["client", "local"], default="client")
    ap.add_argument("--outdir", default="tabpfn_cli_reduced_1_out")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="If given, also repeat the full CV across these seeds "
                         "and report mean +/- std plus a multi-seed stability figure.")
    ap.add_argument("--no-shap", action="store_true",
                    help="Skip the SHAP feature-importance analysis.")
    ap.add_argument("--shap-background-size", type=int, default=100)
    ap.add_argument("--shap-test-size", type=int, default=120)
    ap.add_argument("--min-category-count", type=int, default=DEFAULT_MIN_CATEGORY_COUNT,
                    help="Categories in COLLAPSE_RARE_CATEGORIES columns (currently: "
                         f"{COLLAPSE_RARE_CATEGORIES}) with fewer than this many patients "
                         "get merged into a single 'Other' bucket before encoding/SHAP. "
                         f"Default: {DEFAULT_MIN_CATEGORY_COUNT}.")
    args = ap.parse_args()

    X, y, le, barcodes, feature_names, category_maps = load_and_align(
        args.features, args.labels, args.barcode_col, args.subtype_col,
        patient_order_csv=args.patient_order,
        min_category_count=args.min_category_count
    )

    oof_pred, oof_prob, fold_metrics = run_cv(X, y, le, args.backend, n_splits=args.folds)
    summarize(y, oof_pred, oof_prob, le, fold_metrics, args.outdir)

    if args.seeds:
        run_multiseed(X, y, le, args.backend, args.seeds, args.folds, args.outdir)

    if not args.no_shap:
        run_shap_analysis(X, y, le, feature_names, category_maps, args.backend, args.outdir,
                          background_size=args.shap_background_size,
                          n_test_explain=args.shap_test_size)


if __name__ == "__main__":
    main()

