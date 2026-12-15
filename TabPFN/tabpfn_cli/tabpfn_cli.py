#!/usr/bin/env python
# coding: utf-8

# In[ ]:


"""
TabPFN for CLI data:

Single-modality baseline:
    X = clinical feature table  (patients x clinical fields)
    y = PAM50 subtype label
    -> TabPFN classifier -> cross-validated metrics + figures
    -> SHAP values on top, to see which fields matter and how

Inputs:

  --features cli_features.csv
        As written by build_patient_network.py / prep_cli_features.py: row
        order fixed and 0-indexed, NO barcode column. The 7 cleaned clinical
        fields (current run): ER_Status, PR_Status, HER2_Status, Age,
        Menopause_Status, Tumor_Stage, Race. Missing values are already
        encoded as the explicit string "Missing" (categorical imputation,
        not dropped patients), so no further NA handling is needed here.
        Age is the only numeric column; everything else is categorical text.


  --patient-order cli_patient_order.csv
        The index-to-barcode map written alongside cli_features.csv (columns:
        index, barcode). Required unless --features already has barcodes as
        its row index. Used to attach the correct barcode to each row of
        --features before anything else happens.

  --labels TCGA-BRCA_clinical_metadata.csv
        Same clinical metadata table used for the COE baseline. Barcode and
        subtype columns are selected BY NAME:
            --barcode-col  (default: sample)
            --subtype-col  (default: paper_BRCA_Subtype_PAM50)

  NOTE ON CLASSES: same as COE, this is a 4-class problem (LumA, LumB, Basal,
  Her2), Normal-like was already removed during retrieval.

  NOTE ON CATEGORICAL ENCODING: The 6
  categorical columns are ordinal-encoded here (each unique string ->
  integer code), and the mapping is saved to cli_category_mapping.csv so
  the SHAP plots can be read back in plain language instead of raw codes.
  This is the same as one-hot encoding but keeps the feature count
  at 7 (matching what was reported for the clinical table), and TabPFN's
  attention-based fitting does not assume false ordinality the way, say, a
  linear model would.

  NOTE ON RARE-CATEGORY COLLAPSING: see tabpfn_cli_reduced_1 for reasoning
    - Race: AMERICAN INDIAN OR ALASKA NATIVE has exactly 1 patient. No model
      can learn anything real from a single observation
    - Tumor_Stage: fragmented into 13 categories with a long thin tail
      (Stage III n=2, Stage IB n=6, Stage II n=6, Missing n=11, Stage X
      n=13). 
Collapsing happens BEFORE encoding, so the same cleaned values are
  used for both TabPFN training and the SHAP explanation, not just for SHAP.


USAGE:
  # Raw build_patient_network.py / prep_cli_features.py output:
  python tabpfn_cli.py --features cli_features.csv --patient-order cli_patient_order.csv --labels TCGA-BRCA_clinical_metadata.csv --backend client

  # Multi-seed robustness analysis:
  python tabpfn_cli.py --features cli_features.csv --patient-order cli_patient_order.csv --labels TCGA-BRCA_clinical_metadata.csv --backend client --seeds 404 0 1 7 42

  # Skip the SHAP analysis (it adds extra TabPFN predict calls; turn off if
  # you just want the baseline metrics quickly):
  python tabpfn_cli_baseline.py --features cli_features.csv --patient-order cli_patient_order.csv --labels TCGA-BRCA_clinical_metadata.csv --backend client --no-shap

  # change the rare-category threshold (default 30 patients minimum):
  python tabpfn_cli.py --features cli_features.csv --patient-order cli_patient_order.csv --labels TCGA-BRCA_clinical_metadata.csv --backend client --min-category-count 50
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

# Columns to rare-category-collapse before encoding. See NOTE ON
# RARE-CATEGORY COLLAPSING in the module docstring for why ONLY these two
# (and not ER/PR/HER2/Menopause) were judged to need it.
COLLAPSE_RARE_CATEGORIES = ["Race", "Tumor_Stage"]
OTHER_LABEL = "Other"
DEFAULT_MIN_CATEGORY_COUNT = 30


def collapse_rare_categories(series, min_count, other_label=OTHER_LABEL):
    """Merge any category with fewer than min_count occurrences into a single
    other_label bucket. Prevents a near-singleton or heavily fragmented
    category (e.g. n=1 Race "AMERICAN INDIAN OR ALASKA NATIVE", or
    Tumor_Stage's long thin tail) from being treated by TabPFN/SHAP as a
    confident predictor based on essentially no data. Returns
    (collapsed_series, info_dict) recording exactly what got merged.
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
    """Load CLI features + PAM50 labels, align on barcode, collapse rare
    categories, encode labels.

    Also ordinal-encodes the categorical clinical columns (TabPFN needs
    numeric input), keeping a human-readable mapping for SHAP plots later.

    Features: barcode is normally the (blank-header) first column -> index.
              build_patient_network.py / prep_cli_features.py instead write
              X_features.csv with NO barcode column at all (row order fixed
              and 0-indexed), keeping the index-to-barcode map in a separate
              X_patient_order.csv. If patient_order_csv is given, that map is
              used to attach the correct barcode to each row here.
    Labels  : may be the full clinical metadata table; barcode and subtype
              columns are selected BY NAME, with positional fallback.

    Returns: X (float array), y (int array), le (LabelEncoder for y),
             barcodes, feature_names, category_maps (dict: col -> {code: label})
    """
    # features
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

    feature_names = list(X_df.columns)

    # labels: pick barcode + subtype columns by name, else by position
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

    # align on barcode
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

    # ---- collapse rare categories BEFORE encoding, so a near-singleton or
    # fragmented category never reaches TabPFN or SHAP and gets treated as a
    # confident predictor based on no real statistical support (see NOTE ON
    # RARE-CATEGORY COLLAPSING in the module docstring).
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

    # ordinal-encode categorical columns, leave numeric columns as-is.
    # "Missing" is just another category here (it was already imputed this
    # way upstream, not something this script needs to handle specially).
    category_maps = {}
    for col in feature_names:
        if not pd.api.types.is_numeric_dtype(X_df[col]):
            X_df[col] = X_df[col].astype(str).str.strip()
            codes, uniques = pd.factorize(X_df[col], sort=True)
            X_df[col] = codes.astype(float)
            category_maps[col] = {i: label for i, label in enumerate(uniques)}

    le = LabelEncoder()
    y = le.fit_transform(y_raw.astype(str))
    print(f"Aligned: {X_df.shape[0]} patients x {X_df.shape[1]} features, "
          f"{len(le.classes_)} classes: {list(le.classes_)}")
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

    print("\nOut-of-fold summary (CLI -> PAM50)")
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
    ax.set_title("CLI -> PAM50: Confusion Matrix (row-normalized)")
    for i in range(n_classes):
        for j in range(n_classes):
            ax.text(j, i, f"{cm_norm[i,j]:.2f}", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(f"{outdir}/cli_confusion_matrix.png", dpi=200)
    plt.close(fig)

    # Figure 2: per-class F1 bar chart
    per_class_f1 = f1_score(y, oof_pred, average=None)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(le.classes_, per_class_f1, color="steelblue", edgecolor="black", alpha=0.85)
    ax.set_ylim(0, 1); ax.set_ylabel("F1 score")
    ax.set_title("CLI -> PAM50: Per-class F1")
    for i, v in enumerate(per_class_f1):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout(); fig.savefig(f"{outdir}/cli_per_class_f1.png", dpi=200)
    plt.close(fig)

    # Figure 3: per-fold metric stability
    folds = [m[0] for m in fold_metrics]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(folds, [m[1] for m in fold_metrics], "o-", label="accuracy")
    ax.plot(folds, [m[2] for m in fold_metrics], "s-", label="balanced acc")
    ax.plot(folds, [m[3] for m in fold_metrics], "^-", label="macro F1")
    ax.set_xlabel("fold"); ax.set_ylabel("score"); ax.set_ylim(0, 1)
    ax.set_title("CLI -> PAM50: per-fold stability"); ax.legend()
    ax.set_xticks(folds)
    fig.tight_layout(); fig.savefig(f"{outdir}/cli_fold_stability.png", dpi=200)
    plt.close(fig)

    pd.DataFrame(fold_metrics, columns=["fold", "accuracy", "balanced_acc", "macro_f1"]).to_csv(
        f"{outdir}/cli_fold_metrics.csv", index=False)
    pd.DataFrame([{
        "accuracy": overall_acc, "balanced_acc": overall_bacc,
        "macro_f1": overall_mf1, "weighted_f1": overall_wf1, "macro_auroc": auroc
    }]).to_csv(f"{outdir}/cli_overall_metrics.csv", index=False)

    print(f"\nFigures + metrics saved to {outdir}/")

    return {
        "accuracy": overall_acc, "balanced_acc": overall_bacc,
        "macro_f1": overall_mf1, "weighted_f1": overall_wf1, "macro_auroc": auroc
    }


def run_multiseed(X, y, le, backend, seeds, n_splits, outdir):
    """Repeat the full stratified k-fold CV across several seeds, same as
    the COE script's multi-seed analysis."""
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
    df.to_csv(f"{outdir}/cli_multiseed_metrics.csv", index=False)

    metric_cols = ["accuracy", "balanced_acc", "macro_f1", "weighted_f1", "macro_auroc"]
    means = df[metric_cols].mean()
    stds = df[metric_cols].std()

    print(f"\nMulti-seed summary over {len(seeds)} seeds ({seeds})")
    for m in metric_cols:
        print(f"  {m:14s}: {means[m]:.3f} +/- {stds[m]:.3f}")

    pd.DataFrame([{**{"n_seeds": len(seeds)},
                   **{f"{m}_mean": means[m] for m in metric_cols},
                   **{f"{m}_std": stds[m] for m in metric_cols}}]).to_csv(
        f"{outdir}/cli_multiseed_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(seeds))
    markers = ["o", "s", "^", "D", "v"]
    for i, m in enumerate(metric_cols):
        ax.plot(x, df[m].values, marker=markers[i % len(markers)], label=m)
        ax.hlines(means[m], x[0], x[-1], linestyles="dashed", alpha=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in seeds])
    ax.set_xlabel("seed"); ax.set_ylabel("score"); ax.set_ylim(0, 1)
    ax.set_title("CLI -> PAM50: multi-seed stability (dashed = mean)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{outdir}/cli_multiseed_stability.png", dpi=200)
    plt.close(fig)

    print(f"Multi-seed figure + tables saved to {outdir}/")
    return df


def run_shap_analysis(X, y, le, feature_names, category_maps, backend, outdir,
                      seed=404, test_size=0.2, background_size=100, n_test_explain=120):
    """SHAP analysis of the clinical features, using KernelExplainer since
    TabPFN is a black-box (no tree structure, no gradient access through the
    client API), and using predict_proba as the model function so SHAP
    explains class probabilities directly.

    Because TabPFN re-fits in-context on every predict call and SHAP's
    KernelExplainer needs MANY model evaluations (one per coalition sample,
    per background-perturbation), this is fit ONCE on a train split and
    explained on a held-out test split, NOT inside the 5-fold CV loop. Doing
    it per-fold would multiply the number of TabPFN calls by n_splits and
    make the --backend client run very slow / costly. One train/test split
    is the standard way SHAP is reported for an expensive black-box model.

    """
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

    # background = small representative sample of the training set, used by
    # KernelExplainer to simulate "feature absent" for each coalition.
    rng = np.random.RandomState(seed)
    bg_idx = rng.choice(X_tr.shape[0], size=min(background_size, X_tr.shape[0]), replace=False)
    background = X_tr[bg_idx]

    # subsample the test set to explain, if it's larger than n_test_explain
    if X_te.shape[0] > n_test_explain:
        ex_idx = rng.choice(X_te.shape[0], size=n_test_explain, replace=False)
        X_explain = X_te[ex_idx]
    else:
        X_explain = X_te

    def predict_proba_fn(data):
        return clf.predict_proba(data)

    explainer = shap.KernelExplainer(predict_proba_fn, background)
    shap_values = explainer.shap_values(X_explain, nsamples="auto")
    # shap_values: list of arrays (one per class) OR a single 3D array,
    # depending on shap version -> normalize to a (n_classes, n_samples, n_features) array
    if isinstance(shap_values, list):
        sv = np.stack(shap_values, axis=0)
    else:
        sv = np.asarray(shap_values)
        if sv.ndim == 3 and sv.shape[-1] == len(le.classes_):
            sv = np.moveaxis(sv, -1, 0)  # -> (n_classes, n_samples, n_features)

    os.makedirs(outdir, exist_ok=True)

    # readable feature labels for display, e.g. "ER_Status" stays as-is
    # for Age (numeric), categorical columns get a note that codes map to
    # the saved cli_category_mapping.csv
    display_names = list(feature_names)

    # Figure A: global mean |SHAP| importance, averaged across classes
    mean_abs_sv = np.mean(np.abs(sv), axis=(0, 1))  # (n_features,)
    order = np.argsort(mean_abs_sv)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh([display_names[i] for i in order][::-1], mean_abs_sv[order][::-1],
            color="seagreen", edgecolor="black", alpha=0.85)
    ax.set_xlabel("mean |SHAP value| (avg over classes)")
    ax.set_title("CLI -> PAM50: global feature importance (SHAP)")
    fig.tight_layout(); fig.savefig(f"{outdir}/cli_shap_global_importance.png", dpi=200)
    plt.close(fig)

    # Figure B: per-class mean |SHAP| importance (grouped bar chart), so you
    # can see e.g. whether HER2_Status matters mainly for the Her2 class
    n_classes = len(le.classes_)
    per_class_mean_abs = np.mean(np.abs(sv), axis=1)  # (n_classes, n_features)
    fig, ax = plt.subplots(figsize=(8, 5))
    bar_w = 0.8 / n_classes
    x = np.arange(len(feature_names))
    for ci in range(n_classes):
        ax.bar(x + ci * bar_w, per_class_mean_abs[ci],
               width=bar_w, label=le.classes_[ci])
    ax.set_xticks(x + bar_w * (n_classes - 1) / 2)
    ax.set_xticklabels(display_names, rotation=45, ha="right")
    ax.set_ylabel("mean |SHAP value|")
    ax.set_title("CLI -> PAM50: per-class feature importance (SHAP)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{outdir}/cli_shap_per_class_importance.png", dpi=200)
    plt.close(fig)

    # Figure C: SHAP summary/beeswarm-style plot using shap's own plotting,
    # for the single class with the largest mean |SHAP| signal overall
    # (most informative single-class view; full per-class beeswarms for every
    # class would be 4 near-identical-looking figures).
    top_class_idx = int(np.argmax(np.mean(per_class_mean_abs, axis=1)))
    try:
        fig = plt.figure(figsize=(7, 5))
        shap.summary_plot(sv[top_class_idx], X_explain, feature_names=display_names,
                          show=False, plot_size=None)
        plt.title(f"CLI -> PAM50: SHAP summary, class = {le.classes_[top_class_idx]}")
        plt.tight_layout()
        plt.savefig(f"{outdir}/cli_shap_summary_{le.classes_[top_class_idx]}.png", dpi=200)
        plt.close(fig)
    except Exception as e:
        print(f"  [warn] shap.summary_plot failed ({e}); skipping beeswarm figure, "
              f"bar-chart figures above are unaffected.")

    # save raw SHAP values + the category mapping so codes can be read back
    # in plain language later without re-running TabPFN
    np.save(f"{outdir}/cli_shap_values.npy", sv)
    pd.DataFrame(X_explain, columns=feature_names).to_csv(
        f"{outdir}/cli_shap_explained_rows.csv", index=False)

    map_rows = []
    for col, mapping in category_maps.items():
        for code, label in mapping.items():
            map_rows.append({"feature": col, "code": code, "original_label": label})
    if map_rows:
        pd.DataFrame(map_rows).to_csv(f"{outdir}/cli_category_mapping.csv", index=False)

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs_sv
    }).sort_values("mean_abs_shap", ascending=False)
    importance_df.to_csv(f"{outdir}/cli_shap_importance_ranked.csv", index=False)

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
    ap.add_argument("--outdir", default="tabpfn_cli_out")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="If given, also repeat the full CV across these seeds "
                         "and report mean +/- std plus a multi-seed stability figure.")
    ap.add_argument("--no-shap", action="store_true",
                    help="Skip the SHAP feature-importance analysis (it adds extra "
                         "TabPFN predict calls outside the main CV loop).")
    ap.add_argument("--shap-background-size", type=int, default=100,
                    help="Number of training patients used as the SHAP background set.")
    ap.add_argument("--shap-test-size", type=int, default=120,
                    help="Number of held-out test patients to explain with SHAP "
                         "(subsampled if the test split is larger than this).")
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

