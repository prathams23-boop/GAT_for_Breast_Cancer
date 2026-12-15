# Breast Cancer Classification

Multi-omics PAM50 subtype classification of TCGA-BRCA tumours (Basal, Her2, LumA, LumB), following the MOGAT framework: one patient-similarity graph per omics modality, to be integrated by graph attention networks. This repository holds the patient-network construction code and the single-modality baselines (regularised logistic regression, XGBoost, CatBoost, TabPFN) that the graph models will be measured against.

Co-expression inputs (module eigengenes, hub genes, VST expression) come from the WGCNA pipelines in [Gene_Expression_Data_Analysis](https://github.com/prathams23-boop/Gene_Expression_Data_Analysis). Work carried out at the International Institute of Information Technology (IIIT), Hyderabad, under the supervision of Prof. Nita Parekh.

## Task and labels

- Label: `paper_BRCA_Subtype_PAM50` from `TCGA-BRCA_clinical_metadata.csv`, matched on the 16-character sample barcode. "Normal" is dropped, leaving four classes.
- Class imbalance: LumA is over half of every cohort, so the majority-class floor and macro F1 are always reported alongside accuracy.

## Modalities

| Tag | Features | Similarity metric in the patient network |
| --- | --- | --- |
| `cli` | 7 clinical fields (ER, PR, HER2 status, age, menopause, stage, race) | Gower |
| `coe` | WGCNA module eigengenes (mRNA; `lnccoe` lncRNA, `mircoe` miRNA) | Pearson |
| `exp` | mRNA VST expression | Pearson |
| `lnc` | lncRNA expression | Pearson |
| `mir` | miRNA expression | Pearson |
| `mut` | binary gene-level somatic mutation matrix | Jaccard |
| `met` | DNA methylation beta values | Pearson |
| `cna` | copy number alteration | Pearson |

## Patient networks

- TBD

## Single-modality baselines

Every baseline uses the same protocol, so modalities are comparable:

1. Align features to labels by barcode, drop Normal, label-encode.
2. Stratified 80/20 train/test split; scaling, feature selection and tuning fitted on the training part only.
3. Majority-class floor, then L2, L1 and elastic-net multinomial logistic regression (`LogisticRegressionCV`, saga, macro F1).
4. XGBoost (`multi:softprob`): randomised search (50 iterations) for wide modalities or full grid search for small ones, 3-fold stratified CV on macro F1, early stopping on a validation slice of the training data.
5. Stability: stratified 5-fold out-of-fold evaluation repeated over seeds 404, 0, 1, 7 and 42, reported as mean and standard deviation.
6. TabPFN (hosted client or local) under the same 5-fold, multi-seed protocol, with top-k selection (chi-squared for binary features, ANOVA F for continuous) refitted inside each training fold.
7. SHAP for the clinical models (TreeExplainer for XGBoost, KernelExplainer for TabPFN).

Metrics: accuracy, balanced accuracy, macro and weighted F1, macro one-vs-rest AUROC, per-class report, row-normalised confusion matrix.


## Not yet included

- SNV: baselines on the complete mutation matrix and on the curated nonsynonymous, recurrent, DEG-restricted mutation matrix; patient network on the updated matrix.
- Methylation: baselines and patient network for the methylation modality.
- CNA: data preparation, baselines and patient network.
- Graph attention models: per-modality GAT models and the integrated multi-modality model.
- External validation on METABRIC for the transferable modalities.