# prepping the coexpression data (module eigengenes) for patient similarity networks
# taking signed network as the final one (following MOGAT)

library(WGCNA)
library(tidyverse)
library(gplots)
library(ggplot2)
library(ggpubr)
library(VennDiagram)
library(dplyr)
library(dendextend)
library(gplots)
library(ggplot2)
library(ggpubr)
library(VennDiagram)
library(dplyr)
library(GO.db)
library(DESeq2)
library(genefilter)
library(clusterProfiler)

# Load tumor data 

tumor_data <- read.csv("C:/Users/Pratham Shah/Downloads/IIITH/TCGA_BRCA_Data_Run02/TCGA-BRCA_protein_coding_tumor.csv",
                       row.names = 1,
                       check.names = FALSE)

normal_data <- read.csv("C:/Users/Pratham Shah/Downloads/IIITH/TCGA_BRCA_Data_Run02/TCGA-BRCA_protein_coding_normal.csv",
                        row.names = 1,
                        check.names = FALSE)

# The first row of these CSVs is gene_name, which was column 2 in the
# extraction script. After row.names=1 takes ensembl_id as rownames,
# gene_name becomes the first data column. We need to drop it before
# passing numeric data to DESeq2.
# Save the gene name mapping first, then drop that column.

gene_name_map <- data.frame(
  ensembl_id = rownames(tumor_data),
  gene_name  = tumor_data[, 1],
  stringsAsFactors = FALSE
)

tumor_data  <- tumor_data[, -1]   # drop gene_name column
normal_data <- normal_data[, -1]  # drop gene_name column

dim(tumor_data)
dim(normal_data)

# viewing the first 5 rows and columns
# and seeing column names
tumor_data[1:5, 1:5]
colnames(tumor_data)[1:5]
normal_data[1:5, 1:5]
colnames(normal_data)[1:5]


# differential expression analysis

# 1 - build combined matrix and metadata
combined_counts <- cbind(tumor_data, normal_data)

metadata_combined <- data.frame(
  Sample    = c(colnames(tumor_data), colnames(normal_data)),
  Condition = c(rep("Tumor",  ncol(tumor_data)),
                rep("Normal", ncol(normal_data)))
)
rownames(metadata_combined) <- metadata_combined$Sample
metadata_combined$Condition  <- factor(metadata_combined$Condition,
                                       levels = c("Normal", "Tumor"))

# safety check
all(colnames(combined_counts) == metadata_combined$Sample)
# must return TRUE

# 2 - build DESeqDataSet with full design
dds_combined <- DESeqDataSetFromMatrix(
  countData = round(combined_counts),
  colData   = metadata_combined,
  design    = ~Condition
)

# 3 - run DE analysis
dds_combined <- DESeq(dds_combined)

# 4 - extract results: Tumor vs Normal
# lfcThreshold=1 means we require at least 2-fold change
de_results <- results(dds_combined,
                      contrast      = c("Condition", "Tumor", "Normal"),
                      alpha         = 0.05)

summary(de_results)

# 5 - filter to significant DEGs
# padj < 0.05 and absolute log2FC >= 1
de_results_df <- as.data.frame(de_results)
de_results_df <- de_results_df[!is.na(de_results_df$padj), ]

sig_degs <- rownames(de_results_df[
  de_results_df$padj < 0.05 & abs(de_results_df$log2FoldChange) >= 1, 
])

cat("Number of significant DEGs:", length(sig_degs), "\n")

# save the full DE results table for reference
write.csv(de_results_df, "TCGA-BRCA_DE_results_tumor_vs_normal.csv")
write.csv(data.frame(ensembl_id = sig_degs), "TCGA-BRCA_sig_DEGs_list.csv",
          row.names = FALSE)


# NORMALISE WITH DESeq2 (separately, design=~1, for downstream VST)
# We normalise each tissue type independently for WGCNA, using only the DEG set


# 1 - create metadata tables for each tissue separately
metadata_tumor <- data.frame(
  Sample    = colnames(tumor_data),
  Condition = rep("Tumor", ncol(tumor_data))
)
rownames(metadata_tumor) <- metadata_tumor$Sample

metadata_normal <- data.frame(
  Sample    = colnames(normal_data),
  Condition = rep("Normal", ncol(normal_data))
)
rownames(metadata_normal) <- metadata_normal$Sample

all(colnames(tumor_data)  == metadata_tumor$Sample)
# must return TRUE
all(colnames(normal_data) == metadata_normal$Sample)
# must return TRUE

# 2 - subset both matrices to DEGs only before building the DESeq objects
tumor_deg  <- tumor_data[rownames(tumor_data)   %in% sig_degs, ]
normal_deg <- normal_data[rownames(normal_data) %in% sig_degs, ]

cat("DEGs present in tumor matrix: ",  nrow(tumor_deg),  "\n")
cat("DEGs present in normal matrix: ", nrow(normal_deg), "\n")

# 3 - run normalisation (design=~1: no group comparison, just size factor estimation)
dds_tumor <- DESeqDataSetFromMatrix(
  countData = round(tumor_deg),
  colData   = metadata_tumor,
  design    = ~1
)
dds_tumor <- DESeq(dds_tumor)
normalized_counts_tumor <- counts(dds_tumor, normalized = TRUE)

dds_normal <- DESeqDataSetFromMatrix(
  countData = round(normal_deg),
  colData   = metadata_normal,
  design    = ~1
)
dds_normal <- DESeq(dds_normal)
normalized_counts_normal <- counts(dds_normal, normalized = TRUE)


# applying VST and 
# filtering low-variance genes

vsd_tumor <- varianceStabilizingTransformation(dds_tumor)
vsd_normal <- varianceStabilizingTransformation(dds_normal)

# the DEG set is already biologically filtered
# just apply VST and use all DEGs

filtered_tumor  <- assay(vsd_tumor)
filtered_normal <- assay(vsd_normal)

# align to common genes (should already be identical but check anyway)
common_filtered_genes <- intersect(rownames(filtered_tumor), rownames(filtered_normal))
filtered_tumor  <- filtered_tumor[common_filtered_genes, ]
filtered_normal <- filtered_normal[common_filtered_genes, ]

dim(filtered_tumor)
dim(filtered_normal)
cat("Genes going into WGCNA:", nrow(filtered_tumor), "\n")

# choosing soft thresholding power

allowWGCNAThreads() # use multiple CPU cores

powers <- c(1:10, seq(from=10, to=20, by=2))

sft_tumor_signed <- pickSoftThreshold(
  t(filtered_tumor), # t is transpose
  powerVector = powers,
  networkType = "signed",
  verbose=5
)

sft_tumor_unsigned <- pickSoftThreshold(
  t(filtered_tumor), # t is transpose
  powerVector = powers,
  networkType = "unsigned",
  verbose=5
)


power_tumor_unsigned <- 4
power_tumor_signed <- 9


sft_normal_signed <- pickSoftThreshold(
  t(filtered_normal), # t is transpose
  powerVector = powers,
  networkType = "signed",
  verbose=5
)

sft_normal_unsigned <- pickSoftThreshold(
  t(filtered_normal), # t is transpose
  powerVector = powers,
  networkType = "unsigned",
  verbose=5
)

power_normal_signed_1 <- 14 # finalised
power_normal_signed_2 <- 16

power_normal_unsigned_1 <- 7 # finalised
power_normal_unsigned_2 <- 8


# scale independence and mean connectivity plots


# Set text scaling factor so plot labels are cleanly readable and don't overlap
cex1 <- 0.9



# Split the R graphics device into a 1-row, 2-column window for side-by-side plots
par(mfrow = c(2, 2))

# 1. Tumor Scale Independence Plot (unsigned)
plot(sft_tumor_unsigned$fitIndices[, 1],
     -sign(sft_tumor_unsigned$fitIndices[, 3]) * sft_tumor_unsigned$fitIndices[, 2],
     xlab = "Soft Threshold (power)",
     ylab = "Scale Free Topology Model Fit, signed R^2",
     type = "n",  # "n" sets up the empty grid boundaries without drawing dots
     main = "Scale independence (Tumor, Unsigned)")

# Populate the empty plot with the actual tested power numbers in red text
text(sft_tumor_unsigned$fitIndices[, 1],
     -sign(sft_tumor_unsigned$fitIndices[, 3]) * sft_tumor_unsigned$fitIndices[, 2],
     labels = powers, cex = cex1, col = "red")

# Draw the critical horizontal target line at R^2 = 0.90
abline(h = 0.9, col = "red")

# 1. Tumor Scale Independence Plot (signed)
plot(sft_tumor_signed$fitIndices[, 1],
     -sign(sft_tumor_signed$fitIndices[, 3]) * sft_tumor_signed$fitIndices[, 2],
     xlab = "Soft Threshold (power)",
     ylab = "Scale Free Topology Model Fit, signed R^2",
     type = "n",  # "n" sets up the empty grid boundaries without drawing dots
     main = "Scale independence (Tumor,Signed)")

# Populate the empty plot with the actual tested power numbers in red text
text(sft_tumor_signed$fitIndices[, 1],
     -sign(sft_tumor_signed$fitIndices[, 3]) * sft_tumor_signed$fitIndices[, 2],
     labels = powers, cex = cex1, col = "red")

# Draw the critical horizontal target line at R^2 = 0.90
abline(h = 0.9, col = "red")


# 2. Tumor Mean Connectivity Plot (unsigned)
plot(sft_tumor_unsigned$fitIndices[, 1],
     sft_tumor_unsigned$fitIndices[, 5], # Column 5 contains the mean connectivity (mean.k.)
     xlab = "Soft Threshold (power)",
     ylab = "Mean Connectivity",
     type = "n",
     main = "Mean connectivity (Tumor, Unsigned)")

# Populate the mean connectivity plot with the power numbers
text(sft_tumor_unsigned$fitIndices[, 1],
     sft_tumor_unsigned$fitIndices[, 5],
     labels = powers, cex = cex1, col = "red")

# 2. Tumor Mean Connectivity Plot (signed)
plot(sft_tumor_signed$fitIndices[, 1],
     sft_tumor_signed$fitIndices[, 5], # Column 5 contains the mean connectivity (mean.k.)
     xlab = "Soft Threshold (power)",
     ylab = "Mean Connectivity",
     type = "n",
     main = "Mean connectivity (Tumor, Signed)")

# Populate the mean connectivity plot with the power numbers
text(sft_tumor_signed$fitIndices[, 1],
     sft_tumor_signed$fitIndices[, 5],
     labels = powers, cex = cex1, col = "red")


# plots for normal tissue

# Reset the graphics layout for the normal tissue plots
par(mfrow = c(2, 2))

# 1. Normal Scale Independence Plot (unsigned)
plot(sft_normal_unsigned$fitIndices[, 1],
     -sign(sft_normal_unsigned$fitIndices[, 3]) * sft_normal_unsigned$fitIndices[, 2],
     xlab = "Soft Threshold (power)",
     ylab = "Scale Free Topology Model Fit, signed R^2",
     type = "n",
     main = "Scale independence (Normal, Unsigned)")


# Populate the plot with red numbers
text(sft_normal_unsigned$fitIndices[, 1],
     -sign(sft_normal_unsigned$fitIndices[, 3]) * sft_normal_unsigned$fitIndices[, 2],
     labels = powers, cex = cex1, col = "red")

# Draw the horizontal target line at R^2 = 0.90
abline(h = 0.9, col = "red")

# 1. Normal Scale Independence Plot (signed)
plot(sft_normal_signed$fitIndices[, 1],
     -sign(sft_normal_signed$fitIndices[, 3]) * sft_normal_signed$fitIndices[, 2],
     xlab = "Soft Threshold (power)",
     ylab = "Scale Free Topology Model Fit, signed R^2",
     type = "n",
     main = "Scale independence (Normal, Signed)")

# Populate the plot with red numbers
text(sft_normal_signed$fitIndices[, 1],
     -sign(sft_normal_signed$fitIndices[, 3]) * sft_normal_signed$fitIndices[, 2],
     labels = powers, cex = cex1, col = "red")

# Draw the horizontal target line at R^2 = 0.90
abline(h = 0.9, col = "red")


# 2. Normal Mean Connectivity Plot (unsigned)
plot(sft_normal_unsigned$fitIndices[, 1],
     sft_normal_unsigned$fitIndices[, 5],
     xlab = "Soft Threshold (power)",
     ylab = "Mean Connectivity",
     type = "n",
     main = "Mean connectivity (Normal, Unsigned)")

# Populate the mean connectivity plot with numbers
text(sft_normal_unsigned$fitIndices[, 1],
     sft_normal_unsigned$fitIndices[, 5],
     labels = powers, cex = cex1, col = "red")

# 2. Normal Mean Connectivity Plot (signed)
plot(sft_normal_signed$fitIndices[, 1],
     sft_normal_signed$fitIndices[, 5],
     xlab = "Soft Threshold (power)",
     ylab = "Mean Connectivity",
     type = "n",
     main = "Mean connectivity (Normal, Signed)")

# Populate the mean connectivity plot with numbers
text(sft_normal_signed$fitIndices[, 1],
     sft_normal_signed$fitIndices[, 5],
     labels = powers, cex = cex1, col = "red")





# CONSTRUCTING CO-EXPRESSION NETWORKS

library(WGCNA)
cor <- WGCNA::cor


brca_netwk_tumor_signed_1 <- blockwiseModules(
  t(filtered_tumor),
  power=power_tumor_signed,
  networkType = "signed",
  deepSplit = 1,
  minModuleSize = 50,
  TOMType = "signed",
  mergeCutHeight = 0.25,
  numericLabels = TRUE,
  saveTOMs = TRUE,
  saveTOMFileBase = "brca_tumor_signed_1",
  verbose=3
  
)



# MODULE SIZE TABLE

table(brca_netwk_tumor_signed_1$colors)


# CLUSTER DENDOGRAM

# convert raw wgcna module names to colors

colors_tum_signed_1 <- labels2colors(brca_netwk_tumor_signed_1$colors)





# plot tumor networks signed vs unsigned side by side

#  Tumor Signed Dendrogram (tuned)
plotDendroAndColors(
  brca_netwk_tumor_signed_1$dendrograms[[1]],                  # Raw clustering tree structures
  colors_tum_signed_1[brca_netwk_tumor_signed_1$blockGenes[[1]]], # Aligns colors to match correct leaves
  "Module colors",                                      # Title of the color track bar
  dendroLabels = FALSE,                                 # Prevents overlapping gene names text
  hang = 0.03,                                          # Clean visual alignment above color bar
  addGuide = TRUE,                                      # Adds vertical guide lines
  guideHang = 0.05,
  main = "Tumor Network - SIGNED_1.1 (tuned)"
)




# MODULE EIGENGENE COMPARISION



# calculating and cleaning eigengens

# Tumor Signed
MEs_tum_signed <- moduleEigengenes(
  t(filtered_tumor), 
  colors = colors_tum_signed_1
)$eigengenes
MEs_tum_signed <- MEs_tum_signed[, colnames(MEs_tum_signed) != "MEgrey"]
MEs_tum_signed <- orderMEs(MEs_tum_signed)
colnames(MEs_tum_signed) <- gsub("ME", "", colnames(MEs_tum_signed))



# pairwise pearson correlation
cor_tum_signed    <- cor(MEs_tum_signed)


# verify eigengene dimensions
cat("Tumor Signed Matrix Dimensions \n")
print(dim(cor_tum_signed))



# BUILD COE PATIENT SIMILARITY NETWORK

# Input:  MEs_tum_signed   (1065 patients x 7 modules, grey already removed)
# Output: coe.pkl-equivalent CSV + edges_coe.pkl-equivalent CSV
#         (saved as CSV here since we are in R; convert to pickle in Python
#          once assembling the final MOGAT input folder)



cat("COE feature matrix dimensions:", dim(MEs_tum_signed), "\n")
cat("First 5 patient barcodes:\n")
print(head(rownames(MEs_tum_signed), 5))
cat("Module columns:\n")
print(colnames(MEs_tum_signed))

n_patients <- nrow(MEs_tum_signed)


# STEP 1: Patient x patient similarity matrix (Pearson correlation)
# cor() correlates COLUMNS against each other by default, so we need
# to correlate the TRANSPOSE to get patient-vs-patient correlation.

X <- as.matrix(MEs_tum_signed)        # 1065 x 7
S <- cor(t(X))                        # 1065 x 1065, patient-vs-patient

cat("\nSimilarity matrix dimensions:", dim(S), "\n")
cat("Sample similarity values (patient 1 vs patients 2-6):\n")
print(round(S[1, 2:6], 3))

# Never let a patient be its own neighbour
diag(S) <- -Inf


# STEP 2: Top-3 nearest neighbours per patient (directed)

k <- 3
directed_edges <- data.frame(source = integer(0), target = integer(0), weight = numeric(0))

for (i in 1:n_patients) {
  # order() gives ascending; we want descending similarity, so negate
  ranked <- order(-S[i, ])
  top_k  <- ranked[1:k]
  directed_edges <- rbind(
    directed_edges,
    data.frame(source = i - 1, target = top_k - 1, weight = S[i, top_k])  # 0-indexed for Python downstream
  )
}

cat("\nDirected edges (patients x k):", nrow(directed_edges), "\n")


# STEP 3: Collapse to unique undirected edges, keep stronger weight

pair_key <- ifelse(directed_edges$source < directed_edges$target,
                   paste(directed_edges$source, directed_edges$target),
                   paste(directed_edges$target, directed_edges$source))

directed_edges$pair_key <- pair_key
directed_edges <- directed_edges[order(directed_edges$pair_key, -directed_edges$weight), ]
undirected_edges <- directed_edges[!duplicated(directed_edges$pair_key), c("source", "target", "weight")]

cat("Unique undirected edges:", nrow(undirected_edges), "\n")
cat("\nEdge list preview:\n")
print(head(undirected_edges, 6))


# STEP 4: Save outputs
#   - coe_features.csv   : node feature matrix, patient order fixed here
#   - coe_edges.csv       : [source, target, weight], integer indices
#   - coe_patient_order.csv : the barcode <-> integer index mapping
#     (CRITICAL: every other omics must be reindexed to this same order
#      once you intersect with their patient lists later)

write.csv(MEs_tum_signed, "coe_features.csv", row.names = TRUE)
write.csv(undirected_edges, "coe_edges.csv", row.names = FALSE)
write.csv(data.frame(index = 0:(n_patients - 1), barcode = rownames(MEs_tum_signed)),
          "coe_patient_order.csv", row.names = FALSE)

cat("\nSaved: coe_features.csv, coe_edges.csv, coe_patient_order.csv\n")