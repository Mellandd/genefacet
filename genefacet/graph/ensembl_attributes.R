# Gene structure attributes from the Ensembl 115 GTF (five gene features).
#
#   Rscript genefacet/graph/ensembl_attributes.R <Homo_sapiens.GRCh38.115.gtf.gz> <gene_attributes.csv>
#
# Output columns: Gene_Symbol, Gene_Length, Overlap_Count, Transcript_Count,
# Exon_Junctions, Intronic_length, each z-scored over all Ensembl genes.
# Requires Bioconductor: GenomicFeatures (txdbmaker on recent releases),
# GenomicRanges, AnnotationDbi, org.Hs.eg.db, and dplyr:
#   Rscript -e 'install.packages(c("BiocManager", "dplyr")); BiocManager::install(c("GenomicFeatures", "txdbmaker", "org.Hs.eg.db"))'
# The archived graph_build/gene_attributes.csv can be used instead of running this step.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("usage: ensembl_attributes.R <gtf.gz> <out.csv>")
gtf_file <- args[1]
out_file <- args[2]

suppressPackageStartupMessages({
  library(GenomicFeatures)
  library(GenomicRanges)
  library(AnnotationDbi)
  library(org.Hs.eg.db)
  library(dplyr)
})

make_txdb <- if (requireNamespace("txdbmaker", quietly = TRUE)) txdbmaker::makeTxDbFromGFF else makeTxDbFromGFF
txdb <- make_txdb(gtf_file, format = "gtf")

genes <- genes(txdb)
gene_ids <- names(genes)

exons <- exonsBy(txdb, by = "gene")
junctions <- sapply(exons, function(e) length(e) - 1)
introns <- psetdiff(genes, exons)
intronic_lengths <- sapply(introns, function(i) sum(width(i)))
overlap_counts <- countOverlaps(genes, genes)  # includes the gene itself
transcripts <- transcriptsBy(txdb, by = "gene")
transcript_count <- sapply(transcripts, length)

gene_df <- data.frame(
  GeneID = gene_ids,
  Intronic_Length = intronic_lengths,
  Exon_Junctions = junctions[gene_ids],
  Overlap_Count = overlap_counts,
  Gene_Length = width(genes),
  Transcript_Count = transcript_count
)

gene_symbols <- mapIds(org.Hs.eg.db, keys = gene_ids, column = "SYMBOL",
                       keytype = "ENSEMBL", multiVals = "first")
gene_df <- merge(gene_df, data.frame(Ensembl_ID = gene_ids, Gene_Symbol = gene_symbols),
                 by.x = "GeneID", by.y = "Ensembl_ID", all.x = TRUE)
gene_df <- gene_df[!is.na(gene_df$Gene_Symbol), ]

# One row per symbol (mean over Ensembl genes sharing a symbol), then z-score.
final_df <- gene_df %>%
  group_by(Gene_Symbol) %>%
  summarize(
    Gene_Length = mean(Gene_Length, na.rm = TRUE),
    Overlap_Count = mean(Overlap_Count, na.rm = TRUE),
    Transcript_Count = mean(Transcript_Count, na.rm = TRUE),
    Exon_Junctions = mean(Exon_Junctions, na.rm = TRUE),
    Intronic_length = mean(Intronic_Length, na.rm = TRUE)
  ) %>%
  ungroup()

standardize <- function(x) (x - mean(x, na.rm = TRUE)) / sd(x, na.rm = TRUE)
out <- cbind(final_df[, 1, drop = FALSE], as.data.frame(lapply(final_df[, -1], standardize)))
write.csv(out, out_file, row.names = FALSE)
