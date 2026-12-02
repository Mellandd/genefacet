"""Single source of truth for every file location used by the pipeline.

All paths are relative to the repository root. ``data/`` holds inputs and
derived artefacts (graph, checkpoints, embeddings); ``results/`` holds evaluation
outputs; ``paper/generated`` and ``paper/figures`` hold the manuscript assets.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"

# ---------------------------------------------------------------------------
# Small inputs versioned with the repository
# ---------------------------------------------------------------------------
RESOURCES = DATA / "resources"
PANELS_DIR = RESOURCES / "genomicsengland_panels"     # 16 Genomics England panels (TSV)
NCI_TISSUES = RESOURCES / "nci_thesaurus_definitions.csv"  # GTEx tissue definitions
PANELAPP_DIR = RESOURCES / "panelapp"                # PanelApp versions for the temporal test
PANELAPP_SUMMARY = PANELAPP_DIR / "panel_summary.csv"
PANELAPP_VERSIONS = PANELAPP_DIR / "versions"

# ---------------------------------------------------------------------------
# Public downloads (pipeline/00_download.sh)
# ---------------------------------------------------------------------------
EXTERNAL = DATA / "external"
GO_OBO = EXTERNAL / "go.obo"
GO_BASIC_OBO = EXTERNAL / "go-basic.obo"
GOA_GAF = EXTERNAL / "goa_human.gaf"
CL_OBO = EXTERNAL / "cl.obo"
GNOMAD_TSV = EXTERNAL / "gnomad.v4.1.constraint_metrics.tsv"
ENSEMBL_GTF = EXTERNAL / "Homo_sapiens.GRCh38.115.gtf.gz"
GTEX_MEDIAN_TPM = EXTERNAL / "GTEx_Analysis_2025-08-22_v11_RNASeQCv2.4.3_gene_median_tpm.gct.gz"
GTEX_V10_MEDIAN_TPM = EXTERNAL / "GTEx_Analysis_v10_RNASeQCv2.4.2_gene_median_tpm.gct.gz"  # gene universe only
TABULA_SAPIENS_H5AD = EXTERNAL / "tabula_sapiens.h5ad"
HPO_GENES = EXTERNAL / "phenotype_to_genes.txt"
GENE2VEC_TXT = EXTERNAL / "gene2vec_dim_200_iter_9.txt"
UNIPROT_TSV = EXTERNAL / "uniprotkb_AND_reviewed_true_AND_model_o_2024_12_16.tsv"
UNIPROT_FASTA = EXTERNAL / "uniprot_human_reviewed.fasta"
SCGPT_DIR = EXTERNAL / "scgpt_whole_human"
GENE_SET_SOURCES = EXTERNAL / "gene_set_sources"     # GWAS, PheWAS, ClinVar, Orphanet, GenCC

# ---------------------------------------------------------------------------
# Derived artefacts
# ---------------------------------------------------------------------------
PROCESSED = DATA / "processed"

# Graph construction intermediates (genefacet.graph.build)
GRAPH_BUILD = PROCESSED / "graph_build"
GENE_ATTRIBUTES = GRAPH_BUILD / "gene_attributes.csv"
GNOMAD_CSV = GRAPH_BUILD / "gnomad.csv"
GENE_UNIVERSE = GRAPH_BUILD / "useful_genes.pkl"
GO_GRAPH = GRAPH_BUILD / "go_graph.pt"
GENE_GO_GRAPH = GRAPH_BUILD / "gene_go_graph.pt"
GTEX_WEIGHTS = GRAPH_BUILD / "gtex_weights.csv"
TISSUE_GRAPH = GRAPH_BUILD / "gene_go_tissue_graph.pt"
CL_GRAPH = GRAPH_BUILD / "cl_graph.pt"
CELLTYPE_WEIGHTS = GRAPH_BUILD / "cellxgene_weights.csv"
CELLTYPE_GRAPH = GRAPH_BUILD / "gene_go_celltype_graph.pt"

# Final graph: genes, GO terms, tissues and cell types
GRAPH = PROCESSED / "graph.pt"

# Benchmark gene-set catalog (13,571 sets from seven resources)
CATALOG = PROCESSED / "gene_sets"

# Model checkpoints
CHECKPOINTS = PROCESSED / "checkpoints"
PRIMARY_DIR = CHECKPOINTS / "primary"
PRIMARY_CKPT = PRIMARY_DIR / "phase2.pt"


def seed_checkpoint_dir(seed: int) -> Path:
    """Independently trained replicate of the full model (seeds 1-3)."""
    return CHECKPOINTS / f"seed{seed}"


def ablation_checkpoint_dir(seed: int, ablation: str) -> Path:
    """Phase-2 head retrained without one loss term on the backbone of ``seed``."""
    return CHECKPOINTS / "loss_ablation" / f"seed{seed}" / ablation


# Masked graphs (and their retrained checkpoints) for annotation recovery and depletion
GO_HOLDOUT = PROCESSED / "go_holdout"
DISCOVERY_HOLDOUT = PROCESSED / "discovery_holdout"
DISCOVERY_CHECKPOINT_DIR = CHECKPOINTS / "discovery_holdout"


def go_holdout_dir(seed: int) -> Path:
    """Masked graph, masked GAF and term splits of GO mask ``seed`` (seeds 1-3)."""
    return GO_HOLDOUT / f"seed{seed}"


def go_holdout_checkpoint_dir(seed: int) -> Path:
    return CHECKPOINTS / "go_holdout" / f"seed{seed}"

# Reference gene embeddings
EMBEDDINGS = PROCESSED / "embeddings"
NODE2VEC = EMBEDDINGS / "node2vec.pt"
ONTO2VEC = EMBEDDINGS / "onto2vec.model"
GENE2VEC = EMBEDDINGS / "gene2vec.pt"
ESM2 = EMBEDDINGS / "esm2.pt"
GENEFORMER = EMBEDDINGS / "geneformer.pt"
SCGPT = EMBEDDINGS / "scgpt.pt"
SYMBOL_TO_ENSEMBL_CACHE = EMBEDDINGS / "symbol_to_ensembl_cache.pkl"

# External embeddings scored by seed centroid (name -> path). Geneformer and scGPT
# are reported as "*_token" because only their static input-token tables are used.
EXTERNAL_EMBEDDINGS = {
    "gene2vec": GENE2VEC,
    "esm2": ESM2,
    "geneformer": GENEFORMER,
    "scgpt": SCGPT,
}

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
PRIMARY_RESULTS = RESULTS / "primary"
DIAGNOSTICS = PRIMARY_RESULTS / "diagnostics"          # backbone diagnostics (Suppl. Table S2)
PANEL_RETRIEVAL = PRIMARY_RESULTS / "panels"           # fixed-seed panel retrieval (Fig. 2, S6)
MULTISOURCE = PRIMARY_RESULTS / "multisource"          # 13,571-set benchmark (Fig. 3, S8-S9)
BALANCED = PRIMARY_RESULTS / "balanced"                # 314-set source-balanced subset (S21)
TISSUE_RETRIEVAL = PRIMARY_RESULTS / "tissue"          # tissue-specific retrieval (S14)
TEMPORAL = PRIMARY_RESULTS / "temporal"                # PanelApp temporal validation (Table 1)
REPLICATIONS = RESULTS / "replications"                # seeds 1-3 and loss ablations
GO_HOLDOUT_RESULTS = RESULTS / "go_holdout"            # annotation recovery (Fig. 4, S11)
DISCOVERY_RESULTS = RESULTS / "discovery_holdout"      # annotation depletion (S15)
ANALYSES = RESULTS / "analyses"                        # supplementary analyses (S16-S23)

# ---------------------------------------------------------------------------
# Manuscript assets
# ---------------------------------------------------------------------------
PAPER = ROOT / "paper"
PAPER_GENERATED = PAPER / "generated"
PAPER_FIGURES = PAPER / "figures"


def rel(path: Path) -> str:
    """Repository-relative string for logs and manifests."""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)
