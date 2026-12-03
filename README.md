# GeneFacet

Code to reproduce the experiments of

> **GeneFacet: Contextual gene representations in heterogeneous biological graphs.**
> Jose L. Mellina-Andreu, Alejandro Cisterna-Garcia, Juan A. Botia.

GeneFacet encodes Gene Ontology (GO) annotations, tissue expression (GTEx) and
cell-type expression (Tabula Sapiens) for 16,922 human genes with a heterogeneous
graph neural network. With that backbone frozen, a shared cross-attention head
re-embeds every gene given a set of context nodes (GO terms, tissues, cell
types). For gene-set retrieval the context is derived automatically from the seed genes by
enrichment analysis (*IC-ORA+cell type*), and candidates are ranked by cosine
similarity to the contextual seed centroid. The final user has the option to use 
its own context on every moment.

This repository contains what is needed to rebuild the graph, train the
models, run every evaluation reported in the paper and regenerate its tables and
figures.

## Contents

```
genefacet/              Python package
  graph/                graph construction from the public sources
  model/                backbone, contextual head, two-phase training
  evaluation/           diagnostics, context tests, gene-set retrieval, references
  embeddings/           Node2Vec/Onto2Vec and exported foundation-model embeddings
  paths.py              every file location used by the pipeline
experiments/            paper-specific experiments (holdouts, temporal test, analyses)
paper/                  builder of the manuscript tables, macros and figures
pipeline/               numbered shell scripts that run everything in order
data/resources/         small inputs versioned here (panels, PanelApp snapshot, tissue definitions)
```

## Installation

Linux with an NVIDIA GPU (the paper used one RTX 4090, 24 GB) and
[micromamba](https://mamba.readthedocs.io) or conda:

```bash
micromamba env create -f environment.yml
micromamba activate genefacet
```

All commands below are run from the repository root. The pipeline scripts use
`python` from the active environment; set `PY="micromamba run -n genefacet python"`
to use the environment without activating it. Every step runs on a single GPU
(select it with `CUDA_VISIBLE_DEVICES`).

## Data

There are two ways to obtain the inputs.

**A. Archived data (recommended).** The archive at `[archive DOI]` holds the
`data/processed/` directory used in the paper: the graph, the benchmark gene-set
catalog, the reference embeddings, all trained checkpoints and the masked graphs.
Unpack it into `data/` and download the few public files that the evaluations
read (GOA annotations, GO for Resnik/Lin, HPO, Ensembl GTF; about 300 MB):

```bash
bash pipeline/00_download.sh evaluation
```

With the archived checkpoints, the evaluations reproduce the paper's numbers up
to floating-point noise: GPU arithmetic can reorder near-tied cosine scores, which
moves AUROC, MRR and nDCG by about 1e-4 and, rarely, one held-out gene across a
recall cutoff. The only visible case is the tissue hit@10 of Table S2 (0.268
archived, 0.264 on re-evaluation with either this code or the original one).

**B. Rebuild from the public sources.** `pipeline/00_download.sh` fetches every
public input at the version used in the paper (GO release 2024-11-03 and its GOA
file of 2024-11-04, GO 2025-02-06 for the Resnik/Lin references, Cell Ontology
2026-03-26, GTEx v11 (and the v10 gene list for the gene universe), gnomAD v4.1, Ensembl 115, Tabula Sapiens, HPO 2026-02-16,
Gene2Vec); the GO, GOA, Cell Ontology, GTEx and HPO files obtained this way are
byte-identical to those used for the paper. Then:

```bash
bash pipeline/01_build_graph.sh     # data/processed/graph.pt (Ensembl step needs R + Bioconductor)
bash pipeline/02_gene_sets.sh       # data/processed/gene_sets (13,571 sets)
bash pipeline/03_embeddings.sh      # data/processed/embeddings
```

The rebuilt `graph.pt` matches the archived one (same genes, nodes, edges, edge
order, weights and gene features); only the PubMedBERT text features of GO terms,
tissues and cell types differ, by up to 2e-4, depending on the device that encodes
them.

A few inputs cannot be fetched by script and are covered by the archive:

| Input | Used for | Where to get it |
|---|---|---|
| scGPT whole-human checkpoint | scGPT token embeddings | scGPT Google Drive, unpacked into `data/external/scgpt_whole_human/` |
| UniProt reviewed human table (query of 2024-12-16) | gene-to-protein map for ESM-2 | UniProt; the archived embedding is the reference |
| ClinVar, GenCC, GWAS Catalog, PheWAS Catalog, Orphanet releases (2025-12 to 2026-06) | benchmark catalog | dated downloads in `data/external/gene_set_sources/`; newer releases change the catalog |

The PanelApp versions used by the temporal test (the version of each panel on
4 November 2024 and its version on 6 October 2026) are versioned in
`data/resources/panelapp/`, so that test does not depend on the date it is run.

## Reproducing the paper

```bash
bash pipeline/run_all.sh    # 04 train -> 05 evaluate -> 06 holdouts -> 07 analyses -> 08 paper
```

or step by step (each script accepts step names, e.g. `bash pipeline/05_evaluate.sh panels temporal`;
steps whose outputs exist are skipped unless `FORCE=1`):

| Script | Steps | Produces | Paper |
|---|---|---|---|
| `04_train.sh` | `primary`, `replicates`, `ablations` | `data/processed/checkpoints/{primary,seed1-3,loss_ablation}` | Methods |
| `05_evaluate.sh` | `diagnostics` | `results/primary/diagnostics` | Table S2 |
| | `panels` | `results/primary/panels` | Fig. 2, Table S6 |
| | `multisource` | `results/primary/multisource` | Fig. 3, Tables S8-S9 |
| | `balanced` | `results/primary/balanced` | Table S21 |
| | `tissue` | `results/primary/tissue` | Table S14 |
| | `temporal` | `results/primary/temporal` | Table 1, Tables S12-S13 |
| | `replicates`, `ablations` | `results/replications/seed1-3` | Tables S3-S5, S7, S10 |
| `06_holdouts.sh` | `go_holdout` | masks, retrained models, `results/go_holdout` | Fig. 4, Table S11 |
| | `discovery` | mask, retrained model, `results/discovery_holdout` | Table S15 |
| `07_analyses.sh` | `summary`, `analyses` | `results/replications/summary`, `results/analyses` | Tables S16-S23 |
| `08_paper.sh` | | `paper/generated/*.tex`, `paper/figures/*.pdf` | all tables, macros, Figs. 2-4 |

`paper/generated/` contains the files that the manuscript `\input`s
(`table_*.tex`, `results_macros.tex`, `revision_macros.tex`); Figure 1 is drawn in
TikZ (`paper/figures/architecture.tex`). `python -m paper.build_assets` can be re-run
at any time; it only reads `results/`.

**Compute.** On one RTX 4090, phase 2 takes about 7 s per epoch (25 min for 200
epochs). There are 17 training runs: the primary model, three replicates, three
models on GO-masked graphs and one on the depleted graph (both phases), and nine
ablation heads (phase 2 only). The
multi-source benchmark (13,571 sets x 10 splits x 12 scorers) takes several hours;
the other evaluations take minutes to about an hour each (the Resnik/Lin references
dominate the panel and balanced runs).

### Using the archived results only

To regenerate the tables and figures without running anything, place the
archived `results/` directory in the repository root and run `bash pipeline/08_paper.sh`.

## Using the model on your own genes

```python
import numpy as np, torch
from genefacet import paths
from genefacet.evaluation.utils import load_graph, load_model
from genefacet.evaluation.prioritization import build_scorers

data = load_graph(paths.GRAPH)
model = load_model(paths.PRIMARY_CKPT, device="cuda")
scorers = build_scorers(model, data, include_random=False, device="cuda")
scorer = scorers["gnn_ctx_improved_ct"]          # IC-ORA+cell type context; "gnn_global" = backbone

seeds = ["SNCA", "LRRK2", "PRKN", "PINK1", "PARK7"]
seed_idx = np.array([data.gene_to_idx[g] for g in seeds])
scores = scorer.score(seed_idx)                  # one score per graph gene
idx_to_gene = {i: g for g, i in data.gene_to_idx.items()}
exclude = set(seed_idx.tolist())
ranking = [idx_to_gene[i] for i in np.argsort(-scores).tolist() if i not in exclude][:20]
print(ranking)
```

## Notes on reproducibility

* All evaluations use fixed seeds and deterministic context selection; splits are
  seeded per gene set, seed size and repeat, so they do not depend on which scorers
  or gene sets are run together.
* Training uses seed 42 (primary) or 1-3 (replicates). GPU kernels are not bitwise
  deterministic, so retrained checkpoints, and the numbers derived from them, differ
  slightly from the archived ones.
* The gene universe is the intersection of GO-annotated, GTEx, Ensembl and gnomAD
  genes joined by symbol; the autosome-only gnomAD v4.1 constraint table excludes X-
  and Y-linked genes (Suppl. Table S16).
* The gene universe uses the gene symbols of GTEx v10 and the expression edges use
  GTEx v11, as in the published graph; HNRNPA1L2 and SMIM2 are therefore graph genes
  without tissue edges (see `genefacet/graph/gene_universe.py`).
* Known issue, kept for exact reproduction: the 15 gene input features are stored in
  alphabetical order of gene symbol while gene nodes are indexed in GAF order, so each
  gene node carries the gnomAD/Ensembl features of another gene (see
  `genefacet/graph/gene_annotations.py`). The published graph and checkpoints were
  built this way.

## Demo

An interactive demonstration of global and contextual gene spaces is available on
[Hugging Face Spaces](https://huggingface.co/spaces/Melland/contextual-gene-space).

## Citation

```bibtex
@article{genefacet,
  title   = {GeneFacet: Query-conditioned gene representations for retrieval in heterogeneous biological graphs},
  author  = {[Authors]},
  journal = {[]},
  year    = {[year]}
}
```
