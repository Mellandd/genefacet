# Data layout

All locations are defined in `genefacet/paths.py`.

```
data/
  resources/                    versioned with the repository
    genomicsengland_panels/     16 Genomics England PanelApp panels (TSV, snapshot of 2026-03-12)
    panelapp/                   PanelApp versions for the temporal test:
      panel_summary.csv           version of each panel on 2024-11-04 and on 2026-10-06
      versions/                   the corresponding API responses (JSON)
    nci_thesaurus_definitions.csv   NCI Thesaurus definitions of the 45 GTEx tissues
  external/                     public downloads (pipeline/00_download.sh); not versioned
    gene_set_sources/           ClinVar, GenCC, GWAS Catalog, PheWAS Catalog, Orphanet releases
    scgpt_whole_human/          scGPT checkpoint (manual download)
  processed/                    derived artefacts (archive or pipeline 01-06); not versioned
    graph_build/                intermediates of the graph construction
    graph.pt                    heterogeneous graph: 16,922 genes, 40,635 GO terms, 45 tissues, 3,324 cell types
    gene_sets/                  benchmark catalog (13,571 gene sets from seven resources)
    embeddings/                 Node2Vec, Onto2Vec, Gene2Vec, ESM-2, Geneformer and scGPT gene tables
    checkpoints/                primary/, seed1-3/, loss_ablation/, go_holdout/, discovery_holdout/
    go_holdout/seed1-3/         masked graphs and GAFs for annotation recovery
    discovery_holdout/          masked graph and GAF for the annotation-depletion test
```
