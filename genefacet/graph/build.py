"""Build the heterogeneous graph from the raw downloads: python -m genefacet.graph.build.

Steps (``--from``/``--to`` select a contiguous range):

  ensembl      Ensembl 115 gene-structure attributes (R)          -> graph_build/gene_attributes.csv
  gnomad_all   gnomAD constraint metrics, all genes               -> graph_build/gnomad.csv
  universe     GO-annotated genes with GTEx, Ensembl and gnomAD   -> graph_build/useful_genes.pkl
  gnomad       gnomAD metrics re-standardised over the universe   -> graph_build/gnomad.csv
  go           GO terms and term-term relations                   -> graph_build/go_graph.pt
  genes        gene nodes and gene-GO annotations                 -> graph_build/gene_go_graph.pt
  gtex         GTEx gene-tissue weights                           -> graph_build/gtex_weights.csv
  tissues      tissue nodes and gene-tissue edges                 -> graph_build/gene_go_tissue_graph.pt
  cl           Cell Ontology nodes and relations                  -> graph_build/cl_graph.pt
  tabula       Tabula Sapiens gene-cell-type weights              -> graph_build/cellxgene_weights.csv
  celltypes    cell-type nodes and gene-cell-type edges           -> graph.pt
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from genefacet import paths


def _ensembl() -> None:
    paths.GRAPH_BUILD.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).with_name("ensembl_attributes.R")
    subprocess.run(["Rscript", str(script), str(paths.ENSEMBL_GTF), str(paths.GENE_ATTRIBUTES)], check=True)


def _gnomad_all() -> None:
    from genefacet.graph.gnomad import build_gnomad_features
    build_gnomad_features(gene_universe=None)


def _universe() -> None:
    from genefacet.graph.gene_universe import build_gene_universe
    build_gene_universe()


def _gnomad() -> None:
    from genefacet.graph.gnomad import build_gnomad_features
    build_gnomad_features(gene_universe=paths.GENE_UNIVERSE)


def _go() -> None:
    from genefacet.graph.go_graph import build_go_graph
    build_go_graph()


def _genes() -> None:
    from genefacet.graph.gene_annotations import build_gene_go_graph
    build_gene_go_graph()


def _gtex() -> None:
    from genefacet.graph.gtex import build_gtex_weights
    build_gtex_weights()


def _tissues() -> None:
    from genefacet.graph.tissues import build_tissue_graph
    build_tissue_graph()


def _cl() -> None:
    from genefacet.graph.cell_ontology import build_cl_graph
    build_cl_graph()


def _tabula() -> None:
    from genefacet.graph.tabula_sapiens import build_celltype_weights
    build_celltype_weights()


def _celltypes() -> None:
    from genefacet.graph.cell_types import build_final_graph
    build_final_graph()


STEPS = {
    "ensembl": _ensembl,
    "gnomad_all": _gnomad_all,
    "universe": _universe,
    "gnomad": _gnomad,
    "go": _go,
    "genes": _genes,
    "gtex": _gtex,
    "tissues": _tissues,
    "cl": _cl,
    "tabula": _tabula,
    "celltypes": _celltypes,
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--from", dest="start", choices=STEPS, default="ensembl")
    p.add_argument("--to", dest="stop", choices=STEPS, default="celltypes")
    args = p.parse_args()
    names = list(STEPS)
    for name in names[names.index(args.start): names.index(args.stop) + 1]:
        print(f"\n=== graph step: {name} ===", flush=True)
        STEPS[name]()


if __name__ == "__main__":
    main()
