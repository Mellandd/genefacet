"""Build the 13,571-set benchmark catalog: python -m experiments.build_gene_set_catalog.

Normalizes gene sets from seven resources (Genomics England panels, HPO, GenCC,
ClinVar, GWAS Catalog, PheWAS Catalog, Orphanet), keeps sets with 5-500 graph
genes (GWAS: 10-200 genes and p < 5e-8) and writes ``gene_sets.csv``,
``gene_set_members.csv`` and ``source_manifest.json`` to ``data/processed/gene_sets``.

The source files are dated downloads (see the README); newer releases give a
different catalog.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from genefacet import paths
from genefacet.evaluation.gene_sets import build_catalog, parse_sources, write_catalog
from genefacet.evaluation.utils import load_graph

SOURCES = paths.GENE_SET_SOURCES


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the normalized gene-set catalog.")
    p.add_argument("--data", default=str(paths.GRAPH))
    p.add_argument("--output-dir", default=str(paths.CATALOG))
    p.add_argument("--sources", default="panels,hpo,gencc,clinvar,gwas,phewas,orphanet")
    p.add_argument("--panels", default=str(paths.PANELS_DIR))
    p.add_argument("--hpo", default=str(paths.HPO_GENES))
    p.add_argument("--gencc", default=str(SOURCES / "gencc_submissions.tsv"))
    p.add_argument("--clinvar", default=str(SOURCES / "clinvar_variant_summary.txt.gz"))
    p.add_argument("--gwas", default=str(SOURCES / "gwas_catalog_associations.tsv"))
    p.add_argument("--phewas", default=str(SOURCES / "phewas-catalog.csv"))
    p.add_argument("--orphanet", default=str(SOURCES / "orphanet_en_product6.xml"))
    p.add_argument("--min-genes-in-graph", type=int, default=5)
    p.add_argument("--max-genes-in-graph", type=int, default=500)
    p.add_argument("--gwas-min-genes", type=int, default=10)
    p.add_argument("--gwas-max-genes", type=int, default=200)
    p.add_argument("--gwas-pvalue", type=float, default=5e-8)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data = load_graph(args.data, device="cpu")
    catalog = build_catalog(
        data,
        sources=parse_sources(args.sources),
        panels_dir=Path(args.panels),
        hpo_path=Path(args.hpo),
        gencc_path=Path(args.gencc),
        clinvar_path=Path(args.clinvar),
        gwas_path=Path(args.gwas),
        phewas_path=Path(args.phewas),
        orphanet_path=Path(args.orphanet),
        min_genes_in_graph=args.min_genes_in_graph,
        max_genes_in_graph=args.max_genes_in_graph,
        gwas_min_genes=args.gwas_min_genes,
        gwas_max_genes=args.gwas_max_genes,
        gwas_pvalue=args.gwas_pvalue,
    )
    output_dir = Path(args.output_dir)
    write_catalog(catalog, output_dir)
    print(f"[save] {len(catalog.gene_sets):,} gene sets, {len(catalog.members):,} members -> {output_dir}")
    for source, item in catalog.manifest.get("sources", {}).items():
        print(f"  [{source}] {item.get('status')} sets={item.get('n_gene_sets', 0)}")


if __name__ == "__main__":
    main()
