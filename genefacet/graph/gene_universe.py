"""Gene universe: genes with GO annotation, GTEx expression, Ensembl attributes and gnomAD metrics.

GO genes are the UniProtKB gene products with at least one non-IEA annotation.
The order of the resulting list defines the gene node indices of the graph.

The GTEx filter uses the gene symbols of GTEx v10, as in the published graph,
while the expression edges come from GTEx v11 (``gtex.py``). The two releases
differ in three symbols: HNRNPA1L2 and SMIM2 (v10 only) are graph genes without
tissue edges, and IGLL5 (v11 only) is not a graph gene. Using v11 here would
give a 16,921-gene universe and shift the gene indices.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd

from genefacet import paths


def read_goa(gaf: Path = paths.GOA_GAF) -> pd.DataFrame:
    """UniProtKB, non-electronic (non-IEA) annotations of the GOA human file."""
    df = pd.read_csv(gaf, sep="\t", comment="!", header=None)
    df = df[df[0] == "UniProtKB"].reset_index(drop=True)
    return df[df[6] != "IEA"].reset_index(drop=True)


def build_gene_universe(output: Path = paths.GENE_UNIVERSE) -> list[str]:
    genes = read_goa()[2].unique()
    print(f"[universe] GO genes: {len(genes)}")

    gtex = pd.read_csv(paths.GTEX_V10_MEDIAN_TPM, sep="\t", skiprows=2, compression="gzip", usecols=[0, 1])
    gtex_genes = set(gtex["Description"].unique())
    universe = [g for g in genes if g in gtex_genes]
    print(f"[universe] + GTEx: {len(universe)}")

    ensembl_genes = set(pd.read_csv(paths.GENE_ATTRIBUTES)["Gene_Symbol"].unique())
    universe = [g for g in universe if g in ensembl_genes]
    print(f"[universe] + Ensembl: {len(universe)}")

    gnomad_genes = set(pd.read_csv(paths.GNOMAD_CSV)["gene"].unique())
    universe = [g for g in universe if g in gnomad_genes]
    print(f"[universe] + gnomAD: {len(universe)}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "wb") as fh:
        pickle.dump(universe, fh, pickle.HIGHEST_PROTOCOL)
    return universe


if __name__ == "__main__":
    build_gene_universe()
