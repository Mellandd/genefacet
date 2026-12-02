"""gnomAD v4.1 constraint features (ten gene features).

Canonical transcripts are averaged per gene symbol and each metric is z-scored.
The build runs this step twice: first over all genes (the gene universe needs
to know which genes have constraint metrics), then restricted to the gene
universe, so that the features of the graph are standardised over its 16,922
genes.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd

from genefacet import paths

COLUMNS = [
    "gene",
    "lof.oe_ci.upper",
    "lof.pLI",
    "lof.oe",
    "lof.z_score",
    "mis.oe_ci.upper",
    "mis.oe",
    "mis.z_score",
    "syn.oe",
    "syn.oe_ci.upper",
    "syn.z_score",
]


def build_gnomad_features(
    gnomad_tsv: Path = paths.GNOMAD_TSV,
    output: Path = paths.GNOMAD_CSV,
    gene_universe: Path | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(gnomad_tsv, sep="\t")
    df = df[df["canonical"] == True].reset_index(drop=True)  # noqa: E712 - column holds booleans
    df = df[df["gene_id"].str.contains("ENS")]
    df = df[COLUMNS].dropna(subset=["gene"])

    if gene_universe is not None:
        with open(gene_universe, "rb") as fh:
            df = df[df["gene"].isin(pickle.load(fh))]

    df = df.dropna(axis=0)
    grouped = df.groupby("gene", as_index=False).mean()
    numeric = grouped.select_dtypes(include=["number"])
    normalized = (numeric - numeric.mean()) / numeric.std()
    normalized.insert(0, "gene", grouped["gene"])

    output.parent.mkdir(parents=True, exist_ok=True)
    normalized.to_csv(output, index=False)
    print(f"[gnomad] {len(normalized)} genes -> {paths.rel(output)}")
    return normalized


if __name__ == "__main__":
    universe = paths.GENE_UNIVERSE if paths.GENE_UNIVERSE.exists() else None
    build_gnomad_features(gene_universe=universe)
