"""Benchmark genes lost to the gene universe: python -m experiments.analyses.gene_universe_loss.

The graph keeps genes present in GO, GTEx, Ensembl attributes and the autosome-only
gnomAD v4.1 constraint table, joined by symbol. For members of the evaluated gene
sets, this classifies out-of-graph genes by GRCh38 location (Ensembl 115 GTF):
chrX/chrY/chrM, autosomal (dropped by another source or a join), or symbol not
found in the GTF (outdated or non-standard symbol). Sets that fell below the
5-gene minimum are not in the catalog, so the counts are lower bounds. The catalog
stores only in-graph members for HPO, so HPO is classified from the raw annotation
file (one gene set per HPO term) instead.
"""

import gzip
import re

import pandas as pd

from genefacet import paths

MEMBERS = paths.CATALOG / "gene_set_members.csv"
HPO_RAW = paths.HPO_GENES
GRAPH = paths.GRAPH
GTF = paths.ENSEMBL_GTF
OUTPUT = paths.ANALYSES


def symbol_chromosomes() -> dict[str, str]:
    name_re = re.compile(r'gene_name "([^"]+)"')
    chrom: dict[str, str] = {}
    with gzip.open(GTF, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            f = line.split("\t", 9)
            if f[2] == "gene" and (m := name_re.search(f[8])):
                chrom.setdefault(m.group(1), f[0])
    return chrom


def category(row, chrom: dict[str, str]) -> str:
    if row.in_graph:
        return "in graph"
    c = chrom.get(row.raw_symbol) or chrom.get(row.gene_symbol)
    if c is None:
        return "symbol not in GTF"
    if c in ("X", "Y", "MT"):
        return f"chr{c}"
    return "autosomal, other filter"


def hpo_members(graph_genes: set[str]) -> pd.DataFrame:
    raw = pd.read_csv(HPO_RAW, sep="\t").dropna(subset=["gene_symbol"])
    return pd.DataFrame({"set_id": "hpo::" + raw.hpo_id, "gene_symbol": raw.gene_symbol,
                         "raw_symbol": raw.gene_symbol, "in_graph": raw.gene_symbol.isin(graph_genes),
                         "source": "hpo"}).drop_duplicates(["set_id", "raw_symbol"])


def main():
    from genefacet.evaluation.utils import load_graph

    graph_genes = set(load_graph(GRAPH).gene_to_idx)
    members = pd.read_csv(MEMBERS)
    members["source"] = members.set_id.str.split("::").str[0]
    members = pd.concat([members[members.source.ne("hpo")], hpo_members(graph_genes)], ignore_index=True)
    chrom = symbol_chromosomes()
    members["category"] = members.apply(category, axis=1, chrom=chrom)
    unique = members.drop_duplicates(["source", "raw_symbol"])
    genes = unique.pivot_table(index="source", columns="category", values="raw_symbol", aggfunc="count", fill_value=0)
    genes["share_chrX_Y"] = genes.filter(regex="^chr[XY]$").sum(1) / genes.sum(1)
    sets = members.assign(xy=members.category.isin(["chrX", "chrY"])).groupby(["source", "set_id"]).xy.any()
    genes["sets_losing_chrX_Y_gene"] = sets.groupby("source").sum()
    genes["n_sets"] = sets.groupby("source").size()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    genes.to_csv(OUTPUT / "gene_universe_loss.csv")
    with pd.option_context("display.width", 220):
        print("Distinct member genes per source:\n", genes.round(3))


if __name__ == "__main__":
    main()
