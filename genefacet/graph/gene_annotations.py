"""Gene nodes (15 features) and gene-GO annotation edges.

Known issue, kept for exact reproduction of the published graph: the feature
table is the column-wise concatenation of the gnomAD and Ensembl tables, whose
rows are sorted alphabetically by gene symbol, whereas gene node indices follow
the order of the gene universe (order of first appearance in the GAF). Row ``k``
of ``data["gene"].x`` therefore holds the features of the ``k``-th gene in
alphabetical order, not of gene node ``k``. The trained checkpoints were
obtained with this graph.
"""

from __future__ import annotations

import pickle

import pandas as pd
import torch

from genefacet import paths
from genefacet.graph.gene_universe import read_goa


def build_gene_go_graph():
    data = torch.load(paths.GO_GRAPH, weights_only=False, map_location="cpu")
    with open(paths.GENE_UNIVERSE, "rb") as fh:
        universe = pickle.load(fh)
    gene_to_idx = {gene: idx for idx, gene in enumerate(universe)}

    gnomad = pd.read_csv(paths.GNOMAD_CSV)
    gnomad = gnomad[gnomad["gene"].isin(universe)].reset_index(drop=True).set_index("gene")
    ensembl = pd.read_csv(paths.GENE_ATTRIBUTES)
    ensembl = ensembl[ensembl["Gene_Symbol"].isin(universe)].set_index("Gene_Symbol")
    features = pd.concat([gnomad, ensembl], axis=1)  # rows in alphabetical order (see module docstring)
    data["gene"].x = torch.tensor(features.values, dtype=torch.float)
    data.gene_to_idx = gene_to_idx

    goa = read_goa()
    goa = goa[goa[2].isin(universe)]
    edges = [
        (gene_to_idx[gene], data.name_to_idx[go_id])
        for gene, go_id in zip(goa[2], goa[4])
        if go_id in data.name_to_idx
    ]
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    data["gene", "related_to", "term"].edge_index = edge_index
    data["term", "related_to", "gene"].edge_index = edge_index.flip(0).contiguous()

    torch.save(data, paths.GENE_GO_GRAPH)
    print(f"[genes] {len(universe)} genes, {edge_index.size(1)} annotations -> {paths.rel(paths.GENE_GO_GRAPH)}")
    return data


if __name__ == "__main__":
    build_gene_go_graph()
