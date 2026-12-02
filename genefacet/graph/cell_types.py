"""Final graph: add cell-type nodes, CL relations and gene-cell-type edges to the tissue graph.

A gene is linked to every Tabula Sapiens cell type with non-zero mean
expression; each edge carries ``[log(1 + mean counts), tau]``. Edge types are
appended in the order CL relations, then expression edges, which fixes the
relation order seen by the model (and hence the training RNG stream).
"""

from __future__ import annotations

import pandas as pd
import torch

from genefacet import paths
from genefacet.graph.tissues import add_weighted_edges


def build_final_graph():
    data = torch.load(paths.TISSUE_GRAPH, map_location="cpu", weights_only=False)
    cl = torch.load(paths.CL_GRAPH, map_location="cpu", weights_only=False)

    data["cell_type"].x = cl["cell_type"].x
    data["cell_type"].node_names = cl["cell_type"].node_names
    data.cl_name_to_idx = cl.name_to_idx
    for edge_type in cl.edge_types:
        data[edge_type].edge_index = cl[edge_type].edge_index

    edges = pd.read_csv(paths.CELLTYPE_WEIGHTS)
    gene_idx = edges["Description"].map(data.gene_to_idx)
    ct_idx = edges["CL_ID"].map(cl.name_to_idx)
    valid = gene_idx.notna() & ct_idx.notna()
    edges = edges[valid].reset_index(drop=True)
    add_weighted_edges(
        data, "cell_type",
        gene_idx[valid].astype(int).to_numpy(), ct_idx[valid].astype(int).to_numpy(),
        edges["e_expr_log1p"].to_numpy(), edges["tissue_specificity_tau"].to_numpy(),
    )

    paths.GRAPH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, paths.GRAPH)
    print(
        f"[graph] genes={data['gene'].num_nodes} terms={data['term'].num_nodes} "
        f"tissues={data['tissue'].num_nodes} cell_types={data['cell_type'].num_nodes} "
        f"edge_types={len(data.edge_types)} -> {paths.rel(paths.GRAPH)}"
    )
    return data


if __name__ == "__main__":
    build_final_graph()
