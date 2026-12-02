"""Tissue nodes and weighted gene-tissue expression edges.

A gene is linked to every tissue in which its median TPM is positive. Each edge
carries ``[log(1 + TPM), tau]``; tissue features are PubMedBERT embeddings of
the NCI Thesaurus definitions.
"""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from genefacet import paths
from genefacet.graph.go_graph import TEXT_ENCODER


def add_weighted_edges(data, node_type: str, src_idx, dst_idx, weights, taus) -> None:
    """Add ``gene -expressed_in-> node_type`` and its reverse with ``[weight, tau]`` attributes."""
    edge_attr = torch.tensor(np.column_stack((weights, taus)), dtype=torch.float32)
    weight = torch.tensor(weights, dtype=torch.float32)
    fwd = data["gene", "expressed_in", node_type]
    fwd.edge_index = torch.tensor(np.array([src_idx, dst_idx]), dtype=torch.long)
    fwd.edge_weight = weight
    fwd.edge_attr = edge_attr
    rev = data[node_type, "rev_expressed_in", "gene"]
    rev.edge_index = torch.tensor(np.array([dst_idx, src_idx]), dtype=torch.long)
    rev.edge_weight = weight
    rev.edge_attr = edge_attr


def move_edge_types_to_end(data, edge_types) -> None:
    """Re-insert ``edge_types`` at the end of ``data.edge_types``, keeping their attributes."""
    for edge_type in edge_types:
        attrs = dict(data[edge_type].items())
        del data[edge_type]
        for key, value in attrs.items():
            data[edge_type][key] = value


def build_tissue_graph():
    tissues = pd.read_csv(paths.NCI_TISSUES)
    data = torch.load(paths.GENE_GO_GRAPH, weights_only=False, map_location="cpu")
    with open(paths.GENE_UNIVERSE, "rb") as fh:
        universe = pickle.load(fh)

    tissue_to_idx = {name: idx for idx, name in enumerate(tissues["Tissue"])}
    encoder = SentenceTransformer(TEXT_ENCODER)
    data["tissue"].x = encoder.encode(
        tissues["Definition"].tolist(), convert_to_tensor=True, normalize_embeddings=True
    ).detach().cpu()
    data["tissue"].node_names = tissue_to_idx

    edges = pd.read_csv(paths.GTEX_WEIGHTS)
    edges = edges[edges["Description"].isin(universe)].reset_index(drop=True)
    edges = edges[edges["e_tpm_log1p"] > 0].reset_index(drop=True)
    edges = edges[edges["Tissue"].isin(tissue_to_idx)].reset_index(drop=True)
    gene_idx = edges["Description"].map(data.gene_to_idx)
    tissue_idx = edges["Tissue"].map(tissue_to_idx)
    valid = gene_idx.notna() & tissue_idx.notna()
    edges = edges[valid].reset_index(drop=True)

    add_weighted_edges(
        data, "tissue",
        gene_idx[valid].astype(int).to_numpy(), tissue_idx[valid].astype(int).to_numpy(),
        edges["e_tpm_log1p"].to_numpy(), edges["tissue_specificity_tau"].to_numpy(),
    )
    # In the published graph the reverse GO relations follow the expression edges.
    # Edge-type order fixes the order of the collapsed GO edges, and with it the
    # edges drawn by the seeded training sampler, so it is reproduced here.
    move_edge_types_to_end(data, [et for et in data.edge_types if et[0] == et[2] == "term" and et[1].startswith("rev_")])
    torch.save(data, paths.TISSUE_GRAPH)
    print(f"[tissues] {len(tissue_to_idx)} tissues, {len(edges)} edges -> {paths.rel(paths.TISSUE_GRAPH)}")
    return data


if __name__ == "__main__":
    build_tissue_graph()
