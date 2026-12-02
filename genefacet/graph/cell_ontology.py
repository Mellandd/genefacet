"""Cell Ontology subgraph: cell-type nodes and CL relations.

Only ``CL:`` terms are kept (bridge terms from BFO/RO/UBERON are dropped). Node
features are PubMedBERT embeddings of ``"<name>: <definition>"``; every relation
gets forward and ``rev_`` edge types, collapsed by the model into ``cl_rel``.
"""

from __future__ import annotations

from pathlib import Path

import obonet
import torch
from sentence_transformers import SentenceTransformer
from torch_geometric.data import HeteroData

from genefacet import paths
from genefacet.graph.go_graph import TEXT_ENCODER, encode_ontology_nodes


def build_cl_graph(obo_path: Path = paths.CL_OBO, output: Path = paths.CL_GRAPH) -> HeteroData:
    graph = obonet.read_obo(obo_path)
    cl_ids = [node_id for node_id in graph.nodes() if node_id.startswith("CL:")]
    name_to_idx = {node_id: idx for idx, node_id in enumerate(cl_ids)}

    data = HeteroData()
    data["cell_type"].x = encode_ontology_nodes(graph, cl_ids, SentenceTransformer(TEXT_ENCODER))
    data["cell_type"].node_names = {graph.nodes[n].get("name", "Unknown"): i for i, n in enumerate(cl_ids)}
    data.name_to_idx = name_to_idx  # CL ID -> cell-type node index

    sources: dict[str, list[int]] = {}
    targets: dict[str, list[int]] = {}
    for node_id in cl_ids:
        for child, parent, key in graph.out_edges(node_id, keys=True):
            if child in name_to_idx and parent in name_to_idx:
                sources.setdefault(key, []).append(name_to_idx[child])
                targets.setdefault(key, []).append(name_to_idx[parent])
    for key in sources:
        src = torch.tensor(sources[key], dtype=torch.long)
        dst = torch.tensor(targets[key], dtype=torch.long)
        data["cell_type", key, "cell_type"].edge_index = torch.stack([src, dst], dim=0)
        data["cell_type", f"rev_{key}", "cell_type"].edge_index = torch.stack([dst, src], dim=0)

    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, output)
    print(f"[cl] {len(cl_ids)} cell types, {len(sources)} relation types -> {paths.rel(output)}")
    return data


if __name__ == "__main__":
    build_cl_graph()
