"""GO term nodes and term-term relations.

Each GO term (``go.obo``) becomes a node whose feature is the PubMedBERT
embedding of ``"<name>: <definition>"``. Every relation type gets a forward and a
``rev_`` reverse edge type; the model collapses them into one ``go_rel`` relation.
"""

from __future__ import annotations

from pathlib import Path

import obonet
import torch
from sentence_transformers import SentenceTransformer
from torch_geometric.data import HeteroData

from genefacet import paths

TEXT_ENCODER = "NeuML/pubmedbert-base-embeddings"


def encode_ontology_nodes(graph, node_ids, model: SentenceTransformer) -> torch.Tensor:
    """PubMedBERT embedding of ``name: definition`` (or the name alone) per node."""
    features = []
    for node_id in node_ids:
        node = graph.nodes[node_id]
        name = node.get("name", "Unknown")
        definition = node.get("def", None)
        text = f"{name}: {definition}" if definition else name
        emb = model.encode(text, convert_to_tensor=True, normalize_embeddings=True)
        features.append(emb.detach().cpu())
    return torch.stack(features)


def build_go_graph(obo_path: Path = paths.GO_OBO, output: Path = paths.GO_GRAPH) -> HeteroData:
    graph = obonet.read_obo(obo_path)
    node_ids = list(graph.nodes)
    id_to_idx = {node_id: i for i, node_id in enumerate(node_ids)}

    data = HeteroData()
    data["term"].x = encode_ontology_nodes(graph, node_ids, SentenceTransformer(TEXT_ENCODER))

    sources: dict[str, list[int]] = {}
    targets: dict[str, list[int]] = {}
    # Iterate terms through a name -> ID map, as the original build did (a name shared
    # by several terms keeps its last ID); this fixes the edge order of the graph.
    name_to_id = {node["name"]: node_id for node_id, node in graph.nodes(data=True) if "name" in node}
    for node in name_to_id.values():
        for child, parent, key in graph.out_edges(node, keys=True):
            sources.setdefault(key, []).append(id_to_idx[child])
            targets.setdefault(key, []).append(id_to_idx[parent])
    for key in sources:
        src = torch.tensor(sources[key], dtype=torch.long)
        dst = torch.tensor(targets[key], dtype=torch.long)
        data["term", key, "term"].edge_index = torch.stack([src, dst], dim=0)
        data["term", f"rev_{key}", "term"].edge_index = torch.stack([dst, src], dim=0)

    data.name_to_idx = id_to_idx  # GO ID -> term node index
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, output)
    print(f"[go] {len(node_ids)} terms, {len(sources)} relation types -> {paths.rel(output)}")
    return data


if __name__ == "__main__":
    build_go_graph()
