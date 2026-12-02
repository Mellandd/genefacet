"""Reference gene representations: loaders for fixed embeddings and GO semantic similarity.

* Node2Vec and Onto2Vec (trained on the same graph, ``genefacet.embeddings.node2vec_onto2vec``).
* Gene2Vec, ESM-2, Geneformer and scGPT tables aligned to ``data.gene_to_idx``
  (``genefacet.embeddings.foundation_models``).
* Resnik and Lin best-match-average similarity over GO biological process via ``go3``.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import go3
import numpy as np
import torch
from gensim.models import Word2Vec
from torch import Tensor
from torch_geometric.data import HeteroData


def load_generic_gene_embeddings(path: str | Path, data: HeteroData) -> Tensor:
    """Load a pre-computed [N_gene, d] gene embedding tensor.

    Used for SOTA baselines (Gene2Vec, ESM-2, Geneformer, scGPT) whose
    generation script already aligns the tensor to ``data.gene_to_idx``
    ordering.  The tensor must have exactly ``data["gene"].num_nodes`` rows.
    """
    emb = torch.load(str(path), map_location="cpu", weights_only=True)
    n_genes = int(data["gene"].num_nodes)
    if emb.shape[0] != n_genes:
        raise ValueError(
            f"Embedding at {path} has {emb.shape[0]} rows but graph has {n_genes} genes."
        )
    return emb.float()


def load_node2vec_gene_embeddings(
    path: str | Path, data: HeteroData
) -> Tensor:
    """Extract gene-only embeddings from a homogeneous Node2Vec tensor."""
    all_emb = torch.load(str(path), map_location="cpu", weights_only=True)
    offset = 0
    for nt in data.node_types:
        if nt == "gene":
            break
        offset += int(data[nt].num_nodes)
    n_genes = int(data["gene"].num_nodes)
    return all_emb[offset : offset + n_genes]


def load_onto2vec_gene_embeddings(
    path: str | Path, data: HeteroData
) -> Tensor:
    """Build a gene embedding tensor from an Onto2Vec Word2Vec model."""
    model = Word2Vec.load(str(path))
    n_genes = int(data["gene"].num_nodes)
    dim = model.vector_size
    idx_to_gene = {v: k for k, v in data.gene_to_idx.items()}
    embeddings = torch.zeros(n_genes, dim)
    for i in range(n_genes):
        symbol = idx_to_gene[i]
        if symbol in model.wv:
            embeddings[i] = torch.from_numpy(model.wv[symbol].copy())
    return embeddings


class GO3Similarity:
    """Wrapper around the go3 library for gene distance matrices."""

    def __init__(self, obo_path: str, gaf_path: str) -> None:
        go3.load_go_terms(obo_path)
        self.annotations = go3.load_gaf(gaf_path)
        self.counter = go3.build_term_counter(self.annotations)
        self._invalid_genes: set[str] = set()

    def pairwise_similarities(
        self,
        genes_a: List[str],
        genes_b: List[str],
        method: str = "lin",
        ontology: str = "BP",
        groupwise: str = "bma",
    ) -> np.ndarray:
        """Compute similarity matrix [len(a), len(b)] via go3 batch API.

        Returns *similarities* (not distances).
        """
        pairs = [(a, b) for a in genes_a for b in genes_b]
        if not pairs:
            return np.array([]).reshape(0, 0)
        sims = go3.compare_gene_pairs_batch(
            pairs, ontology, method, groupwise, self.counter
        )
        return np.array(sims).reshape(len(genes_a), len(genes_b))

    def filter_valid(self, gene_symbols: List[str]) -> List[str]:
        """Return only genes not in the known-invalid set."""
        return [g for g in gene_symbols if g not in self._invalid_genes]
