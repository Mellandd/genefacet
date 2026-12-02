"""Heterogeneous GNN backbone with input projections.

Unified model with 4 node types: {gene, term, tissue, cell_type}.

Collapses all term-term edge types into a single ``("term", "go_rel", "term")``
relation and all cell_type-cell_type edges into ``("cell_type", "cl_rel", "cell_type")``.
Uses :class:`~torch_geometric.nn.HeteroConv` with per-relation convolution layers:

* SAGEConv for unweighted edges (term-term, gene-term, cell_type-cell_type).
* TransformerConv for gene-tissue and gene-cell_type edges (uses ``edge_attr``).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import HeteroConv, SAGEConv, TransformerConv

from .config import ModelConfig

# Canonical edge types used inside the backbone (after collapsing).
EDGE_TYPES: list[Tuple[str, str, str]] = [
    ("term", "go_rel", "term"),
    ("gene", "related_to", "term"),
    ("term", "related_to", "gene"),
    ("gene", "expressed_in", "tissue"),
    ("tissue", "rev_expressed_in", "gene"),
    ("gene", "expressed_in", "cell_type"),
    ("cell_type", "rev_expressed_in", "gene"),
    ("cell_type", "cl_rel", "cell_type"),
]

# Edge types that carry edge_attr (TransformerConv).
WEIGHTED_EDGE_TYPES: set[Tuple[str, str, str]] = {
    ("gene", "expressed_in", "tissue"),
    ("tissue", "rev_expressed_in", "gene"),
    ("gene", "expressed_in", "cell_type"),
    ("cell_type", "rev_expressed_in", "gene"),
}

NODE_TYPES = ("term", "gene", "tissue", "cell_type")


class TextProjection(nn.Module):
    """MLP: Linear → LayerNorm → GELU → Linear.  Shared for term, tissue & cell_type."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class NumericProjection(nn.Module):
    """MLP for gene numeric features (15 → d_model)."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


def _build_conv_dict(
    cfg: ModelConfig,
) -> Dict[Tuple[str, str, str], nn.Module]:
    """Build one HeteroConv layer's internal conv dictionary."""
    d = cfg.d_model
    conv: Dict[Tuple[str, str, str], nn.Module] = {}
    for et in EDGE_TYPES:
        if et in WEIGHTED_EDGE_TYPES:
            heads = cfg.num_heads_gat
            conv[et] = TransformerConv(
                in_channels=d,
                out_channels=d // heads,
                heads=heads,
                edge_dim=cfg.edge_attr_dim,
                dropout=cfg.dropout,
            )
        else:
            conv[et] = SAGEConv(d, d)
    return conv


class HeteroBackbone(nn.Module):
    """Input projections + stacked HeteroConv layers with residual connections.

    Parameters
    ----------
    cfg : ModelConfig
        Full model configuration.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        # --- Input projections ---
        self.proj_text = TextProjection(cfg.term_input_dim, cfg.d_model)
        self.proj_gene = NumericProjection(cfg.gene_input_dim, cfg.d_model)

        # --- GNN layers ---
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(cfg.num_gnn_layers):
            self.convs.append(HeteroConv(_build_conv_dict(cfg), aggr="sum"))
            self.norms.append(
                nn.ModuleDict({nt: nn.LayerNorm(cfg.d_model) for nt in NODE_TYPES})
            )

        self.dropout = nn.Dropout(cfg.dropout)

    # ------------------------------------------------------------------
    # Helpers to prepare the graph for forward pass
    # ------------------------------------------------------------------

    @staticmethod
    def collapse_term_edges(
        edge_index_dict: Dict[Tuple[str, str, str], Tensor],
        term_relations: list[str],
    ) -> Dict[Tuple[str, str, str], Tensor]:
        """Merge all term-term relations into ``("term", "go_rel", "term")``."""
        collapsed_key = ("term", "go_rel", "term")
        parts: list[Tensor] = []
        new_dict: Dict[Tuple[str, str, str], Tensor] = {}

        for key, ei in edge_index_dict.items():
            src_type, rel, dst_type = key
            if src_type == "term" and dst_type == "term" and rel in term_relations:
                parts.append(ei)
            else:
                new_dict[key] = ei

        if parts:
            new_dict[collapsed_key] = torch.cat(parts, dim=1)
        return new_dict

    @staticmethod
    def collapse_cl_edges(
        edge_index_dict: Dict[Tuple[str, str, str], Tensor],
        cl_relations: list[str],
    ) -> Dict[Tuple[str, str, str], Tensor]:
        """Merge all cell_type-cell_type relations into ``("cell_type", "cl_rel", "cell_type")``."""
        collapsed_key = ("cell_type", "cl_rel", "cell_type")
        parts: list[Tensor] = []
        new_dict: Dict[Tuple[str, str, str], Tensor] = {}

        for key, ei in edge_index_dict.items():
            src_type, rel, dst_type = key
            if src_type == "cell_type" and dst_type == "cell_type" and rel in cl_relations:
                parts.append(ei)
            else:
                new_dict[key] = ei

        if parts:
            new_dict[collapsed_key] = torch.cat(parts, dim=1)
        return new_dict

    @staticmethod
    def _extract_edge_attr_dict(
        edge_index_dict: Dict[Tuple[str, str, str], Tensor],
        raw_edge_attr_dict: Dict[Tuple[str, str, str], Any],
    ) -> Dict[Tuple[str, str, str], Optional[Tensor]]:
        """Return edge_attr only for weighted edge types, None for others."""
        out: Dict[Tuple[str, str, str], Optional[Tensor]] = {}
        for key in edge_index_dict:
            if key in WEIGHTED_EDGE_TYPES and key in raw_edge_attr_dict:
                out[key] = raw_edge_attr_dict[key]
        return out

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        x_dict: Dict[str, Tensor],
        edge_index_dict: Dict[Tuple[str, str, str], Tensor],
        edge_attr_dict: Optional[Dict[Tuple[str, str, str], Tensor]] = None,
    ) -> Dict[str, Tensor]:
        """Full-graph forward pass.

        Parameters
        ----------
        x_dict : dict
            Raw node features: ``{"term": [N_t, 768], "gene": [N_g, 15],
            "tissue": [N_ti, 768], "cell_type": [N_ct, 768]}``.
        edge_index_dict : dict
            Already-collapsed edge indices.
        edge_attr_dict : dict, optional
            Edge attributes keyed by canonical edge type.

        Returns
        -------
        dict
            Embeddings ``{"term": [N_t, d], "gene": [N_g, d],
            "tissue": [N_ti, d], "cell_type": [N_ct, d]}``.
        """
        if edge_attr_dict is None:
            edge_attr_dict = {}

        # --- Project inputs ---
        h: Dict[str, Tensor] = {
            "term": self.proj_text(x_dict["term"]),
            "gene": self.proj_gene(x_dict["gene"]),
            "tissue": self.proj_text(x_dict["tissue"]),
            "cell_type": self.proj_text(x_dict["cell_type"]),
        }

        # Prepare kwargs for HeteroConv (edge_attr per relation)
        ea_dict = self._extract_edge_attr_dict(edge_index_dict, edge_attr_dict)

        # --- Message passing layers ---
        for conv, norm_dict in zip(self.convs, self.norms):
            out = conv(h, edge_index_dict, edge_attr_dict=ea_dict)
            for nt in NODE_TYPES:
                if nt in out:
                    h[nt] = self.dropout(F.gelu(norm_dict[nt](out[nt] + h[nt])))

        return h
