"""Full model: HeteroBackbone + ContextualHead.

Unified model with 4 node types: {gene, term, tissue, cell_type}.

Provides two forward modes:

* ``encode_global``: Phase 1 — backbone only, returns node embeddings.
* ``encode_contextual``: Phase 2 — backbone + cross-attention head,
  returns contextual gene embeddings conditioned on tissues, cell types,
  and GO terms.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch.nn as nn
from torch import Tensor
from torch_geometric.data import HeteroData

from .backbone import HeteroBackbone
from .config import ModelConfig
from .contextual_head import ContextualHead


class ContextualHeteroGNN(nn.Module):
    """Complete model combining backbone and contextual head.

    Parameters
    ----------
    cfg : ModelConfig
        Full model configuration.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.backbone = HeteroBackbone(cfg)
        self.contextual_head = ContextualHead(cfg)

    # ------------------------------------------------------------------
    # Graph preparation
    # ------------------------------------------------------------------

    def prepare_graph(
        self, data: HeteroData
    ) -> Tuple[
        Dict[str, Tensor],
        Dict[Tuple[str, str, str], Tensor],
        Dict[Tuple[str, str, str], Tensor],
    ]:
        """Extract and prepare dicts from a :class:`HeteroData` object.

        Collapses term-term and cell_type-cell_type edges.

        Returns ``(x_dict, edge_index_dict, edge_attr_dict)``.
        """
        x_dict: Dict[str, Tensor] = {
            "term": data["term"].x,
            "gene": data["gene"].x,
            "tissue": data["tissue"].x,
            "cell_type": data["cell_type"].x,
        }

        # Collect raw edge_index and edge_attr
        raw_ei: Dict[Tuple[str, str, str], Tensor] = {}
        raw_ea: Dict[Tuple[str, str, str], Tensor] = {}
        for et in data.edge_types:
            store = data[et]
            raw_ei[et] = store.edge_index
            if hasattr(store, "edge_attr"):
                raw_ea[et] = store.edge_attr

        # Collapse term-term edges
        edge_index_dict = HeteroBackbone.collapse_term_edges(
            raw_ei, self.cfg.term_term_relations
        )

        # Collapse cell_type-cell_type edges
        edge_index_dict = HeteroBackbone.collapse_cl_edges(
            edge_index_dict, self.cfg.cl_relations
        )

        # Keep only edge_attr for non-collapsed types
        edge_attr_dict: Dict[Tuple[str, str, str], Tensor] = {}
        for key, ea in raw_ea.items():
            if key in edge_index_dict:
                edge_attr_dict[key] = ea

        return x_dict, edge_index_dict, edge_attr_dict

    # ------------------------------------------------------------------
    # Forward modes
    # ------------------------------------------------------------------

    def encode_global(
        self, data: HeteroData
    ) -> Dict[str, Tensor]:
        """Phase 1: backbone forward only.

        Returns
        -------
        dict
            ``{"term": [N_t, d], "gene": [N_g, d], "tissue": [N_ti, d],
            "cell_type": [N_ct, d]}``
        """
        x_dict, edge_index_dict, edge_attr_dict = self.prepare_graph(data)
        return self.backbone(x_dict, edge_index_dict, edge_attr_dict)

    def encode_contextual(
        self,
        data: HeteroData,
        context_tissue_idx: Tensor,
        context_term_idx: Tensor,
        gene_idx: Optional[Tensor] = None,
        context_celltype_idx: Optional[Tensor] = None,
    ) -> Tensor:
        """Phase 2: backbone (frozen) + contextual head.

        Parameters
        ----------
        data : HeteroData
            The full heterogeneous graph.
        context_tissue_idx : Tensor  ``[N_tis]``
            Indices of tissues forming the context.
        context_term_idx : Tensor  ``[N_terms]``
            Indices of GO terms forming the context.
        gene_idx : Tensor, optional  ``[N_genes_subset]``
            If given, only produce contextual embeddings for these genes.
        context_celltype_idx : Tensor, optional  ``[N_ct]``
            Indices of cell types forming the context.

        Returns
        -------
        Tensor
            Contextual gene embeddings ``[N_genes, d]``.
        """
        h_dict = self.encode_global(data)

        h_tissue = (
            h_dict["tissue"][context_tissue_idx]
            if context_tissue_idx.numel() > 0
            else None
        )
        h_celltype = (
            h_dict["cell_type"][context_celltype_idx]
            if context_celltype_idx is not None and context_celltype_idx.numel() > 0
            else None
        )
        h_term = (
            h_dict["term"][context_term_idx]
            if context_term_idx.numel() > 0
            else None
        )

        # Select genes
        h_gene = h_dict["gene"]
        if gene_idx is not None:
            h_gene = h_gene[gene_idx]

        return self.contextual_head.contextualize(
            h_gene, h_tissue=h_tissue, h_celltype=h_celltype, h_term=h_term
        )

    # ------------------------------------------------------------------
    # Freeze / unfreeze helpers
    # ------------------------------------------------------------------

    def freeze_backbone(self) -> None:
        """Freeze backbone parameters (Phase 2)."""
        for p in self.backbone.parameters():
            p.requires_grad = False

    def get_phase2_params(self) -> List[nn.Parameter]:
        """Parameters to optimize in Phase 2 (contextual head only)."""
        return list(self.contextual_head.parameters())
