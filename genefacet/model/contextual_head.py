"""Cross-attention contextual head.

Given backbone gene embeddings and the cached embeddings of the context nodes
(tissues, cell types and GO terms), the head re-embeds every gene with
multi-head cross-attention: queries are genes, keys and values are context
tokens. Context tokens of all types are concatenated into one sequence without
type embeddings, so the same parameters accept any non-empty combination.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from .config import ModelConfig


class CrossAttentionBlock(nn.Module):
    """CrossAttn -> Add&Norm -> FFN -> Add&Norm."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, query: Tensor, context: Tensor) -> Tensor:
        """``query`` [N_genes, d] (or batched), ``context`` [N_ctx, d]; returns query-shaped output."""
        squeezed = query.dim() == 2
        if squeezed:
            query, context = query.unsqueeze(0), context.unsqueeze(0)
        attn_out, _ = self.cross_attn(query, context, context)
        x = self.norm1(query + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x.squeeze(0) if squeezed else x


class ContextualHead(nn.Module):
    """Stack of :class:`CrossAttentionBlock` layers."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.layers = nn.ModuleList(
            [CrossAttentionBlock(cfg.d_model, cfg.num_heads_context, cfg.dropout)
             for _ in range(cfg.num_context_layers)]
        )

    def contextualize(
        self,
        h_gene: Tensor,
        h_tissue: Optional[Tensor] = None,
        h_celltype: Optional[Tensor] = None,
        h_term: Optional[Tensor] = None,
    ) -> Tensor:
        """Contextual gene embeddings given tissue, cell-type and GO-term tokens (any may be empty)."""
        parts = [x for x in (h_tissue, h_celltype, h_term) if x is not None and x.numel() > 0]
        if not parts:
            raise ValueError("ContextualHead requires at least one context token.")
        return self.forward(h_gene, torch.cat(parts, dim=-2))

    def forward(self, h_gene: Tensor, h_context: Tensor) -> Tensor:
        x = h_gene
        for layer in self.layers:
            x = layer(x, h_context)
        return x
