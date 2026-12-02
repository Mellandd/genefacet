"""Shared utilities for evaluation: model/graph/panel loading and helpers."""

from __future__ import annotations

from pathlib import Path
from dataclasses import fields
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
from torch import Tensor
from torch_geometric.data import HeteroData

from genefacet.model.config import ModelConfig
from genefacet.model.full_model import ContextualHeteroGNN


def load_graph(path: str | Path, device: str = "cpu") -> HeteroData:
    """Load the hetero graph and replace NaN in gene features."""
    data = torch.load(path, map_location=device, weights_only=False)
    gene_x = data["gene"].x
    if torch.isnan(gene_x).any():
        data["gene"].x = torch.nan_to_num(gene_x, nan=0.0)
    return data


def _cfg_from_checkpoint(raw: dict | None) -> ModelConfig:
    cfg = ModelConfig()
    if not isinstance(raw, dict):
        return cfg
    valid = {f.name for f in fields(ModelConfig)}
    for key, value in raw.items():
        if key in valid:
            setattr(cfg, key, value)
    return cfg


def load_model(
    checkpoint: str | Path,
    cfg: ModelConfig | None = None,
    device: str = "cpu",
    strict: bool = True,
) -> ContextualHeteroGNN:
    """Instantiate model and load checkpoint weights.

    Supports plain ``state_dict`` checkpoints (the primary model) and payloads
    ``{"state_dict": ..., "config": ...}`` written by ``genefacet.model.train``;
    unknown config keys from older runs are ignored.
    """
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    if isinstance(payload, dict) and "state_dict" in payload:
        state = payload["state_dict"]
        if cfg is None:
            cfg = _cfg_from_checkpoint(payload.get("config"))
    else:
        state = payload
        if cfg is None:
            cfg = ModelConfig()

    model = ContextualHeteroGNN(cfg)
    model.load_state_dict(state, strict=strict)
    model.to(device)
    model.eval()
    return model


def load_panels(panel_dir: str | Path) -> Dict[str, List[str]]:
    """Load Genomics England panels from TSV files.

    Returns
    -------
    dict
        ``{panel_name: [gene_symbol, ...]}``
    """
    panel_dir = Path(panel_dir)
    panels: Dict[str, List[str]] = {}
    for tsv in sorted(panel_dir.glob("*.tsv")):
        df = pd.read_csv(tsv, sep="\t")
        genes = df["Gene Symbol"].dropna().unique().tolist()
        panel_name = tsv.stem
        if genes:
            panels[panel_name] = genes
    return panels


def genes_to_idx(
    symbols: List[str], gene_to_idx: Dict[str, int]
) -> Tensor:
    """Map gene symbols to graph node indices, dropping unknown genes."""
    idx = [gene_to_idx[g] for g in symbols if g in gene_to_idx]
    return torch.tensor(idx, dtype=torch.long)


def _has_cell_types(data: HeteroData) -> bool:
    """Check if the graph has cell_type nodes."""
    return "cell_type" in data.node_types


def contextual_from_precomputed(
    model: "ContextualHeteroGNN",
    h_dict: Dict[str, "Tensor"],
    tis: "Tensor",
    terms: "Tensor",
    gene_idx: "Tensor | None" = None,
    celltypes: "Tensor | None" = None,
) -> "Tensor":
    """Run the contextual head using pre-computed backbone embeddings.

    Avoids re-running the backbone (which is frozen in phase 2) on every
    context, saving significant compute during evaluation loops.
    """
    h_tissue = h_dict["tissue"][tis] if tis.numel() > 0 else None
    h_celltype = (
        h_dict["cell_type"][celltypes]
        if celltypes is not None and celltypes.numel() > 0 and "cell_type" in h_dict
        else None
    )
    h_term = h_dict["term"][terms] if terms.numel() > 0 else None
    h_gene = h_dict["gene"]
    if gene_idx is not None:
        h_gene = h_gene[gene_idx]
    return model.contextual_head.contextualize(
        h_gene, h_tissue=h_tissue, h_celltype=h_celltype, h_term=h_term
    )


def build_context_for_panel(
    panel_gene_idx: Tensor,
    data: HeteroData,
    top_k_tissues: int = 5,
    top_k_celltypes: int = 0,
    min_gene_overlap: int = 2,
    max_terms: int = 15,
    min_fold: float = 1.5,
) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
    """Automatically build a biological context for a gene panel.

    Context sizes are **adaptive**: only tissues/cell_types/terms that exceed
    ``min_fold`` enrichment over background are included, up to the
    specified caps.  This prevents diluting the context with tokens that
    are merely present rather than genuinely specific to this panel.

    Parameters
    ----------
    panel_gene_idx : Tensor
        Indices of genes in the panel.
    data : HeteroData
        The full graph.
    top_k_tissues : int
        Hard cap on tissues (0 = no tissues).
    top_k_celltypes : int
        Hard cap on cell types (0 = no cell types).
    min_gene_overlap : int
        Minimum panel genes annotated with a GO term to consider it.
    max_terms : int
        Hard cap on GO terms (0 = no terms).
    min_fold : float
        Minimum fold enrichment ``(panel_mean / bg_mean)`` required for
        both tissues and GO terms (0 = no threshold, fixed-size behaviour).

    Returns
    -------
    tissue_idx, term_idx, celltype_idx : Tensor, Tensor, Tensor | None
    """
    gt_ei = data["gene", "expressed_in", "tissue"].edge_index
    gt_w = data["gene", "expressed_in", "tissue"].edge_weight
    num_tissues = int(data["tissue"].num_nodes)
    N_total = float(data["gene"].num_nodes)

    dev = gt_ei.device
    panel_gene_idx = panel_gene_idx.to(dev)
    n_panel = float(panel_gene_idx.size(0))

    # --- Tissues: top-K by fold enrichment (panel mean / background mean) ---
    gene_mask = torch.isin(gt_ei[0], panel_gene_idx)
    tis_nodes = gt_ei[1, gene_mask]
    tis_weights = gt_w[gene_mask].float()

    panel_tis_sum = torch.zeros(num_tissues, dtype=torch.float, device=dev)
    if tis_nodes.numel() > 0:
        panel_tis_sum.scatter_add_(0, tis_nodes, tis_weights)

    bg_tis_sum = torch.zeros(num_tissues, dtype=torch.float, device=dev)
    bg_tis_sum.scatter_add_(0, gt_ei[1], gt_w.float())

    tis_fold = (panel_tis_sum / n_panel) / (bg_tis_sum / N_total + 1e-8)

    expressed = (panel_tis_sum > 0).nonzero(as_tuple=True)[0]
    if min_fold > 0:
        expressed = expressed[tis_fold[expressed] >= min_fold]
    k = min(top_k_tissues, expressed.numel())
    if k > 0:
        _, top_order = torch.topk(tis_fold[expressed], k)
        tissue_idx = expressed[top_order]
    else:
        tissue_idx = torch.tensor([], dtype=torch.long, device=dev)

    # --- Cell types: top-K by fold enrichment (same algorithm) ---
    celltype_idx = None
    if top_k_celltypes > 0 and _has_cell_types(data):
        try:
            gct_ei = data["gene", "expressed_in", "cell_type"].edge_index
            gct_w = data["gene", "expressed_in", "cell_type"].edge_weight
        except KeyError:
            gct_ei = None

        if gct_ei is not None:
            num_ct = int(data["cell_type"].num_nodes)
            ct_mask = torch.isin(gct_ei[0], panel_gene_idx)
            ct_nodes = gct_ei[1, ct_mask]
            ct_weights = gct_w[ct_mask].float()

            panel_ct_sum = torch.zeros(num_ct, dtype=torch.float, device=dev)
            if ct_nodes.numel() > 0:
                panel_ct_sum.scatter_add_(0, ct_nodes, ct_weights)

            bg_ct_sum = torch.zeros(num_ct, dtype=torch.float, device=dev)
            bg_ct_sum.scatter_add_(0, gct_ei[1], gct_w.float())

            ct_fold = (panel_ct_sum / n_panel) / (bg_ct_sum / N_total + 1e-8)

            ct_expressed = (panel_ct_sum > 0).nonzero(as_tuple=True)[0]
            if min_fold > 0:
                ct_expressed = ct_expressed[ct_fold[ct_expressed] >= min_fold]
            k_ct = min(top_k_celltypes, ct_expressed.numel())
            if k_ct > 0:
                _, ct_top_order = torch.topk(ct_fold[ct_expressed], k_ct)
                celltype_idx = ct_expressed[ct_top_order]
            else:
                celltype_idx = torch.tensor([], dtype=torch.long, device=dev)

    # --- GO terms: candidates by min overlap, ranked by fold enrichment ---
    # Multiple evidence records for one gene/term must count as one gene.
    gterm_ei = torch.unique(data["gene", "related_to", "term"].edge_index, dim=1)
    num_terms = int(data["term"].num_nodes)

    term_mask = torch.isin(gterm_ei[0], panel_gene_idx)
    term_nodes = gterm_ei[1, term_mask]
    term_count = torch.zeros(num_terms, dtype=torch.long, device=dev)
    if term_nodes.numel() > 0:
        term_count.scatter_add_(0, term_nodes, torch.ones_like(term_nodes))

    bg_term_count = torch.zeros(num_terms, dtype=torch.long, device=dev)
    bg_term_count.scatter_add_(
        0, gterm_ei[1], torch.ones(gterm_ei.shape[1], dtype=torch.long, device=dev)
    )

    if max_terms == 0:
        term_idx = torch.tensor([], dtype=torch.long, device=dev)
    else:
        cand_idx = (term_count >= min_gene_overlap).nonzero(as_tuple=True)[0]
        if cand_idx.numel() > 0:
            fold = (term_count[cand_idx].float() / n_panel) / (
                bg_term_count[cand_idx].float() / N_total + 1e-8
            )
            if min_fold > 0:
                keep = fold >= min_fold
                cand_idx = cand_idx[keep]
                fold = fold[keep]
            order = torch.argsort(fold, descending=True, stable=True)
            term_idx = cand_idx[order]
            if max_terms > 0:
                term_idx = term_idx[:max_terms]
        else:
            term_idx = cand_idx

    return tissue_idx, term_idx, celltype_idx
