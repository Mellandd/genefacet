"""Level 3 — Genomics England panel evaluation.

For each disease panel, automatically builds a biological context (tissues +
GO terms) and measures how well the panel genes cluster together under
global vs contextual embeddings.

Includes a **negative-context control**: the same panel genes are also
evaluated under a random context that avoids the panel's actual tissues and
GO terms.  If the contextual head is responding to biological context rather
than just applying a generic transformation, the negative-context metrics
should stay close to the global baseline.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import HeteroData

from genefacet.model.full_model import ContextualHeteroGNN

from .utils import (
    build_context_for_panel,
    contextual_from_precomputed,
    genes_to_idx,
    load_panels,
)


def _cosine_distances(h: Tensor) -> Tensor:
    """Pairwise cosine distances for a set of embeddings [N, d]."""
    h = F.normalize(h, dim=-1)
    sim = h @ h.t()
    return 1.0 - sim


def _intra_distance(h: Tensor) -> float:
    """Mean pairwise cosine distance within a set of embeddings."""
    if h.size(0) < 2:
        return 0.0
    dist = _cosine_distances(h)
    n = h.size(0)
    mask = torch.triu(
        torch.ones(n, n, dtype=torch.bool, device=h.device), diagonal=1
    )
    return float(dist[mask].mean())


def _inter_distance(h_panel: Tensor, h_others: Tensor, sample: int = 500) -> float:
    """Mean cosine distance between panel genes and a sample of other genes."""
    if h_panel.size(0) == 0 or h_others.size(0) == 0:
        return 0.0
    if h_others.size(0) > sample:
        idx = torch.randperm(h_others.size(0))[:sample]
        h_others = h_others[idx]
    h_p = F.normalize(h_panel, dim=-1)
    h_o = F.normalize(h_others, dim=-1)
    sim = h_p @ h_o.t()
    return float((1.0 - sim).mean())


def _silhouette_panel(h_panel: Tensor, h_others: Tensor, sample: int = 500) -> float:
    """Simplified silhouette score for one panel vs rest.

    For each gene in the panel:
        a = mean distance to other panel genes
        b = mean distance to non-panel genes
        s = (b - a) / max(a, b)
    """
    if h_panel.size(0) < 2 or h_others.size(0) == 0:
        return 0.0

    if h_others.size(0) > sample:
        idx = torch.randperm(h_others.size(0))[:sample]
        h_others = h_others[idx]

    h_p = F.normalize(h_panel, dim=-1)
    h_o = F.normalize(h_others, dim=-1)

    intra_sim = h_p @ h_p.t()  # [N_p, N_p]
    inter_sim = h_p @ h_o.t()  # [N_p, N_o]

    n = h_p.size(0)
    # Diagonal is 1 (normalized), so 1 - intra_sim[i,i] = 0 → safe to include in sum
    a = (1.0 - intra_sim).sum(dim=1) / (n - 1)  # [N_p]
    b = (1.0 - inter_sim).mean(dim=1)             # [N_p]
    denom = torch.maximum(a, b)
    s = torch.where(denom > 0, (b - a) / denom, torch.zeros_like(denom))
    return float(s.mean().item())


def _panel_metrics(
    h_panel: Tensor, h_others: Tensor
) -> Tuple[float, float, float, float]:
    """Return (intra, inter, ratio, silhouette) for one embedding set."""
    if h_others.size(0) > 500:
        generator = torch.Generator(device=h_others.device).manual_seed(0)
        idx = torch.randperm(
            h_others.size(0), generator=generator, device=h_others.device
        )[:500]
        h_others = h_others[idx]
    intra = _intra_distance(h_panel)
    inter = _inter_distance(h_panel, h_others)
    ratio = inter / max(intra, 1e-8)
    sil = _silhouette_panel(h_panel, h_others)
    return intra, inter, ratio, sil


def _build_random_context(
    panel_idx: Tensor,
    data: HeteroData,
    n_tissues: int = 5,
    n_terms: int = 20,
    n_celltypes: int = 0,
    seed: Optional[int] = None,
) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
    """Build a random context that avoids the panel's actual tissues/terms/cell_types.

    Parameters
    ----------
    panel_idx : Tensor
        Graph node indices of panel genes.
    data : HeteroData
        Full graph.
    n_tissues : int
        Number of random tissues to sample (same count as correct context).
    n_terms : int
        Number of random GO terms to sample.
    n_celltypes : int
        Number of random cell types to sample.
    seed : int, optional
        For reproducibility.

    Returns
    -------
    neg_tis, neg_terms, neg_ct : Tensor, Tensor, Tensor | None
    """
    gen = torch.Generator()
    if seed is not None:
        gen.manual_seed(seed)

    num_tissues = int(data["tissue"].num_nodes)
    num_terms = int(data["term"].num_nodes)

    # Collect the panel's actual top tissues (to exclude).
    gt_ei = data["gene", "expressed_in", "tissue"].edge_index
    gt_w = data["gene", "expressed_in", "tissue"].edge_weight
    dev = gt_ei.device
    panel_idx = panel_idx.to(dev)

    gene_mask_tis = torch.isin(gt_ei[0], panel_idx)
    tis_nodes = gt_ei[1, gene_mask_tis]
    tis_weights = gt_w[gene_mask_tis].float()
    tissue_score = torch.zeros(num_tissues, dtype=torch.float, device=dev)
    if tis_nodes.numel() > 0:
        tissue_score.scatter_add_(0, tis_nodes, tis_weights)
    n_nonzero_tis = int((tissue_score > 0).sum().item())
    k_tis = min(n_tissues, n_nonzero_tis)
    correct_tis = torch.topk(tissue_score, k_tis).indices if k_tis > 0 else torch.tensor([], dtype=torch.long, device=dev)

    # Collect GO terms annotating panel genes (to exclude).
    gterm_ei = data["gene", "related_to", "term"].edge_index
    gene_mask_term = torch.isin(gterm_ei[0], panel_idx)
    panel_term_idx = gterm_ei[1, gene_mask_term].unique()

    # Sample random tissues excluding the panel's top tissues.
    all_tis = torch.arange(num_tissues, device=dev)
    valid_tis = all_tis[~torch.isin(all_tis, correct_tis)]
    if valid_tis.numel() < n_tissues:
        valid_tis = all_tis  # fallback (rare edge case)
    perm_t = torch.randperm(valid_tis.numel(), generator=gen)[:n_tissues]
    neg_tis = valid_tis[perm_t].cpu()

    # Sample random GO terms excluding terms annotating panel genes.
    all_terms = torch.arange(num_terms, device=dev)
    valid_terms = all_terms[~torch.isin(all_terms, panel_term_idx)]
    if valid_terms.numel() < n_terms:
        valid_terms = all_terms  # fallback
    perm_k = torch.randperm(valid_terms.numel(), generator=gen)[:n_terms]
    neg_terms = valid_terms[perm_k].cpu()

    # Cell types
    neg_ct = None
    if n_celltypes > 0 and "cell_type" in data.node_types:
        try:
            gct_ei = data["gene", "expressed_in", "cell_type"].edge_index
        except KeyError:
            gct_ei = None

        if gct_ei is not None:
            num_ct = int(data["cell_type"].num_nodes)
            expressed_ct = gct_ei[1].unique()

            ct_mask = torch.isin(gct_ei[0], panel_idx)
            ct_nodes = gct_ei[1, ct_mask]
            ct_score = torch.zeros(num_ct, dtype=torch.float, device=dev)
            if ct_nodes.numel() > 0:
                gct_w = data["gene", "expressed_in", "cell_type"].edge_weight
                ct_score.scatter_add_(0, ct_nodes, gct_w[ct_mask].float())
            n_nonzero_ct = int((ct_score > 0).sum().item())
            k_ct = min(n_celltypes, n_nonzero_ct)
            correct_ct = torch.topk(ct_score, k_ct).indices if k_ct > 0 else torch.tensor([], dtype=torch.long, device=dev)

            valid_ct = expressed_ct[~torch.isin(expressed_ct, correct_ct)]
            if valid_ct.numel() < n_celltypes:
                valid_ct = expressed_ct
            perm_ct = torch.randperm(valid_ct.numel(), generator=gen)[:n_celltypes]
            neg_ct = valid_ct[perm_ct].cpu()
        else:
            neg_ct = torch.tensor([], dtype=torch.long)

    return neg_tis, neg_terms, neg_ct


# Context variants evaluated per panel: (label, n_tissues, max_terms, n_celltypes)
# Each variant tests a different "shape" of context.
_CTX_VARIANTS: List[Tuple[str, int, int, int]] = [
    ("tis",          5,  0, 0),   # top-5 tissues, no GO terms, no cell types
    ("ct",           0,  0, 5),   # top-5 cell types, no tissues, no GO terms
    ("terms",        0, 15, 0),   # top-15 GO terms, no tissues, no cell types
    ("combined",     3, 10, 0),   # top-3 tissues + top-10 GO terms
    ("terms_ct",     0, 10, 3),   # top-10 GO terms + top-3 cell types
    ("combined_ct",  3, 10, 3),   # top-3 tissues + top-10 GO terms + top-3 cell types
    ("tis_ct",       3,  0, 3),   # top-3 tissues + top-3 cell types
]
# Negative-context control: size matches the combined_ct variant.
_NEG_N_TISSUES = 3
_NEG_N_TERMS = 10
_NEG_N_CELLTYPES = 3
_N_NEG_CONTEXTS = 5   # draws with seeds 0..N-1 → report mean ± std


@torch.no_grad()
def panel_evaluation(
    model: ContextualHeteroGNN,
    data: HeteroData,
    panel_dir: str,
    device: str = "cpu",
    min_gene_overlap: int = 2,
) -> pd.DataFrame:
    """Evaluate all Genomics England panels.

    For each panel computes clustering metrics under:

    * **global** — backbone only (no context).
    * **ctx_{tis}** — top-5 tissues only.
      If none reaches 1.5-fold enrichment, use the single highest-fold
      expressed tissue so that tissue conditions remain evaluable.
    * **ctx_{terms}** — top-15 GO terms only.
    * **ctx_{combined}** — top-3 tissues + top-10 GO terms.
    * **ctx_{terms_ct}** — top-10 GO terms + top-3 cell types.
    * **neg (mean ± std)** — :data:`_N_NEG_CONTEXTS` random wrong contexts
      (combined size), used as the null baseline.

    Returns a DataFrame with one row per panel.
    """
    model.eval()
    panels = load_panels(panel_dir)
    gene_to_idx_map = data.gene_to_idx
    data_dev = data.to(device)

    # Pre-compute backbone once — frozen in phase 2.
    h_dict = model.encode_global(data_dev)
    n_genes = int(data["gene"].num_nodes)

    rows: List[Dict] = []

    for panel_name, gene_symbols in panels.items():
        panel_idx = genes_to_idx(gene_symbols, gene_to_idx_map)
        if panel_idx.size(0) < 2:
            continue

        panel_idx_dev = panel_idx.to(device)
        all_gene_idx = torch.arange(n_genes, device=device)
        other_mask = ~torch.isin(all_gene_idx, panel_idx_dev)

        # --- Global ---
        h_panel_g = h_dict["gene"][panel_idx_dev]
        h_others_g = h_dict["gene"][other_mask]
        intra_g, inter_g, ratio_g, sil_g = _panel_metrics(h_panel_g, h_others_g)

        row: Dict = {
            "panel": panel_name,
            "n_genes_total": len(gene_symbols),
            "n_genes_in_graph": int(panel_idx.size(0)),
            "intra_dist_global": intra_g,
            "inter_dist_global": inter_g,
            "ratio_global": ratio_g,
            "silhouette_global": sil_g,
        }

        # --- Context variants ---
        any_valid = False
        for v_label, n_tis, max_t, n_ct in _CTX_VARIANTS:
            tissue_idx, term_idx, celltype_idx = build_context_for_panel(
                panel_idx, data,
                top_k_tissues=n_tis,
                top_k_celltypes=n_ct,
                min_gene_overlap=min_gene_overlap,
                max_terms=max_t,
            )
            if n_tis > 0 and tissue_idx.numel() == 0:
                tissue_idx, _, _ = build_context_for_panel(
                    panel_idx, data,
                    top_k_tissues=1,
                    top_k_celltypes=0,
                    min_gene_overlap=min_gene_overlap,
                    max_terms=0,
                    min_fold=0.0,
                )
            row[f"n_ctx_tis_{v_label}"] = int(tissue_idx.numel())
            row[f"n_ctx_terms_{v_label}"] = int(term_idx.numel())
            row[f"n_ctx_ct_{v_label}"] = int(celltype_idx.numel()) if celltype_idx is not None else 0

            has_ctx = tissue_idx.numel() > 0 or term_idx.numel() > 0
            if celltype_idx is not None:
                has_ctx = has_ctx or celltype_idx.numel() > 0

            if not has_ctx:
                for m in ("intra_dist", "inter_dist", "ratio", "silhouette"):
                    row[f"{m}_ctx_{v_label}"] = float("nan")
                continue

            any_valid = True
            ct_dev = celltype_idx.to(device) if celltype_idx is not None else None
            h_ctx = contextual_from_precomputed(
                model, h_dict, tissue_idx.to(device), term_idx.to(device),
                celltypes=ct_dev
            )
            intra_c, inter_c, ratio_c, sil_c = _panel_metrics(
                h_ctx[panel_idx_dev], h_ctx[other_mask]
            )
            row[f"intra_dist_ctx_{v_label}"] = intra_c
            row[f"inter_dist_ctx_{v_label}"] = inter_c
            row[f"ratio_ctx_{v_label}"] = ratio_c
            row[f"silhouette_ctx_{v_label}"] = sil_c

        if not any_valid:
            continue

        # --- Multiple negative contexts (mean ± std) ---
        neg_ratios: List[float] = []
        neg_sils: List[float] = []
        for seed in range(_N_NEG_CONTEXTS):
            neg_tis, neg_terms, neg_ct = _build_random_context(
                panel_idx, data,
                n_tissues=_NEG_N_TISSUES,
                n_terms=_NEG_N_TERMS,
                n_celltypes=_NEG_N_CELLTYPES,
                seed=seed,
            )
            neg_ct_dev = neg_ct.to(device) if neg_ct is not None else None
            h_neg = contextual_from_precomputed(
                model, h_dict, neg_tis.to(device), neg_terms.to(device),
                celltypes=neg_ct_dev
            )
            _, _, ratio_neg, sil_neg = _panel_metrics(
                h_neg[panel_idx_dev], h_neg[other_mask]
            )
            neg_ratios.append(ratio_neg)
            neg_sils.append(sil_neg)

        row["ratio_neg_mean"] = float(np.mean(neg_ratios))
        row["ratio_neg_std"] = float(np.std(neg_ratios))
        row["silhouette_neg_mean"] = float(np.mean(neg_sils))
        row["silhouette_neg_std"] = float(np.std(neg_sils))

        rows.append(row)

    return pd.DataFrame(rows)


def describe_panel_contexts(
    panels: Dict[str, List[str]],
    data: HeteroData,
    gene_to_idx_map: Dict[str, int],
    min_gene_overlap: int = 2,
    min_fold: float = 1.5,
) -> pd.DataFrame:
    """Describe biological contexts for each Genomics England panel.

    Reports one row per panel × context variant (tis / terms / combined),
    showing tissue names with fold enrichment and GO term IDs with fold
    enrichment + overlap count.  Uses the same logic as
    :func:`panel_evaluation` so the CSV reflects what the model actually sees.

    Parameters
    ----------
    panels : dict
        ``{panel_name: [gene_symbol, ...]}`` from :func:`load_panels`.
    data : HeteroData
        Full graph (CPU).
    gene_to_idx_map : dict
        ``{gene_symbol: graph_node_index}`` from ``data.gene_to_idx``.
    min_gene_overlap, min_fold
        Forwarded to :func:`.build_context_for_panel`.

    Returns
    -------
    pd.DataFrame
        Columns: panel | variant | n_genes_in_graph
                 | n_context_tissues | tissues
                 | n_context_terms   | go_terms
    """
    idx_to_tissue = {v: k for k, v in data["tissue"].node_names.items()}
    idx_to_goid = {v: k for k, v in data.name_to_idx.items()}
    idx_to_ct = None
    if "cell_type" in data.node_types and hasattr(data["cell_type"], "node_names"):
        idx_to_ct = {v: k for k, v in data["cell_type"].node_names.items()}

    # Pre-compute background for fold enrichment display
    gt_ei = data["gene", "expressed_in", "tissue"].edge_index
    gt_w = data["gene", "expressed_in", "tissue"].edge_weight.float()
    gterm_ei = data["gene", "related_to", "term"].edge_index
    num_tissues = int(data["tissue"].num_nodes)
    num_terms = int(data["term"].num_nodes)
    N_total = float(data["gene"].num_nodes)
    dev = gt_ei.device

    bg_tis = torch.zeros(num_tissues, device=dev)
    bg_tis.scatter_add_(0, gt_ei[1], gt_w)

    bg_terms = torch.zeros(num_terms, dtype=torch.long, device=dev)
    bg_terms.scatter_add_(0, gterm_ei[1], torch.ones(gterm_ei.shape[1], dtype=torch.long, device=dev))

    # Cell type background
    bg_ct = None
    gct_ei = None
    gct_w = None
    num_ct = 0
    if "cell_type" in data.node_types:
        try:
            gct_ei = data["gene", "expressed_in", "cell_type"].edge_index
            gct_w = data["gene", "expressed_in", "cell_type"].edge_weight.float()
            num_ct = int(data["cell_type"].num_nodes)
            bg_ct = torch.zeros(num_ct, device=dev)
            bg_ct.scatter_add_(0, gct_ei[1], gct_w)
        except KeyError:
            pass

    rows: List[Dict] = []
    for panel_name, gene_symbols in panels.items():
        panel_idx = genes_to_idx(gene_symbols, gene_to_idx_map)
        if panel_idx.size(0) < 2:
            continue
        n_panel = float(panel_idx.size(0))

        for v_label, n_tis, max_t, n_ct in _CTX_VARIANTS:
            tissue_idx, term_idx, celltype_idx = build_context_for_panel(
                panel_idx, data,
                top_k_tissues=n_tis,
                top_k_celltypes=n_ct,
                min_gene_overlap=min_gene_overlap,
                max_terms=max_t,
                min_fold=min_fold,
            )
            tissue_idx_dev = tissue_idx.to(dev)
            term_idx_dev = term_idx.to(dev)
            ct_idx_dev = celltype_idx.to(dev) if celltype_idx is not None else None

            # Fold enrichment for tissues
            panel_idx_dev = panel_idx.to(dev)
            gene_mask = torch.isin(gt_ei[0], panel_idx_dev)
            tis_nodes = gt_ei[1, gene_mask]
            tis_w = gt_w[gene_mask]
            panel_tis = torch.zeros(num_tissues, device=dev)
            if tis_nodes.numel() > 0:
                panel_tis.scatter_add_(0, tis_nodes, tis_w)

            tissue_strs = [
                f"{idx_to_tissue.get(int(t), str(int(t)))} "
                f"(fold={(panel_tis[t] / n_panel) / (bg_tis[t] / N_total + 1e-8):.1f})"
                for t in tissue_idx_dev
            ]

            # Fold enrichment for GO terms
            term_mask = torch.isin(gterm_ei[0], panel_idx_dev)
            term_nodes = gterm_ei[1, term_mask]
            panel_terms = torch.zeros(num_terms, dtype=torch.long, device=dev)
            if term_nodes.numel() > 0:
                panel_terms.scatter_add_(0, term_nodes, torch.ones_like(term_nodes))

            go_strs = [
                f"{idx_to_goid.get(int(t), str(int(t)))} "
                f"(k={int(panel_terms[t])}, K={int(bg_terms[t])}, "
                f"fold={(panel_terms[t].float() / n_panel) / (bg_terms[t].float() / N_total + 1e-8):.1f})"
                for t in term_idx_dev
            ]

            # Cell type descriptions
            ct_strs = []
            if ct_idx_dev is not None and ct_idx_dev.numel() > 0 and bg_ct is not None:
                ct_mask = torch.isin(gct_ei[0], panel_idx_dev)
                ct_nodes = gct_ei[1, ct_mask]
                panel_ct = torch.zeros(num_ct, device=dev)
                if ct_nodes.numel() > 0:
                    panel_ct.scatter_add_(0, ct_nodes, gct_w[ct_mask])
                ct_strs = [
                    f"{idx_to_ct.get(int(c), str(int(c))) if idx_to_ct else str(int(c))} "
                    f"(fold={(panel_ct[c] / n_panel) / (bg_ct[c] / N_total + 1e-8):.1f})"
                    for c in ct_idx_dev
                ]

            rows.append({
                "panel": panel_name,
                "variant": v_label,
                "n_genes_in_graph": int(panel_idx.size(0)),
                "n_context_tissues": len(tissue_strs),
                "tissues": "; ".join(tissue_strs),
                "n_context_celltypes": len(ct_strs),
                "celltypes": "; ".join(ct_strs),
                "n_context_terms": len(go_strs),
                "go_terms": "; ".join(go_strs),
            })

    return pd.DataFrame(rows)
