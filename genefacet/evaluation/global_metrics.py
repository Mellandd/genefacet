"""Level 1 — Global embedding evaluation.

* Link prediction (AUC / AP) for sparse edge types (gene-term, term-term).
* Gene-tissue expression ranking (Spearman / Hit@K) — since gene-tissue
  edges are near-complete bipartite, link prediction is uninformative;
  we instead evaluate whether embedding similarity recovers the
  expression-level ranking.
* Neighbourhood preservation (Hit@K) per node type.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import Tensor



# -----------------------------------------------------------------------
# Link prediction (sparse edge types only)
# -----------------------------------------------------------------------

EVAL_EDGE_TYPES: List[Tuple[str, str, str]] = [
    ("gene", "related_to", "term"),
    ("term", "go_rel", "term"),
    ("cell_type", "cl_rel", "cell_type"),
]


def _split_edges(
    edge_index: Tensor, test_ratio: float = 0.10, seed: int = 42
) -> Tuple[Tensor, Tensor]:
    """Random split into train / test edge indices."""
    num_edges = edge_index.size(1)
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(num_edges, generator=gen)
    split = int(num_edges * (1 - test_ratio))
    return edge_index[:, perm[:split]], edge_index[:, perm[split:]]


def _sample_negatives(
    num_src: int, num_dst: int, num_neg: int, positive_set: set, seed: int = 42
) -> Tensor:
    """Sample random negative (src, dst) pairs not in *positive_set*."""
    gen = torch.Generator().manual_seed(seed)
    negs: list = []
    batch = max(num_neg * 2, 4096)
    while len(negs) < num_neg:
        src = torch.randint(0, num_src, (batch,), generator=gen)
        dst = torch.randint(0, num_dst, (batch,), generator=gen)
        for s, d in zip(src.tolist(), dst.tolist()):
            if (s, d) not in positive_set:
                negs.append((s, d))
                if len(negs) >= num_neg:
                    break
    arr = torch.tensor(negs[:num_neg], dtype=torch.long).t()
    return arr  # [2, num_neg]


def link_prediction_eval(
    h_dict: Dict[str, Tensor],
    edge_index_dict: Dict[Tuple[str, str, str], Tensor],
    num_nodes_dict: Dict[str, int],
    test_ratio: float = 0.10,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Compute AUC and AP for link prediction on held-out edges.

    Parameters
    ----------
    h_dict : dict
        Node embeddings ``{node_type: [N, d]}``.
    edge_index_dict : dict
        Edge indices (collapsed term-term expected).
    num_nodes_dict : dict
        ``{node_type: int}``.
    test_ratio : float
        Fraction of edges for testing.

    Returns
    -------
    dict
        ``{edge_type_str: {"auc": float, "ap": float}}``.
    """
    results: Dict[str, Dict[str, float]] = {}

    for et in EVAL_EDGE_TYPES:
        if et not in edge_index_dict:
            continue

        src_type, rel, dst_type = et
        
        # Skip if node types not in h_dict (e.g., baselines without cell_type)
        if src_type not in h_dict or dst_type not in h_dict:
            continue
        
        ei = edge_index_dict[et]
        _, test_ei = _split_edges(ei, test_ratio, seed)
        num_test = test_ei.size(1)
        if num_test == 0:
            continue

        # Positive set for negative sampling
        pos_set = set(zip(ei[0].tolist(), ei[1].tolist()))

        neg_ei = _sample_negatives(
            num_nodes_dict[src_type],
            num_nodes_dict[dst_type],
            num_test,
            pos_set,
            seed,
        )

        # Cosine similarity scores
        h_src = F.normalize(h_dict[src_type], dim=-1)
        h_dst = F.normalize(h_dict[dst_type], dim=-1)

        pos_scores = (h_src[test_ei[0]] * h_dst[test_ei[1]]).sum(-1).cpu().numpy()
        neg_scores = (h_src[neg_ei[0]] * h_dst[neg_ei[1]]).sum(-1).cpu().numpy()

        labels = np.concatenate([np.ones(num_test), np.zeros(num_test)])
        scores = np.concatenate([pos_scores, neg_scores])

        auc = float(roc_auc_score(labels, scores))
        ap = float(average_precision_score(labels, scores))

        key = f"{src_type}-{rel}-{dst_type}"
        results[key] = {"auc": auc, "ap": ap}

    # Average
    if results:
        avg_auc = np.mean([v["auc"] for v in results.values()])
        avg_ap = np.mean([v["ap"] for v in results.values()])
        results["average"] = {"auc": float(avg_auc), "ap": float(avg_ap)}

    return results


# -----------------------------------------------------------------------
# Neighbourhood preservation (Hit@K)
# -----------------------------------------------------------------------


def _graph_neighbors(
    edge_index: Tensor, num_nodes: int
) -> Dict[int, set]:
    """Build adjacency list from edge_index."""
    adj: Dict[int, set] = {i: set() for i in range(num_nodes)}
    for s, d in zip(edge_index[0].tolist(), edge_index[1].tolist()):
        adj[s].add(d)
    return adj


def hit_at_k(
    h: Tensor,
    edge_index: Tensor,
    k: int = 10,
    sample_nodes: int = 1000,
    seed: int = 42,
) -> float:
    """Fraction of graph neighbours found in top-K embedding neighbours.

    Parameters
    ----------
    h : Tensor  ``[N, d]``
        Node embeddings (all same type).
    edge_index : Tensor  ``[2, E]``
        Edges between nodes of this type.
    k : int
        Number of nearest neighbours to retrieve.
    sample_nodes : int
        Subsample nodes for efficiency.

    Returns
    -------
    float
        Mean hit rate.
    """
    num_nodes = h.size(0)
    adj = _graph_neighbors(edge_index, num_nodes)

    gen = torch.Generator().manual_seed(seed)
    nodes = torch.randperm(num_nodes, generator=gen)[:sample_nodes]

    h_norm = F.normalize(h, dim=-1)
    hits: List[float] = []

    for node in nodes.tolist():
        true_nbrs = adj[node]
        if not true_nbrs:
            continue
        # Cosine similarity with all nodes
        sim = (h_norm[node] @ h_norm.t())
        sim[node] = -float("inf")  # exclude self
        topk_idx = sim.topk(k).indices.tolist()
        overlap = len(set(topk_idx) & true_nbrs)
        hits.append(overlap / min(k, len(true_nbrs)))

    return float(np.mean(hits)) if hits else 0.0


def neighborhood_eval(
    h_dict: Dict[str, Tensor],
    edge_index_dict: Dict[Tuple[str, str, str], Tensor],
    ks: List[int] | None = None,
    sample_nodes: int = 1000,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Hit@K for same-type edges (term-term only, since gene/tissue are
    connected cross-type).

    For cross-type relations we report hit@K in the bipartite sense:
    for each gene, check if its GO term neighbours appear among the
    most similar term embeddings, and vice-versa.
    """
    if ks is None:
        ks = [10, 50]

    results: Dict[str, Dict[str, float]] = {}

    # Same-type: term-term (collapsed)
    tt_key = ("term", "go_rel", "term")
    if tt_key in edge_index_dict:
        for k in ks:
            score = hit_at_k(
                h_dict["term"], edge_index_dict[tt_key], k, sample_nodes, seed
            )
            results.setdefault("term-go_rel-term", {})[f"hit@{k}"] = score

    # Same-type: cell_type-cell_type (collapsed CL hierarchy)
    cl_key = ("cell_type", "cl_rel", "cell_type")
    if cl_key in edge_index_dict and "cell_type" in h_dict:
        for k in ks:
            score = hit_at_k(
                h_dict["cell_type"], edge_index_dict[cl_key], k,
                min(sample_nodes, h_dict["cell_type"].size(0)), seed
            )
            results.setdefault("cell_type-cl_rel-cell_type", {})[f"hit@{k}"] = score

    # Cross-type: gene → term
    gt_key = ("gene", "related_to", "term")
    if gt_key in edge_index_dict:
        ei = edge_index_dict[gt_key]
        h_gene = F.normalize(h_dict["gene"], dim=-1)
        h_term = F.normalize(h_dict["term"], dim=-1)
        num_genes = h_gene.size(0)

        gen = torch.Generator().manual_seed(seed)
        nodes = torch.randperm(num_genes, generator=gen)[:sample_nodes]

        adj: Dict[int, set] = {}
        for g, t in zip(ei[0].tolist(), ei[1].tolist()):
            adj.setdefault(g, set()).add(t)

        for k in ks:
            hits: List[float] = []
            for g in nodes.tolist():
                true_terms = adj.get(g, set())
                if not true_terms:
                    continue
                sim = h_gene[g] @ h_term.t()
                topk_idx = sim.topk(k).indices.tolist()
                overlap = len(set(topk_idx) & true_terms)
                hits.append(overlap / min(k, len(true_terms)))
            results.setdefault("gene-related_to-term", {})[f"hit@{k}"] = (
                float(np.mean(hits)) if hits else 0.0
            )

    return results


# -----------------------------------------------------------------------
# Gene-tissue expression ranking
# -----------------------------------------------------------------------


def expression_ranking_eval(
    h_dict: Dict[str, Tensor],
    edge_index: Tensor,
    edge_weight: Tensor,
    num_genes: int,
    num_tissues: int,
    sample_genes: int = 2000,
    ks: List[int] | None = None,
    seed: int = 42,
) -> Dict[str, float]:
    """Evaluate whether embedding similarity recovers expression ranking.

    Since the gene-tissue subgraph is near-complete bipartite, link
    prediction AUC is uninformative.  Instead we check:

    1. **Spearman correlation**: for each gene, correlate the cosine
       similarity to each tissue with the actual expression level
       (edge_weight = log1p TPM).
    2. **Top-K tissue retrieval**: for each gene, do the K tissues with
       highest embedding similarity overlap with the K most expressed?

    Parameters
    ----------
    h_dict : dict
        Node embeddings (needs ``"gene"`` and ``"tissue"`` keys).
    edge_index : Tensor  ``[2, E]``
        Gene-tissue edge index.
    edge_weight : Tensor  ``[E]``
        Expression level per edge (log1p TPM).
    num_genes, num_tissues : int
        Node counts.
    sample_genes : int
        Subsample genes for efficiency.
    ks : list of int
        K values for top-K retrieval.

    Returns
    -------
    dict
        ``{"spearman_mean": float, "spearman_std": float,
           "tissue_hit@K": float, ...}``
    """
    if ks is None:
        ks = [5, 10]

    h_gene = F.normalize(h_dict["gene"], dim=-1)
    h_tissue = F.normalize(h_dict["tissue"], dim=-1)

    # Build dense expression matrix [num_genes, num_tissues] (sparse → dense)
    expr = torch.zeros(num_genes, num_tissues)
    for i in range(edge_index.size(1)):
        g = int(edge_index[0, i])
        t = int(edge_index[1, i])
        expr[g, t] = edge_weight[i]

    gen = torch.Generator().manual_seed(seed)
    genes = torch.randperm(num_genes, generator=gen)[:sample_genes]

    # Cosine similarity matrix for sampled genes: [sample, num_tissues]
    sim = (h_gene[genes] @ h_tissue.t()).cpu()
    expr_sample = expr[genes]

    spearman_corrs: List[float] = []
    hit_scores: Dict[int, List[float]] = {k: [] for k in ks}

    for i in range(genes.size(0)):
        expr_row = expr_sample[i].numpy()
        sim_row = sim[i].numpy()

        # Skip genes with no expression variance (connected to 0 or 1 tissue)
        if expr_row.std() < 1e-8:
            continue

        rho, _ = spearmanr(sim_row, expr_row)
        if not np.isnan(rho):
            spearman_corrs.append(rho)

        # Top-K retrieval
        true_ranking = np.argsort(-expr_row)
        pred_ranking = np.argsort(-sim_row)
        for k in ks:
            true_top = set(true_ranking[:k].tolist())
            pred_top = set(pred_ranking[:k].tolist())
            hit_scores[k].append(len(true_top & pred_top) / k)

    results: Dict[str, float] = {
        "spearman_mean": float(np.mean(spearman_corrs)) if spearman_corrs else 0.0,
        "spearman_std": float(np.std(spearman_corrs)) if spearman_corrs else 0.0,
    }
    for k in ks:
        vals = hit_scores[k]
        results[f"tissue_hit@{k}"] = float(np.mean(vals)) if vals else 0.0

    return results


# -----------------------------------------------------------------------
# Gene-cell_type expression ranking (sparse single-cell data)
# -----------------------------------------------------------------------


def celltype_expression_ranking_eval(
    h_dict: Dict[str, Tensor],
    edge_index: Tensor,
    edge_weight: Tensor,
    num_genes: int,
    num_celltypes: int,
    sample_genes: int = 2000,
    ks: List[int] | None = None,
    seed: int = 42,
) -> Dict[str, float]:
    """Evaluate whether embedding similarity recovers cell-type expression ranking.

    Same algorithm as :func:`expression_ranking_eval` but for the sparse
    gene-cell_type subgraph. Only expressed cell types (those with at least
    one edge) are considered for ranking.

    Parameters
    ----------
    h_dict : dict
        Node embeddings (needs ``"gene"`` and ``"cell_type"`` keys).
    edge_index : Tensor  ``[2, E]``
        Gene-cell_type edge index.
    edge_weight : Tensor  ``[E]``
        Expression level per edge (log1p expression).
    num_genes, num_celltypes : int
        Node counts.
    sample_genes : int
        Subsample genes for efficiency.
    ks : list of int
        K values for top-K retrieval.

    Returns
    -------
    dict
        ``{"celltype_spearman_mean": float, "celltype_spearman_std": float,
           "celltype_hit@K": float, ...}``
    """
    if ks is None:
        ks = [5, 10]

    if "cell_type" not in h_dict:
        return {}

    h_gene = F.normalize(h_dict["gene"], dim=-1)
    h_ct = F.normalize(h_dict["cell_type"], dim=-1)

    # Find expressed cell types (those with at least one edge)
    expressed_ct = edge_index[1].unique()
    if expressed_ct.numel() == 0:
        return {}
    n_expressed = expressed_ct.numel()

    # Build sparse expression matrix only for expressed cell types
    # Map global ct indices to local indices
    ct_to_local = torch.full((num_celltypes,), -1, dtype=torch.long, device=edge_index.device)
    ct_to_local[expressed_ct] = torch.arange(n_expressed, device=edge_index.device)

    expr = torch.zeros(num_genes, n_expressed)
    local_dst = ct_to_local[edge_index[1]]
    for i in range(edge_index.size(1)):
        g = int(edge_index[0, i])
        local_c = int(local_dst[i])
        if local_c >= 0:
            expr[g, local_c] = edge_weight[i]

    gen = torch.Generator().manual_seed(seed)
    genes = torch.randperm(num_genes, generator=gen)[:sample_genes]

    # Cosine similarity with expressed cell types only
    h_ct_expressed = h_ct[expressed_ct]
    sim = (h_gene[genes] @ h_ct_expressed.t()).cpu()
    expr_sample = expr[genes]

    spearman_corrs: List[float] = []
    hit_scores: Dict[int, List[float]] = {k: [] for k in ks}

    for i in range(genes.size(0)):
        expr_row = expr_sample[i].numpy()
        sim_row = sim[i].numpy()

        if expr_row.std() < 1e-8:
            continue

        rho, _ = spearmanr(sim_row, expr_row)
        if not np.isnan(rho):
            spearman_corrs.append(rho)

        true_ranking = np.argsort(-expr_row)
        pred_ranking = np.argsort(-sim_row)
        for k in ks:
            true_top = set(true_ranking[:k].tolist())
            pred_top = set(pred_ranking[:k].tolist())
            hit_scores[k].append(len(true_top & pred_top) / k)

    results: Dict[str, float] = {
        "celltype_spearman_mean": float(np.mean(spearman_corrs)) if spearman_corrs else 0.0,
        "celltype_spearman_std": float(np.std(spearman_corrs)) if spearman_corrs else 0.0,
    }
    for k in ks:
        vals = hit_scores[k]
        results[f"celltype_hit@{k}"] = float(np.mean(vals)) if vals else 0.0

    return results
