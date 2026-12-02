"""Level 2 — Contextual head evaluation.

Three tests from CLAUDE.md, each comparing **global** (backbone only) vs
**contextual** (backbone + head) embeddings.

All tests use positive-gene anchors as centroids so comparisons stay within
the same embedding space, avoiding the cross-space bias of using tissue/term
token centroids (global space) to score contextual gene embeddings.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import Tensor
from torch_geometric.data import HeteroData

from genefacet.model.full_model import ContextualHeteroGNN
from genefacet.model.sampler import ContextSampler

from .utils import contextual_from_precomputed


# -----------------------------------------------------------------------
# Shared helper
# -----------------------------------------------------------------------


def _mean_pairwise_cosine_sim(h: Tensor) -> float:
    """Mean pairwise cosine similarity for a set of embeddings [N, d]."""
    if h.size(0) < 2:
        return 0.0
    h_n = F.normalize(h, dim=-1)
    sim = h_n @ h_n.t()  # [N, N]
    n = h.size(0)
    mask = torch.triu(
        torch.ones(n, n, dtype=torch.bool, device=h.device), diagonal=1
    )
    return float(sim[mask].mean())


# -----------------------------------------------------------------------
# Test 1 — Separation (AUC / AP)
# -----------------------------------------------------------------------


@torch.no_grad()
def separation_eval(
    model: ContextualHeteroGNN,
    data: HeteroData,
    n_contexts: int = 100,
    anchor_frac: float = 0.5,
    device: str = "cpu",
) -> Dict[str, float]:
    """Test 1: AUC / AP for separating positives from negatives.

    Positive genes are split into an anchor set (used to compute the context
    centroid in each embedding space) and an evaluation set.

    - Global: centroid = mean of anchor positives' **global** embeddings.
    - Contextual: centroid = mean of anchor positives' **contextual** embeddings.

    This ensures both comparisons happen within the same space, eliminating
    the cross-space bias of the previous token-centroid approach.
    """
    model.eval()
    data_dev = data.to(device)
    sampler = ContextSampler(data, tissues_range=(2, 8), celltypes_range=(3, 15), terms_range=(5, 30))

    # Pre-compute backbone once — it is frozen in phase 2.
    h_dict = model.encode_global(data_dev)

    aucs_g, aucs_c, aps_g, aps_c = [], [], [], []

    for _ in range(n_contexts):
        try:
            ctx = sampler.sample(num_negatives=256)
        except RuntimeError:
            continue

        tis = ctx.tissue_idx.to(device)
        ct = ctx.celltype_idx.to(device)
        terms = ctx.term_idx.to(device)
        pos = ctx.positive_gene_idx
        neg = ctx.negative_gene_idx.to(device)

        # Split positives: anchor half → centroid; eval half → scored.
        n_anchor = max(1, int(pos.size(0) * anchor_frac))
        perm = torch.randperm(pos.size(0))
        anchor_idx = pos[perm[:n_anchor]].to(device)
        eval_pos = pos[perm[n_anchor:]].to(device)

        if eval_pos.size(0) == 0:
            continue

        eval_genes = torch.cat([eval_pos, neg])
        labels = np.concatenate(
            [np.ones(eval_pos.size(0)), np.zeros(neg.size(0))]
        )
        if len(np.unique(labels)) < 2:
            continue

        # --- Global ---
        centroid_g = F.normalize(
            h_dict["gene"][anchor_idx].mean(dim=0, keepdim=True), dim=-1
        )
        h_eval_g = F.normalize(h_dict["gene"][eval_genes], dim=-1)
        scores_g = (h_eval_g @ centroid_g.t()).squeeze(-1).cpu().numpy()

        # --- Contextual ---
        h_ctx_anchor = contextual_from_precomputed(
            model, h_dict, tis, terms, gene_idx=anchor_idx, celltypes=ct
        )
        centroid_c = F.normalize(
            h_ctx_anchor.mean(dim=0, keepdim=True), dim=-1
        )
        h_ctx_eval = contextual_from_precomputed(
            model, h_dict, tis, terms, gene_idx=eval_genes, celltypes=ct
        )
        scores_c = (
            F.normalize(h_ctx_eval, dim=-1) @ centroid_c.t()
        ).squeeze(-1).cpu().numpy()

        aucs_g.append(roc_auc_score(labels, scores_g))
        aucs_c.append(roc_auc_score(labels, scores_c))
        aps_g.append(average_precision_score(labels, scores_g))
        aps_c.append(average_precision_score(labels, scores_c))

    return {
        "auc_global_mean": float(np.mean(aucs_g)) if aucs_g else 0.0,
        "auc_global_std": float(np.std(aucs_g)) if aucs_g else 0.0,
        "auc_contextual_mean": float(np.mean(aucs_c)) if aucs_c else 0.0,
        "auc_contextual_std": float(np.std(aucs_c)) if aucs_c else 0.0,
        "ap_global_mean": float(np.mean(aps_g)) if aps_g else 0.0,
        "ap_global_std": float(np.std(aps_g)) if aps_g else 0.0,
        "ap_contextual_mean": float(np.mean(aps_c)) if aps_c else 0.0,
        "ap_contextual_std": float(np.std(aps_c)) if aps_c else 0.0,
        "n_contexts_evaluated": len(aucs_g),
    }


# -----------------------------------------------------------------------
# Test 2 — Ranking (Recall@K / nDCG / MRR)
# -----------------------------------------------------------------------


def _ndcg_at_k(relevance: np.ndarray, k: int) -> float:
    """nDCG@K from a binary relevance array sorted by descending score."""
    rel = relevance[:k]
    dcg = np.sum(rel / np.log2(np.arange(2, len(rel) + 2)))
    ideal = np.sort(relevance)[::-1][:k]
    idcg = np.sum(ideal / np.log2(np.arange(2, len(ideal) + 2)))
    return float(dcg / idcg) if idcg > 0 else 0.0


@torch.no_grad()
def ranking_eval(
    model: ContextualHeteroGNN,
    data: HeteroData,
    n_contexts: int = 100,
    n_anchors: int = 5,
    ks: List[int] | None = None,
    device: str = "cpu",
) -> Dict[str, float]:
    """Test 2: Rank all genes by similarity to an anchor-based centroid.

    *n_anchors* positive genes define the centroid in each embedding space.
    All remaining genes are then ranked against that centroid.

    - Global: centroid = mean of anchor positives' global embeddings.
    - Contextual: centroid = mean of anchor positives' contextual embeddings.

    Anchors are excluded from ranking to avoid trivially perfect scores.
    """
    if ks is None:
        ks = [10, 50, 100]

    model.eval()
    data_dev = data.to(device)
    sampler = ContextSampler(data, tissues_range=(2, 8), celltypes_range=(3, 15), terms_range=(5, 30))

    # Pre-compute backbone once.
    h_dict = model.encode_global(data_dev)
    num_genes = int(data["gene"].num_nodes)

    metrics_g: Dict[str, List[float]] = {f"recall@{k}": [] for k in ks}
    metrics_g.update({f"ndcg@{k}": [] for k in ks})
    metrics_g["mrr"] = []
    metrics_c: Dict[str, List[float]] = {f"recall@{k}": [] for k in ks}
    metrics_c.update({f"ndcg@{k}": [] for k in ks})
    metrics_c["mrr"] = []

    for _ in range(n_contexts):
        try:
            ctx = sampler.sample(num_negatives=0)
        except RuntimeError:
            continue

        pos = ctx.positive_gene_idx.tolist()
        if len(pos) < n_anchors + 2:
            continue

        tis = ctx.tissue_idx.to(device)
        ct = ctx.celltype_idx.to(device)
        terms = ctx.term_idx.to(device)

        # First n_anchors positives → centroid; remainder are eval positives.
        anchor_idx = torch.tensor(pos[:n_anchors], dtype=torch.long, device=device)
        eval_pos_set = set(pos[n_anchors:])

        # All genes except anchors, in stable order.
        all_idx = torch.arange(num_genes, device=device)
        rank_idx = all_idx[~torch.isin(all_idx, anchor_idx)]
        eval_pos_t = torch.tensor(list(eval_pos_set), dtype=torch.long, device=device)
        relevance = torch.isin(rank_idx, eval_pos_t).cpu().numpy().astype(np.int32)

        n_eval_pos = len(eval_pos_set)

        # --- Global ---
        centroid_g = F.normalize(
            h_dict["gene"][anchor_idx].mean(dim=0, keepdim=True), dim=-1
        )
        h_rank_g = F.normalize(h_dict["gene"][rank_idx], dim=-1)
        scores_g = (h_rank_g @ centroid_g.t()).squeeze(-1).cpu().numpy()

        # --- Contextual (one backbone pass, index into result) ---
        h_ctx_all = contextual_from_precomputed(model, h_dict, tis, terms, celltypes=ct)
        centroid_c = F.normalize(
            h_ctx_all[anchor_idx].mean(dim=0, keepdim=True), dim=-1
        )
        h_ctx_rank = F.normalize(h_ctx_all[rank_idx], dim=-1)
        scores_c = (h_ctx_rank @ centroid_c.t()).squeeze(-1).cpu().numpy()

        for scores, store in [(scores_g, metrics_g), (scores_c, metrics_c)]:
            ranking = np.argsort(-scores)
            rel_sorted = relevance[ranking]

            first_hit = np.where(rel_sorted == 1)[0]
            store["mrr"].append(
                1.0 / (first_hit[0] + 1) if len(first_hit) > 0 else 0.0
            )
            for k in ks:
                store[f"recall@{k}"].append(
                    float(rel_sorted[:k].sum()) / n_eval_pos
                )
                store[f"ndcg@{k}"].append(_ndcg_at_k(rel_sorted, k))

    results: Dict[str, float] = {}
    for prefix, store in [("global", metrics_g), ("contextual", metrics_c)]:
        for metric_name, values in store.items():
            if values:
                results[f"{metric_name}_{prefix}_mean"] = float(np.mean(values))
                results[f"{metric_name}_{prefix}_std"] = float(np.std(values))
            else:
                results[f"{metric_name}_{prefix}_mean"] = 0.0
                results[f"{metric_name}_{prefix}_std"] = 0.0

    return results


# -----------------------------------------------------------------------
# Test 3 — Context Discrimination (Accuracy / Margin)
# -----------------------------------------------------------------------


@torch.no_grad()
def discrimination_eval(
    model: ContextualHeteroGNN,
    data: HeteroData,
    n_contexts: int = 100,
    device: str = "cpu",
) -> Dict[str, float]:
    """Test 3: Correct context clusters positive genes more tightly.

    For each sampled context, compare the mean pairwise cosine similarity
    of positive genes under:
      - Correct context (the one that defines them as positive).
      - Wrong context (an independently sampled random context).

    If the contextual head uses context correctly, positive genes should be
    more similar to each other under the correct context.

    Metrics:
      accuracy   — fraction of contexts where sim_correct > sim_wrong.
      mean_margin — mean (sim_correct − sim_wrong).
    """
    model.eval()
    data_dev = data.to(device)
    sampler = ContextSampler(data, tissues_range=(2, 8), celltypes_range=(3, 15), terms_range=(5, 30))

    # Pre-compute backbone once.
    h_dict = model.encode_global(data_dev)

    correct_wins = 0
    margins: List[float] = []

    for _ in range(n_contexts):
        try:
            ctx_correct = sampler.sample(num_negatives=0)
            ctx_wrong = sampler.sample(num_negatives=0)
        except RuntimeError:
            continue

        pos_idx = ctx_correct.positive_gene_idx.to(device)
        tis_c = ctx_correct.tissue_idx.to(device)
        ct_c = ctx_correct.celltype_idx.to(device)
        terms_c = ctx_correct.term_idx.to(device)
        tis_w = ctx_wrong.tissue_idx.to(device)
        ct_w = ctx_wrong.celltype_idx.to(device)
        terms_w = ctx_wrong.term_idx.to(device)

        h_correct = contextual_from_precomputed(
            model, h_dict, tis_c, terms_c, gene_idx=pos_idx, celltypes=ct_c
        )
        h_wrong = contextual_from_precomputed(
            model, h_dict, tis_w, terms_w, gene_idx=pos_idx, celltypes=ct_w
        )

        sim_correct = _mean_pairwise_cosine_sim(h_correct)
        sim_wrong = _mean_pairwise_cosine_sim(h_wrong)

        correct_wins += int(sim_correct > sim_wrong)
        margins.append(sim_correct - sim_wrong)

    n_evaluated = len(margins)
    return {
        "accuracy": correct_wins / max(n_evaluated, 1),
        "mean_margin": float(np.mean(margins)) if margins else 0.0,
        "n_contexts_evaluated": n_evaluated,
    }
