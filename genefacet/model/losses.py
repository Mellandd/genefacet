"""Loss functions for the three training phases.

Phase 1 — Backbone:
    InfoNCE over sampled edges (graph reconstruction via contrastive learning).

Phase 2 — Contextual head:
    * Contextual contrastive: InfoNCE with contextual gene embeddings.
    * Context discrimination: triplet-style, correct context closer than wrong.
    * Context similarity: genes in similar contexts pulled together.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------------------
# Phase 1: InfoNCE
# ---------------------------------------------------------------------------


def info_nce_loss(
    z_src: Tensor,
    z_dst: Tensor,
    z_neg: Tensor,
    temperature: float = 0.07,
) -> Tensor:
    """InfoNCE contrastive loss for graph edge reconstruction.

    Parameters
    ----------
    z_src : Tensor  ``[B, d]``
        Source node embeddings (anchors).
    z_dst : Tensor  ``[B, d]``
        Positive destination node embeddings.
    z_neg : Tensor  ``[B, K, d]``
        Negative destination node embeddings (K negatives per anchor).
    temperature : float
        Softmax temperature.

    Returns
    -------
    Tensor
        Scalar loss.
    """
    # L2-normalize for cosine similarity
    z_src = F.normalize(z_src, dim=-1)
    z_dst = F.normalize(z_dst, dim=-1)
    z_neg = F.normalize(z_neg, dim=-1)

    # Positive similarity: [B]
    pos_sim = (z_src * z_dst).sum(-1) / temperature

    # Negative similarities: [B, K]
    neg_sim = torch.bmm(z_neg, z_src.unsqueeze(-1)).squeeze(-1) / temperature

    # Logits: [B, 1+K], label is always 0 (first position = positive)
    logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)
    labels = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits, labels)


def multi_edge_info_nce(
    losses: list[Tensor],
    weights: list[float] | None = None,
) -> Tensor:
    """Weighted average of per-edge-type InfoNCE losses."""
    if weights is None:
        weights = [1.0] * len(losses)
    total = sum(w * l for w, l in zip(weights, losses))
    return total / sum(weights)


# ---------------------------------------------------------------------------
# Phase 2: Contextual losses
# ---------------------------------------------------------------------------


def contextual_contrastive_loss(
    z_anchor: Tensor,
    z_positive: Tensor,
    z_negative: Tensor,
    temperature: float = 0.07,
) -> Tensor:
    """InfoNCE on contextual gene embeddings.

    Same mechanics as :func:`info_nce_loss` but applied to the output of the
    contextual head.  Positives are genes sharing context annotations;
    negatives are genes irrelevant to the context.

    Parameters
    ----------
    z_anchor : Tensor  ``[B, d]``
        Anchor contextual gene embeddings.
    z_positive : Tensor  ``[B, d]``
        Positive contextual gene embeddings (same functional context).
    z_negative : Tensor  ``[B, K, d]``
        Negative contextual gene embeddings.
    temperature : float
        Softmax temperature.
    """
    return info_nce_loss(z_anchor, z_positive, z_negative, temperature)


def context_negative_contrastive_loss(
    z_pos_correct: Tensor,
    z_pos_wrong: Tensor,
    margin: float = 0.1,
) -> Tensor:
    """Correct context should cluster positive genes more tightly than wrong.

    Compares mean pairwise cosine similarity of the same positive genes
    under the correct vs a random wrong context.  The correct context should
    yield higher pairwise similarity by at least *margin*.

    Parameters
    ----------
    z_pos_correct : Tensor  ``[B, d]``
        Positive gene embeddings under the correct context.
    z_pos_wrong : Tensor  ``[B, d]``
        Same positive genes under a wrong/random context.
    margin : float
        Required similarity gap (on the cosine similarity scale, [−1, 1]).

    Returns
    -------
    Tensor
        Scalar loss.
    """
    if z_pos_correct.size(0) < 2:
        return torch.tensor(0.0, device=z_pos_correct.device)

    z_c = F.normalize(z_pos_correct, dim=-1)
    z_w = F.normalize(z_pos_wrong, dim=-1)

    sim_c = z_c @ z_c.t()  # [B, B]
    sim_w = z_w @ z_w.t()  # [B, B]

    mask = ~torch.eye(z_c.size(0), dtype=torch.bool, device=z_c.device)
    mean_sim_c = sim_c[mask].mean()
    mean_sim_w = sim_w[mask].mean()

    # Push: sim_correct > sim_wrong + margin
    return F.relu(mean_sim_w - mean_sim_c + margin)


def context_similarity_loss(
    z_genes_a: Tensor,
    z_genes_b: Tensor,
    temperature: float = 0.07,
) -> Tensor:
    """Pull together genes that appear in overlapping contexts.

    Given two sets of contextual gene embeddings from similar contexts,
    encourages the embeddings of the same gene to be close.

    Uses ``1 - cosine_similarity`` as a distance metric (always in [0, 2],
    non-negative).  The *temperature* parameter is accepted for API
    compatibility but unused — this is not an InfoNCE-style loss.

    Parameters
    ----------
    z_genes_a : Tensor  ``[B, d]``
        Contextual embeddings from context A.
    z_genes_b : Tensor  ``[B, d]``
        Contextual embeddings from context B (same genes, different but
        similar context).
    temperature : float
        Unused (kept for API compatibility).

    Returns
    -------
    Tensor
        Scalar loss in [0, 2] (0 = identical, 2 = opposite).
    """
    z_genes_a = F.normalize(z_genes_a, dim=-1)
    z_genes_b = F.normalize(z_genes_b, dim=-1)
    cos_sim = (z_genes_a * z_genes_b).sum(-1)  # [B], in [-1, 1]
    return (1 - cos_sim).mean()
