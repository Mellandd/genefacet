"""Phase-2 context sampler.

Each context combines 1-10 tissues, 3-20 cell types and 5-50 GO terms; the
terms are drawn from those annotated to genes expressed in the sampled tissues
or cell types. Positives are genes that are both annotated to a sampled term
and expressed in a sampled tissue or cell type; negatives are drawn from the
remaining genes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
from torch import Tensor
from torch_geometric.data import HeteroData


@dataclass
class ContextBatch:
    """One sampled biological context with associated gene sets."""

    tissue_idx: Tensor  # [N_tis] tissue node indices
    celltype_idx: Tensor  # [N_ct] cell-type node indices
    term_idx: Tensor  # [N_terms] GO term node indices
    positive_gene_idx: Tensor  # [N_pos] genes relevant to the context
    negative_gene_idx: Tensor  # [N_neg] genes outside the positive set


def _adjacency(edge_index: Tensor) -> Tuple[Dict[int, set], Dict[int, set]]:
    src_to_dst: Dict[int, set] = {}
    dst_to_src: Dict[int, set] = {}
    for s, d in zip(edge_index[0].tolist(), edge_index[1].tolist()):
        src_to_dst.setdefault(s, set()).add(d)
        dst_to_src.setdefault(d, set()).add(s)
    return src_to_dst, dst_to_src


class ContextSampler:
    """Samples tissue + cell-type + GO-term contexts with positive and negative genes."""

    def __init__(
        self,
        data: HeteroData,
        tissues_range: Tuple[int, int] = (1, 10),
        celltypes_range: Tuple[int, int] = (3, 20),
        terms_range: Tuple[int, int] = (5, 50),
        min_positives: int = 3,
    ):
        self.num_tissues = int(data["tissue"].num_nodes)
        self.num_genes = int(data["gene"].num_nodes)
        self.tissues_range = tissues_range
        self.celltypes_range = celltypes_range
        self.terms_range = terms_range
        self.min_positives = min_positives

        _, self.tissue_genes = _adjacency(data["gene", "expressed_in", "tissue"].edge_index)
        gct_ei = data["gene", "expressed_in", "cell_type"].edge_index
        _, self.celltype_genes = _adjacency(gct_ei)
        self.gene_terms, self.term_genes = _adjacency(data["gene", "related_to", "term"].edge_index)
        # Only cell types with expression edges are sampled.
        self._expressed_celltypes = sorted(set(int(c) for c in gct_ei[1].unique().tolist()))

    @staticmethod
    def _sample_count(bounds: Tuple[int, int], available: int) -> int:
        lo, hi = bounds
        hi = min(int(hi), int(available))
        lo = min(max(int(lo), 0), hi)
        if hi <= 0:
            return 0
        return int(torch.randint(lo, hi + 1, (1,)).item())

    def sample(self, num_negatives: int = 64, max_attempts: int = 500) -> ContextBatch:
        """Sample one context with positive and negative genes."""
        for _ in range(max_attempts):
            # The original sampler first drew one of several context shapes; with the
            # single shape used here the draw is kept so that the RNG stream, and hence
            # the trained checkpoints, are reproduced exactly.
            torch.randint(0, 1, (1,))

            n_tis = self._sample_count(self.tissues_range, self.num_tissues)
            tis_idx = torch.randperm(self.num_tissues)[:n_tis]
            n_ct = self._sample_count(self.celltypes_range, len(self._expressed_celltypes))
            ct_perm = torch.randperm(len(self._expressed_celltypes))[:n_ct]
            ct_idx = torch.tensor([self._expressed_celltypes[i] for i in ct_perm], dtype=torch.long)

            # Built as two sets and then joined: set iteration order fixes the order of
            # the positives and candidate terms, so this mirrors the original exactly.
            tissue_pool: set = set()
            for t in tis_idx.tolist():
                tissue_pool |= self.tissue_genes.get(t, set())
            celltype_pool: set = set()
            for c in ct_idx.tolist():
                celltype_pool |= self.celltype_genes.get(c, set())
            expression_pool = tissue_pool | celltype_pool

            candidate_terms: set = set()
            for g in (expression_pool if expression_pool else range(self.num_genes)):
                candidate_terms |= self.gene_terms.get(g, set())
            if not candidate_terms:
                continue
            n_terms = self._sample_count(self.terms_range, len(candidate_terms))
            if n_terms == 0:
                continue
            candidate_list = list(candidate_terms)
            perm = torch.randperm(len(candidate_list))[:n_terms]
            term_idx = torch.tensor([candidate_list[i] for i in perm], dtype=torch.long)

            term_pool: set = set()
            for term in term_idx.tolist():
                term_pool |= self.term_genes.get(term, set())

            if expression_pool and term_pool:
                positives = list(expression_pool & term_pool)
            elif expression_pool:
                positives = list(expression_pool)
            elif term_pool:
                positives = list(term_pool)
            else:
                continue
            if len(positives) < self.min_positives:
                continue

            positive_set = set(positives)
            neg_pool = [g for g in range(self.num_genes) if g not in positive_set]
            n_neg = min(num_negatives, len(neg_pool))
            negatives = [neg_pool[i] for i in torch.randperm(len(neg_pool))[:n_neg]] if n_neg > 0 else []

            return ContextBatch(
                tissue_idx=tis_idx,
                celltype_idx=ct_idx,
                term_idx=term_idx,
                positive_gene_idx=torch.tensor(positives, dtype=torch.long),
                negative_gene_idx=torch.tensor(negatives, dtype=torch.long),
            )

        raise RuntimeError(f"Could not sample a valid context in {max_attempts} attempts.")

    def sample_batch(self, n_contexts: int, num_negatives: int = 64) -> List[ContextBatch]:
        """Sample several contexts."""
        return [self.sample(num_negatives=num_negatives) for _ in range(n_contexts)]
