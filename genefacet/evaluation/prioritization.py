"""Level 5 — Gene prioritization evaluation.

For each gene set (Genomics England panel, HPO phenotype, catalog source,
...) and each planned seed size, sample multiple random seed/held-out splits
and rank candidate genes by similarity to the seed set. The default split plan
uses adaptive seed fractions; explicit ``seed_sizes`` preserve the historical
fixed-size ``[5, 10, 20]`` behavior. Compare model conditions (global,
contextual-correct, contextual-wrong) with external baselines (Node2Vec,
Onto2Vec, Resnik/Lin via go3) and a random control.

The contextual conditions build their context from the **seed genes only**
to avoid information leakage from the held-out positives.

Usage::

    from genefacet.evaluation.prioritization import (
        build_scorers,
        prioritization_evaluation,
        aggregate_prioritization_results,
    )

    scorers = build_scorers(model, data, device="cuda",
                            node2vec_path="...", onto2vec_path="...")
    df = prioritization_evaluation(panels, data, scorers, n_repeats=10)
    df_summary = aggregate_prioritization_results(df)
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch import Tensor
from torch_geometric.data import HeteroData

from genefacet.model.full_model import ContextualHeteroGNN

from .contextual_metrics import _ndcg_at_k
from .hpo_evaluation import (
    _GraphArrays,
    _build_graph_arrays,
    _ora_full,
    _ora_terms,
    _random_context,
    _top_celltypes,
    _top_tissues,
)
from .utils import contextual_from_precomputed, genes_to_idx

if TYPE_CHECKING:
    from .references import GO3Similarity


# ---------------------------------------------------------------------------
# Improved context selection helpers
# ---------------------------------------------------------------------------


def _top_tissues_mwu(
    gene_idx_np: np.ndarray,
    ga: _GraphArrays,
    top_k: int,
    min_pvalue: float = 0.05,
) -> np.ndarray:
    """Select tissues where panel genes are more highly expressed than background.

    Uses Mann-Whitney U (rank-sum) test per tissue instead of fold enrichment.
    More robust with small seed sets (5-10 genes) and high gene-tissue density
    (~92%), where fold enrichment often fails to find any tissue.

    Falls back to :func:`_top_tissues` if MWU finds nothing (e.g. panel too
    small for any tissue to reach significance).
    """
    if top_k == 0:
        return np.array([], dtype=np.int64)

    from scipy.stats import mannwhitneyu

    n_tissues = ga.n_tissues

    # Build per-tissue expression vectors for panel vs background genes.
    # gene_expr[t] = expression weight for each gene in tissue t (0 if no edge).
    bg_mask = np.ones(ga.n_genes, dtype=bool)
    bg_mask[gene_idx_np] = False

    # Build sparse gene-tissue expression matrix as dict of arrays.
    expr = np.zeros((ga.n_genes, n_tissues), dtype=np.float32)
    expr[ga.gt_src, ga.gt_dst] = ga.gt_w

    panel_expr = expr[gene_idx_np]   # [n_panel, n_tissues]
    bg_expr = expr[bg_mask]           # [n_bg, n_tissues]

    scores = np.full(n_tissues, np.inf, dtype=np.float64)
    effect = np.zeros(n_tissues, dtype=np.float64)  # rank-biserial

    for t in range(n_tissues):
        p_vals = panel_expr[:, t]
        b_vals = bg_expr[:, t]
        # Skip if panel has no expression in this tissue
        if p_vals.sum() == 0:
            continue
        try:
            stat, pval = mannwhitneyu(p_vals, b_vals, alternative="greater")
            scores[t] = pval
            # Rank-biserial effect size: 2U/(n1*n2) - 1
            n1, n2 = len(p_vals), len(b_vals)
            effect[t] = 2 * stat / (n1 * n2) - 1
        except ValueError:
            continue

    # Select tissues with p < min_pvalue, ranked by effect size
    candidates = np.where(scores < min_pvalue)[0]
    if len(candidates) == 0:
        # Fallback to fold-enrichment method
        return _top_tissues(gene_idx_np, ga, top_k, min_fold=1.2)

    order = np.argsort(-effect[candidates], kind="stable")
    selected = candidates[order[:top_k]]
    return selected.astype(np.int64)


def _top_celltypes_mwu(
    gene_idx_np: np.ndarray,
    ga: _GraphArrays,
    top_k: int,
    min_pvalue: float = 0.05,
) -> np.ndarray:
    """Select cell types where panel genes are more highly expressed than background.

    For sparse single-cell data, MWU is infeasible (dense matrix would be
    ~225 MB for 3K cell types). Delegates to :func:`_top_celltypes` fold
    enrichment with a relaxed threshold.
    """
    return _top_celltypes(gene_idx_np, ga, top_k, min_fold=1.2)


def _ora_terms_ic_weighted(
    gene_idx_np: np.ndarray,
    ga: _GraphArrays,
    fdr_threshold: float = 0.05,
    max_terms: int = 15,
    max_bg_genes: int = 2000,
) -> np.ndarray:
    """ORA-enriched GO terms ranked by IC-weighted fold enrichment.

    Same statistical test as :func:`_ora_terms` (hypergeometric + BH FDR),
    but ranks significant terms by ``fold * IC`` instead of just ``fold``.
    Information Content ``IC = -log2(K / N)`` penalises ubiquitous terms
    (e.g. "binding", "nucleus") that pass FDR but are biologically generic.

    Also caps background gene count at ``max_bg_genes``: terms annotating
    >2000 genes are excluded before testing, which both improves specificity
    and speeds up the test.
    """
    if max_terms == 0:
        return np.array([], dtype=np.int64)

    terms, padj, k_pheno = _ora_full(
        gene_idx_np, ga, fdr_threshold,
        min_annotated=2, max_terms=200,  # get more candidates, we'll re-rank
        min_fold=1.0,  # relax fold, let IC handle specificity
    )
    if len(terms) == 0:
        return np.array([], dtype=np.int64)

    # Filter out overly broad terms
    bg_counts = ga.bg_term_count[terms].astype(float)
    keep = bg_counts <= max_bg_genes
    terms = terms[keep]
    padj = padj[keep]
    bg_counts = bg_counts[keep]
    k_pheno = k_pheno[keep]

    if len(terms) == 0:
        return np.array([], dtype=np.int64)

    # IC = -log2(K / N), higher = more specific
    ic = -np.log2(bg_counts / ga.n_genes + 1e-10)

    # fold enrichment
    n_panel = float(len(gene_idx_np))
    fold = (k_pheno.astype(float) / n_panel) / (bg_counts / ga.n_genes + 1e-8)

    # Rank by fold * IC (specific AND enriched). Terms with the same k and K tie
    # exactly; break ties by adjusted p-value, then term index.
    score = fold * ic
    order = np.lexsort((terms, padj, -score))
    return terms[order[:max_terms]].astype(np.int64)


# ---------------------------------------------------------------------------
# Scorer abstraction
# ---------------------------------------------------------------------------


class Scorer(Protocol):
    """Common interface for all gene-prioritization scorers.

    A scorer maps a set of seed gene indices to a length-``N_gene`` array
    of relevance scores (higher = more similar to the seeds). Entries for
    the seed genes themselves may be arbitrary; the driver excludes them
    from the candidate pool before ranking.
    """

    name: str
    needs_symbols: bool

    def score(self, seed_idx: np.ndarray) -> np.ndarray:
        ...


def _maybe_reseed(scorer: Any, key: tuple) -> None:
    """Call ``scorer.reseed(key)`` if the scorer is stochastic."""
    if hasattr(scorer, "reseed") and callable(scorer.reseed):
        scorer.reseed(key)


@dataclass(frozen=True)
class SplitPlan:
    """Adaptive seed-size plan for Level 5 retrieval."""

    seed_fractions: Tuple[float, ...] = (0.10, 0.25, 0.50)
    min_seed: int = 2
    max_seed: int = 50
    min_held_out: int = 2


@dataclass(frozen=True)
class SplitSpec:
    """Concrete split configuration for one gene set."""

    seed_size: int
    seed_fraction: float
    seed_fraction_label: str


def _stable_u32(*parts: object) -> int:
    payload = "::".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little") & 0xFFFFFFFF


def _fraction_label(frac: float) -> str:
    pct = frac * 100.0
    if abs(pct - round(pct)) < 1e-8:
        return f"{int(round(pct))}pct"
    return f"{pct:.1f}pct".replace(".", "p")


def _size_bin(n_genes: int) -> str:
    if n_genes < 10:
        return "5-9"
    if n_genes < 25:
        return "10-24"
    if n_genes < 50:
        return "25-49"
    if n_genes < 100:
        return "50-99"
    if n_genes < 250:
        return "100-249"
    return "250+"


def plan_adaptive_splits(n_genes: int, split_plan: SplitPlan) -> List[SplitSpec]:
    """Return deduplicated seed sizes for one gene set."""
    specs: List[SplitSpec] = []
    seen_sizes: set[int] = set()
    max_allowed = min(split_plan.max_seed, n_genes - split_plan.min_held_out)
    if max_allowed < split_plan.min_seed:
        return specs
    for frac in split_plan.seed_fractions:
        size = int(round(n_genes * frac))
        size = max(split_plan.min_seed, min(max_allowed, size))
        if size in seen_sizes:
            continue
        seen_sizes.add(size)
        specs.append(
            SplitSpec(
                seed_size=int(size),
                seed_fraction=float(frac),
                seed_fraction_label=_fraction_label(float(frac)),
            )
        )
    return specs


def _legacy_split_specs(seed_sizes: Sequence[int]) -> List[SplitSpec]:
    return [
        SplitSpec(seed_size=int(size), seed_fraction=float("nan"), seed_fraction_label="legacy")
        for size in seed_sizes
    ]


@dataclass
class EmbeddingScorer:
    """Score by cosine similarity to the centroid of seed embeddings.

    Used for ``gnn_global``, ``node2vec``, ``onto2vec`` — any scorer that
    has a single fixed gene-embedding tensor and no notion of context.
    """

    name: str
    emb: Tensor  # [N_gene, d], already L2-normalized, on CPU
    needs_symbols: bool = False

    def score(self, seed_idx: np.ndarray) -> np.ndarray:
        if seed_idx.size == 0:
            return np.zeros(self.emb.size(0), dtype=np.float32)
        seed_t = torch.from_numpy(seed_idx).long()
        centroid = self.emb[seed_t].mean(dim=0, keepdim=True)
        centroid = F.normalize(centroid, dim=-1)
        scores = (self.emb @ centroid.t()).squeeze(-1)
        return scores.numpy()


@dataclass
class ContextualGNNScorer:
    """Score by similarity in the contextual embedding space.

    The biological context is **rebuilt per query from the seed indices
    only** (no leakage from held-out positives). Modes:

    * ``"correct"`` — top tissues by fold enrichment + ORA-significant GO
      terms, computed from the seeds.
    * ``"correct_tis"`` — tissues only (no GO terms, no cell types).
    * ``"correct_terms"`` — GO terms only (no tissues, no cell types).
    * ``"correct_ct"`` — cell types only (no tissues, no GO terms).
    * ``"correct_tis_ct"`` — tissues + cell types (no GO terms).
    * ``"improved"`` — Mann-Whitney U tissues + IC-weighted ORA GO terms.
    * ``"improved_tis"`` — MWU tissues only.
    * ``"improved_terms"`` — IC-weighted GO terms only.
    * ``"improved_celltypes"`` — MWU-ranked cell types only.
    * ``"improved_ct"`` — MWU-ranked cell types + IC-weighted GO terms.
    * ``"improved_tis_celltypes"`` — MWU-ranked tissues + cell types.
    * ``"improved_tis_ct"`` — MWU-ranked tissues and cell types + IC-weighted GO terms.
    * ``"wrong"`` — random tissues/terms/cell_types drawn from the complement of the
      seeds' associations (negative-context control).
    """

    name: str
    model: ContextualHeteroGNN
    h_dict: Dict[str, Tensor]
    ga: _GraphArrays
    device: str
    mode: str  # Context construction mode documented above.

    # Correct-context params
    top_k_tissues: int = 5
    top_k_celltypes: int = 5
    max_terms: int = 15
    min_fold: float = 1.5
    fdr_threshold: float = 0.05

    # Wrong-context params
    neg_n_tissues: int = 5
    neg_n_terms: int = 15
    neg_n_celltypes: int = 5

    needs_symbols: bool = False

    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def reseed(self, key: tuple) -> None:
        """Reseed the wrong-context RNG so each (set, size, repeat) is reproducible."""
        if self.mode == "wrong":
            self.rng = np.random.default_rng(_stable_u32("ctx_wrong", *key))

    def _build_context(self, seed_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Return (tissue_indices, term_indices, celltype_indices) based on mode."""
        empty = np.array([], dtype=np.int64)

        if self.mode == "wrong":
            tis, terms, ct = _random_context(
                seed_idx, self.ga,
                n_tissues=self.neg_n_tissues, n_terms=self.neg_n_terms,
                rng=self.rng, n_celltypes=self.neg_n_celltypes,
            )
            return tis, terms, ct

        if self.mode == "correct":
            tis = _top_tissues(seed_idx, self.ga, self.top_k_tissues, self.min_fold)
            terms = _ora_terms(seed_idx, self.ga, self.fdr_threshold, max_terms=self.max_terms)
            return tis, terms, None

        if self.mode == "correct_tis":
            return _top_tissues(seed_idx, self.ga, self.top_k_tissues, self.min_fold), empty, None

        if self.mode == "correct_terms":
            return empty, _ora_terms(seed_idx, self.ga, self.fdr_threshold, max_terms=self.max_terms), None

        if self.mode == "correct_ct":
            return empty, empty, _top_celltypes(seed_idx, self.ga, self.top_k_celltypes, self.min_fold)

        if self.mode == "correct_tis_ct":
            tis = _top_tissues(seed_idx, self.ga, self.top_k_tissues, self.min_fold)
            ct = _top_celltypes(seed_idx, self.ga, self.top_k_celltypes, self.min_fold)
            return tis, empty, ct

        if self.mode == "improved":
            tis = _top_tissues_mwu(seed_idx, self.ga, self.top_k_tissues)
            terms = _ora_terms_ic_weighted(seed_idx, self.ga, self.fdr_threshold, max_terms=self.max_terms)
            return tis, terms, None

        if self.mode == "improved_tis":
            return _top_tissues_mwu(seed_idx, self.ga, self.top_k_tissues), empty, None

        if self.mode == "improved_terms":
            return empty, _ora_terms_ic_weighted(seed_idx, self.ga, self.fdr_threshold, max_terms=self.max_terms), None

        if self.mode == "improved_celltypes":
            return empty, empty, _top_celltypes_mwu(seed_idx, self.ga, self.top_k_celltypes)

        if self.mode == "improved_ct":
            ct = _top_celltypes_mwu(seed_idx, self.ga, self.top_k_celltypes)
            terms = _ora_terms_ic_weighted(seed_idx, self.ga, self.fdr_threshold, max_terms=self.max_terms)
            return empty, terms, ct

        if self.mode == "improved_tis_celltypes":
            tis = _top_tissues_mwu(seed_idx, self.ga, self.top_k_tissues)
            ct = _top_celltypes_mwu(seed_idx, self.ga, self.top_k_celltypes)
            return tis, empty, ct

        if self.mode == "improved_tis_ct":
            tis = _top_tissues_mwu(seed_idx, self.ga, self.top_k_tissues)
            ct = _top_celltypes_mwu(seed_idx, self.ga, self.top_k_celltypes)
            terms = _ora_terms_ic_weighted(seed_idx, self.ga, self.fdr_threshold, max_terms=self.max_terms)
            return tis, terms, ct

        raise ValueError(f"Unknown mode: {self.mode!r}")

    @torch.no_grad()
    def score(self, seed_idx: np.ndarray) -> np.ndarray:
        n_genes = self.ga.n_genes
        if seed_idx.size == 0:
            return np.full(n_genes, np.nan, dtype=np.float32)

        tis_np, term_np, ct_np = self._build_context(seed_idx)

        # If all context arms are empty, the contextual head has nothing
        # to attend to — bail out with NaN scores so the driver records a
        # NaN row instead of crashing on an empty cat().
        has_ctx = len(tis_np) > 0 or len(term_np) > 0
        if ct_np is not None:
            has_ctx = has_ctx or len(ct_np) > 0
        if not has_ctx:
            return np.full(n_genes, np.nan, dtype=np.float32)

        tis = torch.from_numpy(tis_np).long().to(self.device)
        terms = torch.from_numpy(term_np).long().to(self.device)
        ct = torch.from_numpy(ct_np).long().to(self.device) if ct_np is not None and len(ct_np) > 0 else None
        h_ctx = contextual_from_precomputed(
            self.model, self.h_dict, tis, terms, gene_idx=None, celltypes=ct
        )  # [N_gene, d] on device

        seed_t = torch.from_numpy(seed_idx).long().to(self.device)
        centroid = F.normalize(h_ctx[seed_t].mean(dim=0, keepdim=True), dim=-1)
        h_ctx_n = F.normalize(h_ctx, dim=-1)
        return (h_ctx_n @ centroid.t()).squeeze(-1).cpu().numpy()


@dataclass
class PairwiseSimilarityScorer:
    """Score genes by go3 pairwise GO semantic similarity to the seeds.

    Used for ``resnik`` and ``lin``. Reduces the
    ``[N_cand, N_seed]`` similarity matrix with ``nanmean`` along the
    seed axis (mean-of-pairwise — the same way a clinician would rank
    candidates against a known disease gene set).
    """

    name: str
    go3_sim: "GO3Similarity"
    method: str  # "resnik" or "lin"
    idx_to_gene: Dict[int, str]
    n_genes: int
    reduce: str = "mean"  # "mean" or "max"
    needs_symbols: bool = True

    def score(self, seed_idx: np.ndarray) -> np.ndarray:
        if seed_idx.size == 0:
            return np.full(self.n_genes, np.nan, dtype=np.float64)

        seed_symbols = [self.idx_to_gene[int(i)] for i in seed_idx]
        seed_valid = self.go3_sim.filter_valid(seed_symbols)
        if len(seed_valid) == 0:
            return np.full(self.n_genes, np.nan, dtype=np.float64)

        # Candidate pool = all non-seed genes (we keep the same length-N
        # array shape so the driver can index it uniformly).
        all_idx = np.arange(self.n_genes)
        mask = np.ones(self.n_genes, dtype=bool)
        mask[seed_idx] = False
        cand_idx = all_idx[mask]
        cand_symbols = [self.idx_to_gene[int(i)] for i in cand_idx]

        try:
            sim_mat = self.go3_sim.pairwise_similarities(
                cand_symbols, seed_valid, method=self.method
            )  # [N_cand, N_seed], may contain NaN
        except Exception:
            return np.full(self.n_genes, np.nan, dtype=np.float64)

        if self.reduce == "max":
            cand_scores = np.nanmax(sim_mat, axis=1)
        else:
            cand_scores = np.nanmean(sim_mat, axis=1)

        scores = np.full(self.n_genes, -np.inf, dtype=np.float64)
        scores[cand_idx] = cand_scores
        return scores


@dataclass
class RandomScorer:
    """Sanity-check baseline: random uniform scores."""

    name: str
    n_genes: int
    needs_symbols: bool = False
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def reseed(self, key: tuple) -> None:
        self.rng = np.random.default_rng(_stable_u32("random", *key))

    def score(self, seed_idx: np.ndarray) -> np.ndarray:  # noqa: ARG002
        del seed_idx  # random baseline ignores seed identity by design
        return self.rng.random(self.n_genes).astype(np.float32)


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------


def _compute_metrics(
    scores: np.ndarray,
    seed_idx: np.ndarray,
    held_out_idx: np.ndarray,
    ks: Tuple[int, ...] = (10, 50, 100, 500),
    ndcg_k: int = 100,
    candidate_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Rank candidate genes by ``scores`` and compute prioritization metrics.

    ``candidate_mask`` defines the evaluation universe before seed genes are
    removed. If omitted, all graph genes are candidates. NaN scores are pushed
    to the bottom of the ranking and excluded from AUROC.
    """
    n_total = scores.shape[0]
    if candidate_mask is None:
        mask = np.ones(n_total, dtype=bool)
    else:
        mask = np.asarray(candidate_mask, dtype=bool).copy()
        if mask.shape[0] != n_total:
            raise ValueError(
                f"candidate_mask has length {mask.shape[0]}, expected {n_total}"
            )
    mask[seed_idx] = False
    cand_idx = np.where(mask)[0]
    cand_scores = scores[cand_idx]

    held_mask = np.zeros(n_total, dtype=bool)
    held_mask[held_out_idx] = True
    relevance = held_mask[cand_idx].astype(np.int32)
    n_pos = int(relevance.sum())
    n_candidates = int(cand_idx.size)

    nan_metrics: Dict[str, float] = {f"recall@{k}": float("nan") for k in ks}
    nan_metrics[f"ndcg@{ndcg_k}"] = float("nan")
    nan_metrics["mrr"] = float("nan")
    nan_metrics["auroc"] = float("nan")
    nan_metrics["recall@top1pct"] = float("nan")
    nan_metrics["recall@top5pct"] = float("nan")
    nan_metrics["enrichment@100"] = float("nan")
    nan_metrics["n_held_out"] = int(n_pos)
    nan_metrics["n_candidates"] = int(n_candidates)

    if n_candidates == 0 or n_pos == 0 or np.all(np.isnan(cand_scores)):
        return nan_metrics

    cand_scores = np.where(np.isnan(cand_scores), -np.inf, cand_scores)
    order = np.argsort(-cand_scores, kind="stable")
    rel_sorted = relevance[order]

    out: Dict[str, float] = {}
    for k in ks:
        out[f"recall@{k}"] = float(rel_sorted[: min(k, n_candidates)].sum()) / max(n_pos, 1)

    top1_k = max(1, int(np.ceil(n_candidates * 0.01)))
    top5_k = max(1, int(np.ceil(n_candidates * 0.05)))
    out["recall@top1pct"] = float(rel_sorted[:top1_k].sum()) / max(n_pos, 1)
    out["recall@top5pct"] = float(rel_sorted[:top5_k].sum()) / max(n_pos, 1)
    out[f"ndcg@{ndcg_k}"] = _ndcg_at_k(rel_sorted, ndcg_k)

    first_hit = np.where(rel_sorted == 1)[0]
    out["mrr"] = 1.0 / (first_hit[0] + 1) if len(first_hit) > 0 else 0.0

    finite_mask = np.isfinite(cand_scores)
    if (
        finite_mask.sum() >= 2
        and 0 < relevance[finite_mask].sum() < finite_mask.sum()
    ):
        out["auroc"] = float(
            roc_auc_score(relevance[finite_mask], cand_scores[finite_mask])
        )
    else:
        out["auroc"] = float("nan")

    k100 = min(100, n_candidates)
    random_expected_recall = k100 / max(n_candidates, 1)
    recall100 = out.get("recall@100", float("nan"))
    out["enrichment@100"] = (
        float(recall100 / random_expected_recall)
        if np.isfinite(recall100) and random_expected_recall > 0
        else float("nan")
    )
    out["n_held_out"] = int(n_pos)
    out["n_candidates"] = int(n_candidates)
    return out


# ---------------------------------------------------------------------------
# Reproducible split
# ---------------------------------------------------------------------------


def _split_indices(
    gene_idx_np: np.ndarray,
    seed_size: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Draw ``seed_size`` indices as seeds; remainder = held-out positives."""
    perm = rng.permutation(gene_idx_np)
    seeds = np.sort(perm[:seed_size])
    held = np.sort(perm[seed_size:])
    return seeds, held


def _split_rng(base_seed: int, repeat: int, set_name: str, size: int) -> np.random.Generator:
    """Deterministic per-(set, size, repeat) RNG for splits."""
    return np.random.default_rng(_stable_u32("split", base_seed, repeat, set_name, int(size)))


# ---------------------------------------------------------------------------
# Scorer factory
# ---------------------------------------------------------------------------


def build_scorers(
    model: Optional[ContextualHeteroGNN],
    data: HeteroData,
    *,
    h_dict: Optional[Dict[str, Tensor]] = None,
    ga: Optional[_GraphArrays] = None,
    node2vec_path: Optional[str] = None,
    onto2vec_path: Optional[str] = None,
    extra_embedding_paths: Optional[Dict[str, str]] = None,
    go3_sim: Optional["GO3Similarity"] = None,
    include_random: bool = True,
    include_gnn: bool = True,
    device: str = "cpu",
    verbose: bool = True,
) -> Dict[str, Scorer]:
    """Construct the standard prioritization scorer dict.

    Each baseline is enabled iff its corresponding input is provided. The
    expensive precomputed objects (``h_dict``, ``ga``) are built once and
    shared across all GNN-derived scorers.

    Returns
    -------
    dict
        ``{name: Scorer}`` insertion-ordered as
        ``random, gnn_global, gnn_ctx_correct, gnn_ctx_wrong,
        node2vec, onto2vec, resnik, lin``.
    """
    scorers: Dict[str, Scorer] = {}

    n_genes = int(data["gene"].num_nodes)

    if include_random:
        scorers["random"] = RandomScorer(name="random", n_genes=n_genes)

    if include_gnn:
        if model is None:
            raise ValueError("`model` is required when include_gnn=True")

        if h_dict is None:
            if verbose:
                print("  [scorers] computing h_dict (backbone forward)")
            with torch.no_grad():
                data_dev = data.to(device)
                h_dict = model.encode_global(data_dev)
        if ga is None:
            if verbose:
                print("  [scorers] building graph arrays for context construction")
            ga = _build_graph_arrays(data.cpu())

        # gnn_global: keep on CPU for cheap repeated matmul.
        gnn_emb_cpu = F.normalize(h_dict["gene"].detach().cpu(), dim=-1)
        scorers["gnn_global"] = EmbeddingScorer(name="gnn_global", emb=gnn_emb_cpu)

        # Original context selection (fold enrichment + ORA)
        scorers["gnn_ctx_correct"] = ContextualGNNScorer(
            name="gnn_ctx_correct",
            model=model, h_dict=h_dict, ga=ga, device=device,
            mode="correct",
        )
        # Partial contexts — original selection
        scorers["gnn_ctx_tis"] = ContextualGNNScorer(
            name="gnn_ctx_tis",
            model=model, h_dict=h_dict, ga=ga, device=device,
            mode="correct_tis",
        )
        scorers["gnn_ctx_terms"] = ContextualGNNScorer(
            name="gnn_ctx_terms",
            model=model, h_dict=h_dict, ga=ga, device=device,
            mode="correct_terms",
        )
        scorers["gnn_ctx_ct"] = ContextualGNNScorer(
            name="gnn_ctx_ct",
            model=model, h_dict=h_dict, ga=ga, device=device,
            mode="correct_ct",
        )
        scorers["gnn_ctx_tis_ct"] = ContextualGNNScorer(
            name="gnn_ctx_tis_ct",
            model=model, h_dict=h_dict, ga=ga, device=device,
            mode="correct_tis_ct",
        )
        # Improved context selection (MWU tissues + IC-weighted GO terms)
        scorers["gnn_ctx_improved"] = ContextualGNNScorer(
            name="gnn_ctx_improved",
            model=model, h_dict=h_dict, ga=ga, device=device,
            mode="improved",
        )
        scorers["gnn_ctx_improved_tis"] = ContextualGNNScorer(
            name="gnn_ctx_improved_tis",
            model=model, h_dict=h_dict, ga=ga, device=device,
            mode="improved_tis",
        )
        scorers["gnn_ctx_improved_terms"] = ContextualGNNScorer(
            name="gnn_ctx_improved_terms",
            model=model, h_dict=h_dict, ga=ga, device=device,
            mode="improved_terms",
        )
        scorers["gnn_ctx_improved_celltypes"] = ContextualGNNScorer(
            name="gnn_ctx_improved_celltypes",
            model=model, h_dict=h_dict, ga=ga, device=device,
            mode="improved_celltypes",
        )
        scorers["gnn_ctx_improved_ct"] = ContextualGNNScorer(
            name="gnn_ctx_improved_ct",
            model=model, h_dict=h_dict, ga=ga, device=device,
            mode="improved_ct",
        )
        scorers["gnn_ctx_improved_tis_celltypes"] = ContextualGNNScorer(
            name="gnn_ctx_improved_tis_celltypes",
            model=model, h_dict=h_dict, ga=ga, device=device,
            mode="improved_tis_celltypes",
        )
        scorers["gnn_ctx_improved_tis_ct"] = ContextualGNNScorer(
            name="gnn_ctx_improved_tis_ct",
            model=model, h_dict=h_dict, ga=ga, device=device,
            mode="improved_tis_ct",
        )
        # Negative context control
        scorers["gnn_ctx_wrong"] = ContextualGNNScorer(
            name="gnn_ctx_wrong",
            model=model, h_dict=h_dict, ga=ga, device=device,
            mode="wrong",
        )

    if node2vec_path is not None:
        try:
            from .references import load_node2vec_gene_embeddings

            if verbose:
                print(f"  [scorers] loading node2vec: {node2vec_path}")
            n2v_emb = load_node2vec_gene_embeddings(node2vec_path, data)
            n2v_norm = F.normalize(n2v_emb.float().cpu(), dim=-1)
            scorers["node2vec"] = EmbeddingScorer(name="node2vec", emb=n2v_norm)
        except Exception as exc:
            if verbose:
                print(f"  [warn] node2vec scorer disabled: {exc}")

    if onto2vec_path is not None:
        try:
            from .references import load_onto2vec_gene_embeddings

            if verbose:
                print(f"  [scorers] loading onto2vec: {onto2vec_path}")
            o2v_emb = load_onto2vec_gene_embeddings(onto2vec_path, data)
            o2v_norm = F.normalize(o2v_emb.float().cpu(), dim=-1)
            scorers["onto2vec"] = EmbeddingScorer(name="onto2vec", emb=o2v_norm)
        except Exception as exc:
            if verbose:
                print(f"  [warn] onto2vec scorer disabled: {exc}")

    if go3_sim is not None:
        idx_to_gene = {v: k for k, v in data.gene_to_idx.items()}
        scorers["resnik"] = PairwiseSimilarityScorer(
            name="resnik",
            go3_sim=go3_sim,
            method="resnik",
            idx_to_gene=idx_to_gene,
            n_genes=n_genes,
        )
        scorers["lin"] = PairwiseSimilarityScorer(
            name="lin",
            go3_sim=go3_sim,
            method="lin",
            idx_to_gene=idx_to_gene,
            n_genes=n_genes,
        )

    _TOKEN_MODEL_RENAMES = {"geneformer": "geneformer_token", "scgpt": "scgpt_token"}
    for extra_name, extra_path in (extra_embedding_paths or {}).items():
        try:
            from .references import load_generic_gene_embeddings

            display_name = _TOKEN_MODEL_RENAMES.get(extra_name, extra_name)
            if verbose:
                print(f"  [scorers] loading extra embedding '{extra_name}' → '{display_name}': {extra_path}")
            raw_emb = load_generic_gene_embeddings(extra_path, data)
            scorers[display_name] = EmbeddingScorer(
                name=display_name,
                emb=F.normalize(raw_emb.float().cpu(), dim=-1),
            )
        except Exception as exc:
            if verbose:
                print(f"  [warn] extra embedding '{extra_name}' disabled: {exc}")

    return scorers


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


@torch.no_grad()
def prioritization_evaluation(
    gene_sets: Dict[str, List[str]],
    data: HeteroData,
    scorers: Dict[str, Scorer],
    *,
    seed_sizes: Optional[Tuple[int, ...]] = None,
    split_plan: Optional[SplitPlan] = None,
    candidate_pools: Tuple[str, ...] = ("all_graph",),
    gene_set_metadata: Optional[Dict[str, Dict[str, Any]]] = None,
    n_repeats: int = 10,
    ks: Tuple[int, ...] = (10, 50, 100, 500),
    ndcg_k: int = 100,
    min_held_out: Optional[int] = None,
    base_seed: int = 12345,
    verbose: bool = True,
    raw_output_path: Optional[str | Path] = None,
    flush_every_sets: int = 100,
) -> pd.DataFrame:
    """Run prioritization across gene sets, split specs, pools, and scorers.

    If ``seed_sizes`` is provided, the historical fixed-size sweep is used.
    Otherwise seed sizes are planned per set from ``split_plan`` fractions.
    Candidate pools can be ``all_graph``, ``eval_universe``, or
    ``source_universe``. The legacy alias ``all`` maps to ``all_graph``.
    """
    gene_to_idx = data.gene_to_idx
    n_genes_total = int(data["gene"].num_nodes)
    metadata = gene_set_metadata or {}
    rows: List[Dict[str, Any]] = []

    raw_path = Path(raw_output_path) if raw_output_path is not None else None
    wrote_raw_header = False
    raw_columns: Optional[List[str]] = None
    flush_every_sets = max(1, int(flush_every_sets))
    if raw_path is not None:
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        if raw_path.exists():
            raw_path.unlink()

    def _flush_rows() -> None:
        nonlocal rows, wrote_raw_header, raw_columns
        if raw_path is None or not rows:
            return
        frame = pd.DataFrame(rows)
        # NaN and valid metric dicts list their keys in different orders, so a
        # chunk's column order depends on its first row. Pin every appended
        # chunk to the header written by the first one.
        if raw_columns is None:
            raw_columns = list(frame.columns)
        frame.reindex(columns=raw_columns).to_csv(
            raw_path,
            mode="a",
            header=not wrote_raw_header,
            index=False,
        )
        wrote_raw_header = True
        rows = []

    using_legacy_sizes = seed_sizes is not None
    if using_legacy_sizes:
        seed_sizes = tuple(int(s) for s in seed_sizes or ())
        effective_min_held_out = 5 if min_held_out is None else int(min_held_out)
    else:
        split_plan = split_plan or SplitPlan()
        effective_min_held_out = split_plan.min_held_out if min_held_out is None else int(min_held_out)
        if min_held_out is not None:
            split_plan = SplitPlan(
                seed_fractions=split_plan.seed_fractions,
                min_seed=split_plan.min_seed,
                max_seed=split_plan.max_seed,
                min_held_out=int(min_held_out),
            )

    set_records: List[Dict[str, Any]] = []
    eval_universe: set[int] = set()
    source_universes: Dict[str, set[int]] = {}
    for set_name, symbols in gene_sets.items():
        gene_idx_np = np.unique(genes_to_idx(symbols, gene_to_idx).numpy())
        info = metadata.get(set_name, {})
        source = str(info.get("source") or ("hpo" if str(set_name).startswith("hpo::") else "panels"))
        record = {
            "gene_set": set_name,
            "symbols": symbols,
            "gene_idx": gene_idx_np,
            "source": source,
            "name": str(info.get("name", set_name)),
            "disease_id": str(info.get("disease_id", "")),
            "evidence_type": str(info.get("evidence_type", "")),
        }
        set_records.append(record)
        eval_universe.update(int(i) for i in gene_idx_np.tolist())
        source_universes.setdefault(source, set()).update(int(i) for i in gene_idx_np.tolist())

    def _candidate_mask(pool: str, source: str) -> np.ndarray:
        pool_norm = pool.strip().lower()
        mask = np.zeros(n_genes_total, dtype=bool)
        if pool_norm in {"all", "all_graph"}:
            mask[:] = True
        elif pool_norm == "eval_universe":
            mask[list(eval_universe)] = True
        elif pool_norm == "source_universe":
            mask[list(source_universes.get(source, set()))] = True
        else:
            raise ValueError(f"Unknown candidate pool: {pool!r}")
        return mask

    n_sets = len(set_records)
    for set_i, record in enumerate(set_records):
        set_name = str(record["gene_set"])
        gene_idx_np = record["gene_idx"]
        n_in_graph = int(len(gene_idx_np))
        source = str(record["source"])

        if using_legacy_sizes:
            assert seed_sizes is not None
            split_specs = _legacy_split_specs(seed_sizes)
            min_required = min(seed_sizes) + effective_min_held_out if seed_sizes else effective_min_held_out
            if n_in_graph < min_required:
                if verbose:
                    print(
                        f"  [skip] {set_name}: only {n_in_graph} genes in graph "
                        f"(< {min_required})"
                    )
                continue
        else:
            assert split_plan is not None
            split_specs = plan_adaptive_splits(n_in_graph, split_plan)
            if not split_specs:
                if verbose:
                    print(
                        f"  [skip] {set_name}: only {n_in_graph} genes in graph "
                        f"for adaptive split plan"
                    )
                continue

        for spec in split_specs:
            size = int(spec.seed_size)
            if n_in_graph < size + effective_min_held_out:
                if verbose:
                    print(
                        f"  [skip] {set_name} size={size}: "
                        f"need {size + effective_min_held_out}, have {n_in_graph}"
                    )
                continue

            pool_masks = {pool: _candidate_mask(pool, source) for pool in candidate_pools}
            for repeat in range(n_repeats):
                rng = _split_rng(base_seed, repeat, set_name, size)
                seeds, held = _split_indices(gene_idx_np, size, rng)
                score_cache: Dict[str, np.ndarray] = {}

                for scorer_name, scorer in scorers.items():
                    for pool_name, pool_mask in pool_masks.items():
                        try:
                            if scorer_name not in score_cache:
                                _maybe_reseed(scorer, (set_name, int(size), int(repeat)))
                                score_cache[scorer_name] = scorer.score(seeds)
                            metrics = _compute_metrics(
                                score_cache[scorer_name],
                                seeds,
                                held,
                                ks=ks,
                                ndcg_k=ndcg_k,
                                candidate_mask=pool_mask,
                            )
                        except Exception as exc:
                            if verbose:
                                print(
                                    f"  [warn] {set_name} size={size} rep={repeat} "
                                    f"{scorer_name}/{pool_name}: {exc}"
                                )
                            n_candidates = int(pool_mask.sum()) - int(np.isin(seeds, np.where(pool_mask)[0]).sum())
                            metrics = {f"recall@{k}": float("nan") for k in ks}
                            metrics[f"ndcg@{ndcg_k}"] = float("nan")
                            metrics["mrr"] = float("nan")
                            metrics["auroc"] = float("nan")
                            metrics["recall@top1pct"] = float("nan")
                            metrics["recall@top5pct"] = float("nan")
                            metrics["enrichment@100"] = float("nan")
                            metrics["n_held_out"] = int(len(held))
                            metrics["n_candidates"] = int(max(n_candidates, 0))

                        rows.append(
                            {
                                "gene_set": set_name,
                                "gene_set_name": record["name"],
                                "source": source,
                                "disease_id": record["disease_id"],
                                "evidence_type": record["evidence_type"],
                                "n_genes": n_in_graph,
                                "size_bin": _size_bin(n_in_graph),
                                "seed_size": int(size),
                                "seed_fraction": spec.seed_fraction,
                                "seed_fraction_label": spec.seed_fraction_label,
                                "repeat": int(repeat),
                                "candidate_pool": pool_name,
                                "scorer": scorer_name,
                                **metrics,
                            }
                        )

            if verbose:
                print(
                    f"  [done {set_i + 1}/{n_sets}] {set_name} size={size} "
                    f"pool={','.join(candidate_pools)} (n_in_graph={n_in_graph})"
                )
            if raw_path is not None and (set_i + 1) % flush_every_sets == 0:
                _flush_rows()
                if verbose:
                    print(f"  [flush] raw={raw_path}")

    _flush_rows()
    if raw_path is not None:
        return pd.DataFrame()
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def aggregate_prioritization_results(
    df: pd.DataFrame,
    ks: Tuple[int, ...] = (10, 50, 100, 500),
    ndcg_k: int = 100,
) -> pd.DataFrame:
    """Aggregate raw prioritization rows over repeats.

    New v2 metadata columns are preserved when present, while legacy raw CSVs
    still aggregate by ``(gene_set, seed_size, scorer)``.
    """
    if df.empty:
        return df

    requested_metrics = (
        [f"recall@{k}" for k in ks]
        + ["recall@top1pct", "recall@top5pct", "mrr", f"ndcg@{ndcg_k}", "auroc", "enrichment@100"]
    )
    metric_cols = [col for col in requested_metrics if col in df.columns]
    if not metric_cols:
        return df

    group_cols = [
        col
        for col in [
            "gene_set",
            "gene_set_name",
            "source",
            "disease_id",
            "evidence_type",
            "size_bin",
            "seed_fraction",
            "seed_fraction_label",
            "candidate_pool",
            "seed_size",
            "scorer",
        ]
        if col in df.columns
    ]
    grouped = df.groupby(group_cols, as_index=False, dropna=False)

    agg_rows: List[Dict[str, Any]] = []
    for keys, sub in grouped:
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: Dict[str, Any] = dict(zip(group_cols, keys))
        if "seed_size" in row and pd.notna(row["seed_size"]):
            row["seed_size"] = int(row["seed_size"])
        row["n_repeats_eval"] = int(sub[metric_cols[0]].notna().sum())
        if "n_held_out" in sub.columns:
            row["n_held_out_mean"] = float(sub["n_held_out"].mean())
        if "n_candidates" in sub.columns:
            row["n_candidates_mean"] = float(sub["n_candidates"].mean())
        for col in metric_cols:
            values = sub[col].to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            row[f"{col}_mean"] = float(finite.mean()) if finite.size else float("nan")
            row[f"{col}_std"] = float(finite.std()) if finite.size else float("nan")
        agg_rows.append(row)

    return pd.DataFrame(agg_rows)


def aggregate_prioritization_csv(
    raw_path: str | Path,
    *,
    chunksize: int = 500_000,
    ks: Tuple[int, ...] = (10, 50, 100, 500),
    ndcg_k: int = 100,
) -> pd.DataFrame:
    """Aggregate a raw prioritization CSV without loading it all in memory."""
    raw_path = Path(raw_path)
    requested_metrics = (
        [f"recall@{k}" for k in ks]
        + ["recall@top1pct", "recall@top5pct", "mrr", f"ndcg@{ndcg_k}", "auroc", "enrichment@100"]
    )
    accum: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    group_cols: List[str] = []
    metric_cols: List[str] = []

    def _normalise_group_key(keys: Any) -> Tuple[Any, ...]:
        if not isinstance(keys, tuple):
            keys = (keys,)
        normalised: List[Any] = []
        for col, value in zip(group_cols, keys):
            if pd.isna(value):
                normalised.append("")
            elif col == "seed_size":
                normalised.append(int(value))
            elif col == "seed_fraction":
                normalised.append(round(float(value), 10))
            else:
                normalised.append(str(value))
        return tuple(normalised)

    for chunk in pd.read_csv(raw_path, chunksize=chunksize, low_memory=False):
        if not group_cols:
            metric_cols = [col for col in requested_metrics if col in chunk.columns]
            if not metric_cols:
                return chunk.iloc[0:0].copy()
            group_cols = [
                col
                for col in [
                    "gene_set",
                    "gene_set_name",
                    "source",
                    "disease_id",
                    "evidence_type",
                    "size_bin",
                    "seed_fraction",
                    "seed_fraction_label",
                    "candidate_pool",
                    "seed_size",
                    "scorer",
                ]
                if col in chunk.columns
            ]
        for col in group_cols:
            if col in chunk.columns:
                if col == "seed_size":
                    chunk[col] = pd.to_numeric(chunk[col], errors="coerce").astype("Int64")
                elif col == "seed_fraction":
                    chunk[col] = pd.to_numeric(chunk[col], errors="coerce").round(10)
                else:
                    chunk[col] = chunk[col].fillna("").astype(str)

        grouped = chunk.groupby(group_cols, dropna=False, sort=False)
        for keys, sub in grouped:
            keys = _normalise_group_key(keys)
            entry = accum.setdefault(
                keys,
                {
                    "keys": keys,
                    "n_repeats_eval": 0,
                    "n_held_out_sum": 0.0,
                    "n_held_out_count": 0,
                    "n_candidates_sum": 0.0,
                    "n_candidates_count": 0,
                    "metrics": {
                        col: {"sum": 0.0, "sumsq": 0.0, "count": 0}
                        for col in metric_cols
                    },
                },
            )
            entry["n_repeats_eval"] += int(pd.to_numeric(sub[metric_cols[0]], errors="coerce").notna().sum())
            if "n_held_out" in sub.columns:
                vals = pd.to_numeric(sub["n_held_out"], errors="coerce").to_numpy(dtype=float)
                finite = np.isfinite(vals)
                entry["n_held_out_sum"] += float(vals[finite].sum())
                entry["n_held_out_count"] += int(finite.sum())
            if "n_candidates" in sub.columns:
                vals = pd.to_numeric(sub["n_candidates"], errors="coerce").to_numpy(dtype=float)
                finite = np.isfinite(vals)
                entry["n_candidates_sum"] += float(vals[finite].sum())
                entry["n_candidates_count"] += int(finite.sum())
            for col in metric_cols:
                vals = pd.to_numeric(sub[col], errors="coerce").to_numpy(dtype=float)
                finite_vals = vals[np.isfinite(vals)]
                stats = entry["metrics"][col]
                stats["sum"] += float(finite_vals.sum())
                stats["sumsq"] += float((finite_vals * finite_vals).sum())
                stats["count"] += int(finite_vals.size)

    rows: List[Dict[str, Any]] = []
    for entry in accum.values():
        row: Dict[str, Any] = dict(zip(group_cols, entry["keys"]))
        if "seed_size" in row and row["seed_size"] != "":
            row["seed_size"] = int(row["seed_size"])
        if "seed_fraction" in row and row["seed_fraction"] != "":
            row["seed_fraction"] = float(row["seed_fraction"])
        row["n_repeats_eval"] = int(entry["n_repeats_eval"])
        if entry["n_held_out_count"]:
            row["n_held_out_mean"] = float(entry["n_held_out_sum"] / entry["n_held_out_count"])
        if entry["n_candidates_count"]:
            row["n_candidates_mean"] = float(entry["n_candidates_sum"] / entry["n_candidates_count"])
        for col, stats in entry["metrics"].items():
            count = int(stats["count"])
            if count:
                mean = float(stats["sum"] / count)
                var = max(float(stats["sumsq"] / count) - mean * mean, 0.0)
                row[f"{col}_mean"] = mean
                row[f"{col}_std"] = float(np.sqrt(var))
            else:
                row[f"{col}_mean"] = float("nan")
                row[f"{col}_std"] = float("nan")
        rows.append(row)

    return pd.DataFrame(rows)
