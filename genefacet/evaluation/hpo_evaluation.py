"""Level 4 — HPO phenotype evaluation.

For each HPO phenotype, automatically builds a biological context:
  - Tissues: top-K by total expression of phenotype genes
  - GO terms: statistically enriched (overrepresentation analysis, hypergeometric test)

Compares clustering of phenotype genes under global vs contextual embeddings,
with a negative-context control to verify the head genuinely uses context.

Usage::

    from genefacet.evaluation.hpo_evaluation import hpo_evaluation, load_hpo_phenotypes, select_diverse_phenotypes

    phenotypes = load_hpo_phenotypes(str(paths.HPO_GENES), data.gene_to_idx)
    selected = select_diverse_phenotypes(phenotypes, n=60)
    df = hpo_evaluation(model, data, selected, device=device)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from torch import Tensor
from torch_geometric.data import HeteroData

from genefacet.model.full_model import ContextualHeteroGNN

from .utils import contextual_from_precomputed, genes_to_idx


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_hpo_phenotypes(
    hpo_file: str,
    gene_to_idx: Dict[str, int],
    min_genes: int = 10,
) -> Dict[str, Tuple[str, List[str]]]:
    """Parse HPO phenotype_to_genes.txt and return phenotypes with enough genes.

    Parameters
    ----------
    hpo_file : str
        Path to ``phenotype_to_genes.txt``.
    gene_to_idx : dict
        Mapping ``{gene_symbol: graph_node_index}`` from the graph.
    min_genes : int
        Minimum number of genes that must be present in the graph.

    Returns
    -------
    dict
        ``{hpo_id: (hpo_name, [gene_symbol, ...])}`` — only phenotypes with
        ``len(genes_in_graph) >= min_genes``.
    """
    df = pd.read_csv(
        hpo_file,
        sep="\t",
        comment="#",
        names=["hpo_id", "hpo_name", "ncbi_gene_id", "gene_symbol", "disease_id"],
        dtype=str,
    )

    pheno: Dict[str, Tuple[str, List[str]]] = {}
    for hpo_id, group in df.groupby("hpo_id"):
        hpo_name = group["hpo_name"].iloc[0]
        symbols = group["gene_symbol"].dropna().unique().tolist()
        in_graph = [s for s in symbols if s in gene_to_idx]
        if len(in_graph) >= min_genes:
            pheno[hpo_id] = (hpo_name, in_graph)

    return pheno


# ---------------------------------------------------------------------------
# Diversity selection
# ---------------------------------------------------------------------------

def select_diverse_phenotypes(
    phenotypes: Dict[str, Tuple[str, List[str]]],
    n: int = 60,
    max_jaccard: float = 0.5,
    seed: int = 42,
) -> Dict[str, Tuple[str, List[str]]]:
    """Greedily select diverse phenotypes based on gene-set Jaccard overlap.

    Sorts candidates by descending gene count, then adds each phenotype only
    if its Jaccard similarity with every already-selected phenotype is below
    ``max_jaccard``.
    """
    rng = np.random.default_rng(seed)

    items = list(phenotypes.items())
    counts = np.array([len(v[1]) for _, v in items])
    noise = rng.uniform(0, 1e-6, size=len(items))
    order = np.argsort(-(counts + noise))
    items = [items[i] for i in order]

    selected: Dict[str, Tuple[str, List[str]]] = {}
    selected_sets: List[set] = []

    for hpo_id, (hpo_name, genes) in items:
        if len(selected) >= n:
            break
        gene_set = set(genes)
        too_similar = any(
            len(gene_set & sel) / max(len(gene_set | sel), 1) > max_jaccard
            for sel in selected_sets
        )
        if not too_similar:
            selected[hpo_id] = (hpo_name, genes)
            selected_sets.append(gene_set)

    return selected


# ---------------------------------------------------------------------------
# Pre-computed graph arrays (built once, reused for all phenotypes)
# ---------------------------------------------------------------------------

@dataclass
class _GraphArrays:
    """Numpy arrays extracted from the graph for fast vectorised operations."""
    # gene -> tissue
    gt_src: np.ndarray   # [E_gt]
    gt_dst: np.ndarray   # [E_gt]
    gt_w:   np.ndarray   # [E_gt] — log-TPM weights

    # gene -> cell_type (may be None if no cell_type nodes)
    gct_src: Optional[np.ndarray] = None   # [E_gct]
    gct_dst: Optional[np.ndarray] = None   # [E_gct]
    gct_w:   Optional[np.ndarray] = None   # [E_gct] — log-expr weights

    # Unique gene -> term pairs (multiple annotation records count once).
    gk_src: np.ndarray = None   # [E_gk]
    gk_dst: np.ndarray = None   # [E_gk]

    # background counts (constant for all phenotypes)
    bg_term_count:   np.ndarray = None  # [n_terms]   — genes per term
    bg_tissue_score: np.ndarray = None  # [n_tissues] — sum log-TPM over all genes
    bg_celltype_score: Optional[np.ndarray] = None  # [n_celltypes] — sum log-expr

    n_genes:   int = 0
    n_tissues: int = 0
    n_celltypes: int = 0
    n_terms:   int = 0


def _build_graph_arrays(data: HeteroData) -> _GraphArrays:
    gt_ei = data["gene", "expressed_in", "tissue"].edge_index
    gt_w  = data["gene", "expressed_in", "tissue"].edge_weight

    gk_ei = data["gene", "related_to", "term"].edge_index

    n_genes   = int(data["gene"].num_nodes)
    n_tissues = int(data["tissue"].num_nodes)
    n_terms   = int(data["term"].num_nodes)

    gt_src = gt_ei[0].numpy()
    gt_dst = gt_ei[1].numpy()
    gt_w_np = gt_w.numpy().astype(np.float32)

    # ORA counts genes, not annotation records. Deduplicate both query and
    # background through these shared arrays, without changing the GNN graph.
    gk_src, gk_dst = np.unique(gk_ei.numpy(), axis=1)

    bg_term_count = np.bincount(gk_dst, minlength=n_terms).astype(np.int32)

    bg_tissue_score = np.zeros(n_tissues, dtype=np.float32)
    np.add.at(bg_tissue_score, gt_dst, gt_w_np)

    # Cell type edges (optional)
    gct_src = gct_dst = gct_w_np = bg_celltype_score = None
    n_celltypes = 0
    if "cell_type" in data.node_types:
        try:
            gct_ei = data["gene", "expressed_in", "cell_type"].edge_index
            gct_w = data["gene", "expressed_in", "cell_type"].edge_weight
            n_celltypes = int(data["cell_type"].num_nodes)
            gct_src = gct_ei[0].numpy()
            gct_dst = gct_ei[1].numpy()
            gct_w_np = gct_w.numpy().astype(np.float32)
            bg_celltype_score = np.zeros(n_celltypes, dtype=np.float32)
            np.add.at(bg_celltype_score, gct_dst, gct_w_np)
        except KeyError:
            pass

    return _GraphArrays(
        gt_src=gt_src, gt_dst=gt_dst, gt_w=gt_w_np,
        gct_src=gct_src, gct_dst=gct_dst, gct_w=gct_w_np,
        gk_src=gk_src, gk_dst=gk_dst,
        bg_term_count=bg_term_count,
        bg_tissue_score=bg_tissue_score,
        bg_celltype_score=bg_celltype_score,
        n_genes=n_genes, n_tissues=n_tissues,
        n_celltypes=n_celltypes, n_terms=n_terms,
    )


# ---------------------------------------------------------------------------
# Vectorised tissue scoring
# ---------------------------------------------------------------------------

def _top_tissues(
    gene_idx_np: np.ndarray,
    ga: _GraphArrays,
    top_k: int,
    min_fold: float = 1.5,
) -> np.ndarray:
    """Return indices of top-K tissues by fold enrichment over background.

    fold = (panel_mean_expr) / (background_mean_expr)
         = (panel_sum / n_panel) / (bg_sum / n_total)

    Only tissues with fold >= ``min_fold`` are considered, so context size
    is adaptive: gene sets with few truly specific tissues get smaller
    tissue contexts rather than padding with low-enrichment tissues.
    """
    if top_k == 0:
        return np.array([], dtype=np.int64)
    mask = np.isin(ga.gt_src, gene_idx_np)
    panel_sum = np.zeros(ga.n_tissues, dtype=np.float32)
    np.add.at(panel_sum, ga.gt_dst[mask], ga.gt_w[mask])

    n_panel = float(len(gene_idx_np))
    N_total = float(ga.n_genes)
    fold = (panel_sum / n_panel) / (ga.bg_tissue_score / N_total + 1e-8)

    candidates = np.where((panel_sum > 0) & (fold >= min_fold))[0]
    if len(candidates) == 0:
        return np.array([], dtype=np.int64)
    if len(candidates) <= top_k:
        return candidates[np.argsort(-fold[candidates], kind="stable")]
    order = np.argsort(-fold[candidates], kind="stable")[:top_k]
    return candidates[order]


def _top_celltypes(
    gene_idx_np: np.ndarray,
    ga: _GraphArrays,
    top_k: int,
    min_fold: float = 1.5,
) -> np.ndarray:
    """Return indices of top-K cell types by fold enrichment over background.

    Same algorithm as :func:`_top_tissues` but for the sparse gene-cell_type
    subgraph. Only expressed cell types are considered.
    """
    if top_k == 0 or ga.gct_src is None or ga.n_celltypes == 0:
        return np.array([], dtype=np.int64)

    mask = np.isin(ga.gct_src, gene_idx_np)
    panel_sum = np.zeros(ga.n_celltypes, dtype=np.float32)
    np.add.at(panel_sum, ga.gct_dst[mask], ga.gct_w[mask])

    n_panel = float(len(gene_idx_np))
    N_total = float(ga.n_genes)
    fold = (panel_sum / n_panel) / (ga.bg_celltype_score / N_total + 1e-8)

    candidates = np.where((panel_sum > 0) & (fold >= min_fold))[0]
    if len(candidates) == 0:
        return np.array([], dtype=np.int64)
    if len(candidates) <= top_k:
        return candidates[np.argsort(-fold[candidates], kind="stable")]
    order = np.argsort(-fold[candidates], kind="stable")[:top_k]
    return candidates[order]


# ---------------------------------------------------------------------------
# Vectorised GO overrepresentation analysis
# ---------------------------------------------------------------------------

def _ora_full(
    gene_idx_np: np.ndarray,
    ga: _GraphArrays,
    fdr_threshold: float = 0.05,
    min_annotated: int = 2,
    max_terms: int = 15,
    min_fold: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hypergeometric ORA — fully vectorised.

    A term must pass *both* FDR and a minimum fold-enrichment threshold to be
    selected.  The fold filter removes terms that are statistically significant
    only because the panel is large but are not biologically specific
    (e.g. ``nucleus``, ``binding`` for a 500-gene panel).

    Returns
    -------
    term_indices : np.ndarray[int64]   — significant term node indices
    padj         : np.ndarray[float64] — BH-adjusted p-values (same order)
    k_pheno      : np.ndarray[int32]   — phenotype gene count per term
    """
    n_pheno = len(gene_idx_np)
    n_total = ga.n_genes

    pheno_mask = np.isin(ga.gk_src, gene_idx_np)
    pheno_count = np.bincount(ga.gk_dst[pheno_mask], minlength=ga.n_terms).astype(np.int32)

    cand_mask = pheno_count >= min_annotated
    cand_terms = np.where(cand_mask)[0]
    if len(cand_terms) == 0:
        empty = np.array([], dtype=np.int64)
        return empty, np.array([], dtype=np.float64), np.array([], dtype=np.int32)

    k_arr = pheno_count[cand_terms].astype(int)
    K_arr = ga.bg_term_count[cand_terms].astype(int)

    pvalues = stats.hypergeom.sf(k_arr - 1, n_total, K_arr, n_pheno)

    # BH correction
    m = len(pvalues)
    sorted_idx = np.argsort(pvalues, kind="stable")
    ranks = np.empty(m, dtype=float)
    ranks[sorted_idx] = np.arange(1, m + 1)
    adj = np.minimum(1.0, pvalues * m / ranks)
    for i in range(m - 2, -1, -1):
        adj[sorted_idx[i]] = min(adj[sorted_idx[i]], adj[sorted_idx[i + 1]])

    # fold = (k/n_pheno) / (K/n_total) — filter out biologically generic terms
    fold = (k_arr.astype(float) / n_pheno) / (K_arr.astype(float) / n_total + 1e-8)

    sig_mask = (adj <= fdr_threshold) & (fold >= min_fold)
    sig_terms = cand_terms[sig_mask]
    sig_padj  = adj[sig_mask]
    sig_k     = k_arr[sig_mask]

    if len(sig_terms) == 0:
        empty = np.array([], dtype=np.int64)
        return empty, np.array([], dtype=np.float64), np.array([], dtype=np.int32)

    # Cap to max_terms: rank by fold enrichment descending (most specific first).
    # Many terms share a fold (same k and K); break ties by adjusted p-value, then
    # term index, so the selection does not depend on the sort implementation.
    sig_fold = fold[sig_mask]
    order = np.lexsort((sig_terms, sig_padj, -sig_fold))
    sig_terms = sig_terms[order]
    sig_padj  = sig_padj[order]
    sig_k     = sig_k[order]
    if len(sig_terms) > max_terms:
        sig_terms = sig_terms[:max_terms]
        sig_padj  = sig_padj[:max_terms]
        sig_k     = sig_k[:max_terms]

    return sig_terms.astype(np.int64), sig_padj, sig_k.astype(np.int32)


def _ora_terms(
    gene_idx_np: np.ndarray,
    ga: _GraphArrays,
    fdr_threshold: float = 0.05,
    min_annotated: int = 2,
    max_terms: int = 15,
) -> np.ndarray:
    """Return only significant term node indices (wrapper around _ora_full)."""
    if max_terms == 0:
        return np.array([], dtype=np.int64)
    terms, _, _ = _ora_full(gene_idx_np, ga, fdr_threshold, min_annotated, max_terms)
    return terms


# ---------------------------------------------------------------------------
# Context description (human-readable export)
# ---------------------------------------------------------------------------

def describe_hpo_contexts(
    phenotypes: Dict[str, Tuple[str, List[str]]],
    data: HeteroData,
    top_k_tissues: int = 5,
    fdr_threshold: float = 0.05,
    max_terms: int = 15,
) -> pd.DataFrame:
    """Build and describe biological contexts for all HPO phenotypes.

    For each phenotype computes:
    * Top-K tissues by summed log-TPM expression, with their scores.
    * ORA-enriched GO terms (hypergeometric BH FDR), with GO IDs, adjusted
      p-values, and phenotype-gene overlap counts.

    Parameters
    ----------
    phenotypes : dict
        ``{hpo_id: (hpo_name, [gene_symbol, ...])}``
    data : HeteroData
        Full graph (CPU).
    top_k_tissues, fdr_threshold, max_terms
        Same defaults as :func:`hpo_evaluation`.

    Returns
    -------
    pd.DataFrame
        One row per phenotype × GO term (long format for GO terms) would be
        unwieldy; instead one row per phenotype with semicolon-separated
        string columns::

            hpo_id | hpo_name | n_genes_in_graph
            | n_context_tissues | tissues
            | n_context_terms   | go_terms
    """
    # Reverse mappings
    idx_to_tissue = {v: k for k, v in data["tissue"].node_names.items()}
    idx_to_goid   = {v: k for k, v in data.name_to_idx.items()}
    idx_to_ct = None
    if "cell_type" in data.node_types and hasattr(data["cell_type"], "node_names"):
        idx_to_ct = {v: k for k, v in data["cell_type"].node_names.items()}

    gene_to_idx = data.gene_to_idx
    ga = _build_graph_arrays(data.cpu())

    rows: List[Dict] = []
    for hpo_id, (hpo_name, gene_symbols) in phenotypes.items():
        gene_idx = genes_to_idx(gene_symbols, gene_to_idx)
        if gene_idx.size(0) < 2:
            continue
        gene_idx_np = gene_idx.numpy()

        # --- Tissues ---
        mask_t = np.isin(ga.gt_src, gene_idx_np)
        scores = np.zeros(ga.n_tissues, dtype=np.float32)
        np.add.at(scores, ga.gt_dst[mask_t], ga.gt_w[mask_t])
        top_t_idx = np.argsort(-scores, kind="stable")[:top_k_tissues]
        top_t_idx = top_t_idx[scores[top_t_idx] > 0]

        tissue_strs = [
            f"{idx_to_tissue.get(int(t), str(t))} ({scores[t]:.2f})"
            for t in top_t_idx
        ]

        # --- GO terms with p-values ---
        term_idx_np, padj, k_pheno = _ora_full(
            gene_idx_np, ga, fdr_threshold, max_terms=max_terms
        )
        # Sort by padj ascending
        if len(term_idx_np) > 0:
            order = np.argsort(padj, kind="stable")
            term_idx_np = term_idx_np[order]
            padj        = padj[order]
            k_pheno     = k_pheno[order]

        go_strs = [
            f"{idx_to_goid.get(int(t), str(t))} "
            f"(k={int(k_pheno[i])}, K={int(ga.bg_term_count[t])}, "
            f"fold={k_pheno[i] / len(gene_idx_np) / (ga.bg_term_count[t] / ga.n_genes + 1e-8):.2f}, "
            f"padj={padj[i]:.2e})"
            for i, t in enumerate(term_idx_np)
        ]

        # --- Cell types ---
        ct_strs = []
        if ga.gct_src is not None and ga.n_celltypes > 0:
            mask_ct = np.isin(ga.gct_src, gene_idx_np)
            ct_scores = np.zeros(ga.n_celltypes, dtype=np.float32)
            np.add.at(ct_scores, ga.gct_dst[mask_ct], ga.gct_w[mask_ct])
            top_ct_idx = np.argsort(-ct_scores, kind="stable")[:5]
            top_ct_idx = top_ct_idx[ct_scores[top_ct_idx] > 0]
            ct_strs = [
                f"{idx_to_ct.get(int(c), str(c)) if idx_to_ct else str(int(c))} ({ct_scores[c]:.2f})"
                for c in top_ct_idx
            ]

        rows.append({
            "hpo_id":            hpo_id,
            "hpo_name":          hpo_name,
            "n_genes_in_graph":  int(gene_idx.size(0)),
            "n_context_tissues": len(top_t_idx),
            "tissues":           "; ".join(tissue_strs),
            "n_context_celltypes": len(ct_strs),
            "celltypes":         "; ".join(ct_strs),
            "n_context_terms":   len(term_idx_np),
            "go_terms":          "; ".join(go_strs),
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Negative context
# ---------------------------------------------------------------------------

def _random_context(
    gene_idx_np: np.ndarray,
    ga: _GraphArrays,
    n_tissues: int,
    n_terms: int,
    rng: np.random.Generator,
    n_celltypes: int = 0,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Sample tissues/terms/cell_types that are NOT associated with this phenotype."""
    # Tissues to exclude: top-5K by expression (generous exclusion)
    mask_t = np.isin(ga.gt_src, gene_idx_np)
    scores = np.zeros(ga.n_tissues, dtype=np.float32)
    np.add.at(scores, ga.gt_dst[mask_t], ga.gt_w[mask_t])
    correct_tis = set(np.argsort(-scores, kind="stable")[:max(n_tissues, 5)].tolist())

    other_tis = np.array([t for t in range(ga.n_tissues) if t not in correct_tis], dtype=np.int64)
    if len(other_tis) < n_tissues:
        other_tis = np.arange(ga.n_tissues, dtype=np.int64)
    neg_tis = rng.choice(other_tis, size=min(n_tissues, len(other_tis)), replace=False)

    # GO terms to exclude: any term annotating a phenotype gene
    pheno_mask = np.isin(ga.gk_src, gene_idx_np)
    pheno_terms = set(ga.gk_dst[pheno_mask].tolist())
    other_terms = np.array([t for t in range(ga.n_terms) if t not in pheno_terms], dtype=np.int64)
    if len(other_terms) < n_terms:
        other_terms = np.arange(ga.n_terms, dtype=np.int64)
    neg_terms = rng.choice(other_terms, size=min(n_terms, len(other_terms)), replace=False)

    # Cell types
    neg_ct = None
    if n_celltypes > 0 and ga.gct_src is not None and ga.n_celltypes > 0:
        mask_ct = np.isin(ga.gct_src, gene_idx_np)
        ct_scores = np.zeros(ga.n_celltypes, dtype=np.float32)
        np.add.at(ct_scores, ga.gct_dst[mask_ct], ga.gct_w[mask_ct])
        correct_ct = set(np.argsort(-ct_scores, kind="stable")[:max(n_celltypes, 5)].tolist())

        expressed_ct = np.unique(ga.gct_dst)
        other_ct = np.array([c for c in expressed_ct if c not in correct_ct], dtype=np.int64)
        if len(other_ct) < n_celltypes:
            other_ct = expressed_ct
        if len(other_ct) > 0:
            neg_ct = rng.choice(other_ct, size=min(n_celltypes, len(other_ct)), replace=False)
        else:
            neg_ct = np.array([], dtype=np.int64)

    return neg_tis, neg_terms, neg_ct


# ---------------------------------------------------------------------------
# Clustering metrics
# ---------------------------------------------------------------------------

def _phenotype_metrics(
    h_panel: Tensor, h_others: Tensor, sample: int = 500
) -> Tuple[float, float, float, float]:
    if h_panel.size(0) < 2 or h_others.size(0) == 0:
        return 0.0, 0.0, 0.0, 0.0

    if h_others.size(0) > sample:
        generator = torch.Generator(device=h_others.device).manual_seed(0)
        idx = torch.randperm(
            h_others.size(0), generator=generator, device=h_others.device
        )[:sample]
        h_others = h_others[idx]

    hp = F.normalize(h_panel, dim=-1)
    ho = F.normalize(h_others, dim=-1)

    # intra
    sim_pp = hp @ hp.t()
    n = hp.size(0)
    mask_up = torch.triu(torch.ones(n, n, dtype=torch.bool, device=hp.device), diagonal=1)
    intra = float((1.0 - sim_pp[mask_up]).mean())

    # inter
    inter = float((1.0 - hp @ ho.t()).mean())

    ratio = inter / max(intra, 1e-8)

    # silhouette
    sim_po = hp @ ho.t()
    scores = []
    for i in range(n):
        mask_i = torch.ones(n, dtype=torch.bool, device=hp.device)
        mask_i[i] = False
        a = float((1.0 - sim_pp[i, mask_i]).mean())
        b = float((1.0 - sim_po[i]).mean())
        denom = max(a, b)
        scores.append((b - a) / denom if denom > 0 else 0.0)
    sil = float(np.mean(scores))

    return intra, inter, ratio, sil


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

# Context variants: (label, n_tissues, max_terms_ORA, n_celltypes)
_CTX_VARIANTS: List[Tuple[str, int, int, int]] = [
    ("tis",          5,  0, 0),   # top-5 tissues only
    ("ct",           0,  0, 5),   # top-5 cell types only
    ("terms",        0, 15, 0),   # top-15 ORA GO terms only
    ("combined",     3, 10, 0),   # top-3 tissues + top-10 ORA GO terms
    ("terms_ct",     0, 10, 3),   # top-10 GO terms + top-3 cell types
    ("combined_ct",  3, 10, 3),   # top-3 tissues + top-10 GO terms + top-3 cell types
    ("tis_ct",       3,  0, 3),   # top-3 tissues + top-3 cell types
]
# Negative-context control: size matches the combined_ct variant.
_NEG_N_TISSUES   = 3
_NEG_N_TERMS     = 10
_NEG_N_CELLTYPES = 3
_N_NEG_CONTEXTS  = 5   # draws with seeds 0..N-1 → report mean ± std


@torch.no_grad()
def hpo_evaluation(
    model: ContextualHeteroGNN,
    data: HeteroData,
    phenotypes: Dict[str, Tuple[str, List[str]]],
    device: str = "cpu",
    fdr_threshold: float = 0.05,
) -> pd.DataFrame:
    """Evaluate HPO phenotypes with multiple context shapes and negative controls.

    For each phenotype computes clustering metrics under:

    * **global** — backbone only (no context).
    * **ctx_{tis}** — top-5 tissues only.
      If none reaches 1.5-fold enrichment, use the single highest-fold
      expressed tissue so that tissue conditions remain evaluable.
    * **ctx_{terms}** — top-15 ORA GO terms only.
    * **ctx_{combined}** — top-3 tissues + top-10 ORA GO terms.
    * **ctx_{terms_ct}** — top-10 GO terms + top-3 cell types.
    * **neg (mean ± std)** — :data:`_N_NEG_CONTEXTS` random wrong contexts
      (combined size), used as the null baseline.

    Pre-computes graph arrays once, then each phenotype only needs fast
    numpy operations for context building.
    """
    model.eval()
    gene_to_idx = data.gene_to_idx

    # Pre-compute backbone once
    data_dev = data.to(device)
    h_dict = model.encode_global(data_dev)
    h_gene_global = h_dict["gene"]  # [n_genes, d]

    # Pre-compute numpy graph arrays from CPU data (only done once for all phenotypes)
    ga = _build_graph_arrays(data.cpu())

    rows: List[Dict] = []

    for i, (hpo_id, (hpo_name, gene_symbols)) in enumerate(phenotypes.items()):
        gene_idx = genes_to_idx(gene_symbols, gene_to_idx)
        if gene_idx.size(0) < 2:
            continue

        gene_idx_np = gene_idx.numpy()
        gene_idx_dev = gene_idx.to(device)

        # Other-gene mask (vectorised)
        in_mask = torch.zeros(ga.n_genes, dtype=torch.bool, device=device)
        in_mask[gene_idx_dev] = True
        other_mask = ~in_mask

        # --- Global ---
        h_panel_g = h_gene_global[gene_idx_dev]
        h_others_g = h_gene_global[other_mask]
        intra_g, inter_g, ratio_g, sil_g = _phenotype_metrics(h_panel_g, h_others_g)

        row: Dict = {
            "hpo_id": hpo_id,
            "hpo_name": hpo_name,
            "n_genes_total": len(gene_symbols),
            "n_genes_in_graph": int(gene_idx.size(0)),
            "intra_dist_global": intra_g,
            "inter_dist_global": inter_g,
            "ratio_global": ratio_g,
            "silhouette_global": sil_g,
        }

        # --- Context variants ---
        any_valid = False
        for v_label, n_tis, max_t, n_ct in _CTX_VARIANTS:
            tis_np   = _top_tissues(gene_idx_np, ga, n_tis) if n_tis > 0 else np.array([], dtype=np.int64)
            if n_tis > 0 and len(tis_np) == 0:
                tis_np = _top_tissues(gene_idx_np, ga, 1, min_fold=0.0)
            term_np  = _ora_terms(gene_idx_np, ga, fdr_threshold, max_terms=max_t)
            ct_np    = _top_celltypes(gene_idx_np, ga, n_ct) if n_ct > 0 else np.array([], dtype=np.int64)

            row[f"n_ctx_tis_{v_label}"]   = len(tis_np)
            row[f"n_ctx_terms_{v_label}"] = len(term_np)
            row[f"n_ctx_ct_{v_label}"]    = len(ct_np)

            has_ctx = len(tis_np) > 0 or len(term_np) > 0 or len(ct_np) > 0
            if not has_ctx:
                for m in ("intra_dist", "inter_dist", "ratio", "silhouette"):
                    row[f"{m}_ctx_{v_label}"] = float("nan")
                continue

            any_valid = True
            tis_dev  = torch.from_numpy(tis_np).to(device)
            term_dev = torch.from_numpy(term_np).to(device)
            ct_dev   = torch.from_numpy(ct_np).to(device) if len(ct_np) > 0 else None
            h_ctx = contextual_from_precomputed(
                model, h_dict, tis_dev, term_dev, celltypes=ct_dev
            )
            intra_c, inter_c, ratio_c, sil_c = _phenotype_metrics(
                h_ctx[gene_idx_dev], h_ctx[other_mask]
            )
            row[f"intra_dist_ctx_{v_label}"] = intra_c
            row[f"inter_dist_ctx_{v_label}"] = inter_c
            row[f"ratio_ctx_{v_label}"]      = ratio_c
            row[f"silhouette_ctx_{v_label}"] = sil_c

        if not any_valid:
            continue

        # --- Multiple negative contexts (mean ± std) ---
        neg_ratios: List[float] = []
        neg_sils:   List[float] = []
        for seed_offset in range(_N_NEG_CONTEXTS):
            rng_neg = np.random.default_rng(seed_offset)
            neg_tis_np, neg_terms_np, neg_ct_np = _random_context(
                gene_idx_np, ga,
                n_tissues=_NEG_N_TISSUES,
                n_terms=_NEG_N_TERMS,
                rng=rng_neg,
                n_celltypes=_NEG_N_CELLTYPES,
            )
            neg_ct_dev = torch.from_numpy(neg_ct_np).to(device) if neg_ct_np is not None and len(neg_ct_np) > 0 else None
            h_neg = contextual_from_precomputed(
                model, h_dict,
                torch.from_numpy(neg_tis_np).to(device),
                torch.from_numpy(neg_terms_np).to(device),
                celltypes=neg_ct_dev,
            )
            _, _, ratio_neg, sil_neg = _phenotype_metrics(
                h_neg[gene_idx_dev], h_neg[other_mask]
            )
            neg_ratios.append(ratio_neg)
            neg_sils.append(sil_neg)

        row["ratio_neg_mean"]      = float(np.mean(neg_ratios))
        row["ratio_neg_std"]       = float(np.std(neg_ratios))
        row["silhouette_neg_mean"] = float(np.mean(neg_sils))
        row["silhouette_neg_std"]  = float(np.std(neg_sils))

        rows.append(row)

        if (i + 1) % 10 == 0:
            print(f"  [{i + 1}/{len(phenotypes)}] {hpo_name[:50]}")

    return pd.DataFrame(rows)
