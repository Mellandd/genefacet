"""Tissue-specific retrieval stress test: python -m experiments.tissue_retrieval.

Each GTEx tissue T defines a gene set of up to 100 genes whose highest
expression is in T, with tissue specificity tau >= 0.5 and log(1 + TPM) >= 1 in T;
tissues with at least 30 such genes are kept (38 sets). Retrieval uses 5, 10
and 20 seeds, ten repeats and at least five held-out genes, with the scorers of
Suppl. Table S14. Writes ``results/primary/tissue``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

from genefacet import paths
from genefacet.evaluation.prioritization import (
    aggregate_prioritization_results,
    build_scorers,
    prioritization_evaluation,
)
from genefacet.evaluation.utils import load_graph, load_model

# Tissue gene-set construction
TAU_THRESHOLD = 0.5
LOGTPM_THRESHOLD = 1.0
TOP_N_PER_TISSUE = 100
MIN_GENES_PER_TISSUE = 30

# Retrieval
SEED_SIZES = (5, 10, 20)
N_REPEATS = 10
MIN_HELD_OUT = 5
SCORERS = ["random", "gnn_global", "gnn_ctx_improved_ct", "gnn_ctx_wrong",
           "scgpt_token", "geneformer_token", "gene2vec"]


def build_tissue_gene_sets(
    data: HeteroData,
    tau_threshold: float = TAU_THRESHOLD,
    logtpm_threshold: float = LOGTPM_THRESHOLD,
    top_n: int = TOP_N_PER_TISSUE,
    min_genes: int = MIN_GENES_PER_TISSUE,
) -> Tuple[Dict[str, Tuple[int, List[str]]], pd.DataFrame]:
    """Build tissue-specific gene sets.

    Returns
    -------
    gene_sets : dict
        ``{tissue_name: (tissue_idx, [gene_symbol, ...])}``.
    summary : pd.DataFrame
        Per-tissue summary (n_candidates, n_kept, mean tau, etc.).
    """
    n_genes = int(data["gene"].num_nodes)
    n_tissues = int(data["tissue"].num_nodes)

    edge = data["gene", "expressed_in", "tissue"]
    src = edge.edge_index[0].numpy()
    dst = edge.edge_index[1].numpy()
    log_tpm_e = edge.edge_attr[:, 0].numpy()
    tau_e = edge.edge_attr[:, 1].numpy()

    # Dense expression matrix; 0 means TPM=0 (no edge)
    expr = np.zeros((n_genes, n_tissues), dtype=np.float32)
    expr[src, dst] = log_tpm_e

    # Per-gene tau (constant across that gene's edges)
    tau = np.zeros(n_genes, dtype=np.float32)
    tau[src] = tau_e  # last write wins, but tau is constant per gene

    # argmax tissue per gene (over all tissues; genes with no expression have argmax=0 by default)
    argmax_t = expr.argmax(axis=1)
    has_any_expr = (expr > 0).any(axis=1)

    idx_to_tissue = {v: k for k, v in data["tissue"].node_names.items()}
    idx_to_gene = {v: k for k, v in data.gene_to_idx.items()}

    rows = []
    gene_sets: Dict[str, Tuple[int, List[str]]] = {}
    for t in range(n_tissues):
        # Eligible: argmax==t, expressed there, tau high, log_tpm high
        eligible = (argmax_t == t) & has_any_expr & \
                   (tau >= tau_threshold) & (expr[:, t] >= logtpm_threshold)
        n_elig = int(eligible.sum())
        if n_elig == 0:
            rows.append({"tissue": idx_to_tissue.get(t, str(t)),
                         "tissue_idx": t, "n_eligible": 0,
                         "n_kept": 0, "mean_tau": np.nan,
                         "mean_log_tpm": np.nan})
            continue

        # Rank eligible by log_tpm at T descending; take top-N
        candidate_ids = np.where(eligible)[0]
        order = np.argsort(-expr[candidate_ids, t])
        kept = candidate_ids[order[:top_n]]

        rows.append({
            "tissue": idx_to_tissue.get(t, str(t)),
            "tissue_idx": t,
            "n_eligible": n_elig,
            "n_kept": int(len(kept)),
            "mean_tau": float(tau[kept].mean()),
            "mean_log_tpm": float(expr[kept, t].mean()),
        })

        if len(kept) >= min_genes:
            tissue_name = idx_to_tissue.get(t, f"tissue_{t}")
            symbols = [idx_to_gene[int(g)] for g in kept]
            gene_sets[tissue_name] = (t, symbols)

    summary = pd.DataFrame(rows).sort_values("n_kept", ascending=False)
    return gene_sets, summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--output", default=str(paths.TISSUE_RETRIEVAL))
    out_dir = Path(p.parse_args().output)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = load_graph(str(paths.GRAPH), device="cpu")
    model = load_model(str(paths.PRIMARY_CKPT), device=device)

    gene_sets, summary = build_tissue_gene_sets(data)
    summary.to_csv(out_dir / "tissue_set_summary.csv", index=False)
    print(f"[tissue] {len(gene_sets)} tissues with >= {MIN_GENES_PER_TISSUE} eligible genes")

    with torch.no_grad():
        h_dict = model.encode_global(data.clone().to(device))  # keep ``data`` on CPU
    scorers = build_scorers(
        model, data, h_dict=h_dict,
        extra_embedding_paths={k: str(v) for k, v in paths.EXTERNAL_EMBEDDINGS.items()},
        include_random=True, include_gnn=True, device=device,
    )
    scorers = {name: scorers[name] for name in SCORERS}

    df = prioritization_evaluation(
        {name: symbols for name, (_, symbols) in gene_sets.items()}, data, scorers,
        seed_sizes=SEED_SIZES, n_repeats=N_REPEATS, min_held_out=MIN_HELD_OUT,
    )
    df.to_csv(out_dir / "tissue_prioritization_raw.csv", index=False)
    aggregate_prioritization_results(df).to_csv(out_dir / "tissue_prioritization_summary.csv", index=False)
    print(df[df["seed_size"] == 5].groupby("scorer")[["recall@100", "auroc"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
