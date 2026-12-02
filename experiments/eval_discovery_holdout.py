"""Annotation-depletion test: python -m experiments.eval_discovery_holdout.

Held-out genes of each HPO/panel set lost all their GO annotations before the
model was retrained. Seeds (5, 10 or 20, ten repeats) come from the annotated
part of the set; candidates are ranked within the 2,100 depleted genes
(``discovery`` pool) and over the whole graph (``all_graph``). Reads
``data/processed/discovery_holdout`` and its retrained checkpoint; writes
``results/discovery_holdout``.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from genefacet import paths
from genefacet.evaluation.prioritization import (
    SplitSpec,
    aggregate_prioritization_results,
    build_scorers,
    plan_adaptive_splits,
)
from genefacet.evaluation.utils import genes_to_idx, load_graph, load_model


METRIC_KS = (10, 50, 100, 500)
DEFAULT_SCORERS = "random,gnn_global,gnn_ctx_improved_ct,gnn_ctx_wrong"


def _pick_device(raw: str) -> str:
    if raw == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return raw


def _parse_csv(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    return [token.strip() for token in raw.split(",") if token.strip()]


def _split_symbols(raw: object) -> List[str]:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return []
    text = str(raw).strip()
    if not text:
        return []
    return [token for token in text.split(";") if token]


def _stable_seed(*parts: object) -> int:
    payload = "::".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little") & 0xFFFFFFFF


def _candidate_mask(
    n_genes: int,
    pool: str,
    discovery_idx: np.ndarray,
    *,
    eval_universe_idx: Optional[np.ndarray] = None,
    source_universe_idx: Optional[np.ndarray] = None,
) -> np.ndarray:
    pool_norm = pool.strip().lower()
    mask = np.ones(n_genes, dtype=bool)
    if pool_norm in {"all", "all_graph"}:
        return mask
    mask[:] = False
    if pool_norm == "discovery":
        mask[discovery_idx] = True
        return mask
    if pool_norm == "eval_universe" and eval_universe_idx is not None:
        mask[eval_universe_idx] = True
        return mask
    if pool_norm == "source_universe" and source_universe_idx is not None:
        mask[source_universe_idx] = True
        return mask
    raise ValueError(f"Unknown candidate pool: {pool!r}")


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


def _dcg_binary(labels: np.ndarray) -> float:
    if labels.size == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, labels.size + 2))
    return float(np.sum(labels * discounts))


def _compute_metrics_in_pool(
    scores: np.ndarray,
    seed_idx: np.ndarray,
    heldout_idx: np.ndarray,
    candidate_mask: np.ndarray,
    *,
    ks: Tuple[int, ...] = METRIC_KS,
    ndcg_k: int = 100,
) -> Dict[str, float]:
    n_total = scores.shape[0]
    mask = candidate_mask.copy()
    mask[seed_idx] = False
    held_mask = np.zeros(n_total, dtype=bool)
    held_mask[heldout_idx] = True
    positive_mask = mask & held_mask

    n_pos = int(positive_mask.sum())
    n_candidates = int(mask.sum())
    out: Dict[str, float] = {"n_held_out": n_pos, "n_candidates": n_candidates}
    if n_pos == 0 or n_candidates <= n_pos:
        for k in ks:
            out[f"recall@{k}"] = float("nan")
        out["recall@top1pct"] = float("nan")
        out["recall@top5pct"] = float("nan")
        out["mrr"] = float("nan")
        out[f"ndcg@{ndcg_k}"] = float("nan")
        out["auroc"] = float("nan")
        out["enrichment@100"] = float("nan")
        return out

    cand_idx = np.where(mask)[0]
    cand_scores = scores[cand_idx].astype(float, copy=True)
    cand_scores = np.nan_to_num(cand_scores, nan=-np.inf)
    order = np.argsort(-cand_scores, kind="mergesort")
    ranked = cand_idx[order]
    ranked_labels = held_mask[ranked].astype(float)

    for k in ks:
        top = ranked_labels[: min(k, ranked_labels.size)]
        out[f"recall@{k}"] = float(top.sum() / n_pos)

    top1_k = max(1, int(np.ceil(n_candidates * 0.01)))
    top5_k = max(1, int(np.ceil(n_candidates * 0.05)))
    out["recall@top1pct"] = float(ranked_labels[:top1_k].sum() / n_pos)
    out["recall@top5pct"] = float(ranked_labels[:top5_k].sum() / n_pos)

    pos_ranks = np.where(ranked_labels > 0)[0]
    out["mrr"] = float(1.0 / (pos_ranks[0] + 1)) if pos_ranks.size else 0.0

    top_labels = ranked_labels[: min(ndcg_k, ranked_labels.size)]
    dcg = _dcg_binary(top_labels)
    ideal = _dcg_binary(np.ones(min(n_pos, ndcg_k), dtype=float))
    out[f"ndcg@{ndcg_k}"] = float(dcg / ideal) if ideal > 0 else float("nan")

    y_true = held_mask[cand_idx].astype(int)
    y_score = scores[cand_idx].astype(float, copy=True)
    y_score = np.nan_to_num(y_score, nan=0.0, neginf=0.0, posinf=0.0)
    if y_true.min() != y_true.max():
        out["auroc"] = float(roc_auc_score(y_true, y_score))
    else:
        out["auroc"] = float("nan")

    k100 = min(100, n_candidates)
    expected = k100 / max(n_candidates, 1)
    recall100 = out.get("recall@100", float("nan"))
    out["enrichment@100"] = float(recall100 / expected) if np.isfinite(recall100) and expected > 0 else float("nan")
    return out


def _load_discovery_indices(path: Path, data) -> np.ndarray:
    df = pd.read_csv(path)
    if "gene_idx" in df.columns:
        return df["gene_idx"].dropna().astype(int).to_numpy()
    if "gene_symbol" not in df.columns:
        raise ValueError(f"{path} needs gene_idx or gene_symbol")
    return genes_to_idx(df["gene_symbol"].dropna().tolist(), data.gene_to_idx).numpy()


def _load_existing(raw_path: Path, resume: bool) -> Tuple[pd.DataFrame, set[tuple]]:
    if not resume or not raw_path.exists():
        return pd.DataFrame(), set()
    df = pd.read_csv(raw_path)
    keys = set()
    needed = {"gene_set", "seed_size", "repeat", "candidate_pool", "scorer"}
    if needed.issubset(df.columns):
        keys = set(
            zip(
                df["gene_set"].astype(str),
                df["seed_size"].astype(int),
                df["repeat"].astype(int),
                df["candidate_pool"].astype(str),
                df["scorer"].astype(str),
            )
        )
    print(f"[resume] existing_rows={len(df):,} completed={len(keys):,}")
    return df, keys


def _write_outputs(raw_path: Path, summary_path: Path, existing: pd.DataFrame, rows: List[dict]) -> pd.DataFrame:
    new = pd.DataFrame(rows)
    if not existing.empty and not new.empty:
        all_rows = pd.concat([existing, new], ignore_index=True)
    elif not existing.empty:
        all_rows = existing.copy()
    else:
        all_rows = new
    all_rows.to_csv(raw_path, index=False)
    if not all_rows.empty:
        aggregate_prioritization_results(all_rows).to_csv(summary_path, index=False)
    return all_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate retrieval of annotation-depleted genes.")
    parser.add_argument("--output", default=str(paths.DISCOVERY_RESULTS))
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--scorers", default=DEFAULT_SCORERS)
    parser.add_argument("--candidate-pools", default="all_graph,discovery")
    parser.add_argument("--seed-sizes", default="5,10,20")
    parser.add_argument("--n-repeats", type=int, default=10)
    parser.add_argument("--base-seed", type=int, default=12345)
    parser.add_argument("--min-heldout", type=int, default=2)
    parser.add_argument("--max-gene-sets", type=int, default=None, help="Optional cap for smoke runs.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--flush-every", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = _pick_device(args.device)
    requested = _parse_csv(args.scorers)
    seed_sizes = tuple(int(s) for s in _parse_csv(args.seed_sizes))
    candidate_pools = _parse_csv(args.candidate_pools)
    split_plan = None

    data_path = paths.DISCOVERY_HOLDOUT / "graph.pt"
    checkpoint_path = paths.DISCOVERY_CHECKPOINT_DIR / "phase2.pt"
    split_path = paths.DISCOVERY_HOLDOUT / "gene_set_splits.csv"
    discovery_path = paths.DISCOVERY_HOLDOUT / "discovery_genes.csv"
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "l5_discovery_raw.csv"
    summary_path = output_dir / "l5_discovery_summary.csv"

    print(f"[load] data={data_path}")
    data = load_graph(data_path, device="cpu")
    discovery_idx = _load_discovery_indices(discovery_path, data)
    discovery_idx = np.unique(discovery_idx.astype(int))
    print(f"[load] discovery genes={len(discovery_idx):,}")

    split_df = pd.read_csv(split_path)
    if args.max_gene_sets is not None:
        split_df = split_df.head(args.max_gene_sets)
    print(f"[load] gene sets={len(split_df):,}")

    model = None
    include_gnn = any(s.startswith("gnn_") for s in requested)
    if include_gnn:
        print(f"[load] checkpoint={checkpoint_path}")
        model = load_model(checkpoint_path, device=device)

    scorers_all = build_scorers(
        model,
        data,
        include_random="random" in requested,
        include_gnn=include_gnn,
        device=device,
        verbose=True,
    )
    scorers = {name: scorer for name, scorer in scorers_all.items() if name in set(requested)}
    missing = [name for name in requested if name not in scorers]
    if missing:
        print(f"[warn] requested scorers unavailable: {missing}")
    print(f"[scorers] {list(scorers)}")

    existing, completed = _load_existing(raw_path, args.resume)
    rows: List[dict] = []
    n_genes = int(data["gene"].num_nodes)

    eval_universe: set[int] = set()
    source_universes: Dict[str, set[int]] = {}
    for _, split_row in split_df.iterrows():
        src = str(split_row.get("source", "unknown"))
        symbols = _split_symbols(split_row.get("seed_gene_symbols")) + _split_symbols(split_row.get("heldout_gene_symbols"))
        idx = genes_to_idx(symbols, data.gene_to_idx).numpy().astype(int)
        eval_universe.update(int(i) for i in idx.tolist())
        source_universes.setdefault(src, set()).update(int(i) for i in idx.tolist())
    eval_universe_idx = np.asarray(sorted(eval_universe), dtype=int)

    for set_i, row in split_df.iterrows():
        set_name = str(row["gene_set"])
        source = str(row.get("source", "unknown"))
        seed_pool = genes_to_idx(_split_symbols(row["seed_gene_symbols"]), data.gene_to_idx).numpy()
        heldout = genes_to_idx(_split_symbols(row["heldout_gene_symbols"]), data.gene_to_idx).numpy()
        if heldout.size < args.min_heldout:
            continue

        n_total_set = int(row.get("n_genes", len(seed_pool) + len(heldout)))
        if seed_sizes is None:
            assert split_plan is not None
            split_specs = plan_adaptive_splits(n_total_set, split_plan)
        else:
            split_specs = [SplitSpec(int(size), float("nan"), "legacy") for size in seed_sizes]

        source_universe_idx = np.asarray(sorted(source_universes.get(source, set())), dtype=int)
        pool_masks = {
            pool: _candidate_mask(
                n_genes,
                pool,
                discovery_idx,
                eval_universe_idx=eval_universe_idx,
                source_universe_idx=source_universe_idx,
            )
            for pool in candidate_pools
        }

        for spec in split_specs:
            seed_size = int(spec.seed_size)
            if seed_pool.size < seed_size:
                continue
            for repeat in range(args.n_repeats):
                rng = np.random.default_rng(_stable_seed(args.base_seed, set_name, seed_size, repeat))
                seeds = np.sort(rng.choice(seed_pool, size=seed_size, replace=False).astype(int))
                score_cache: Dict[str, np.ndarray] = {}

                for scorer_name, scorer in scorers.items():
                    for pool_name, cand_mask in pool_masks.items():
                        key = (set_name, int(seed_size), int(repeat), pool_name, scorer_name)
                        if key in completed:
                            continue
                        try:
                            if scorer_name not in score_cache:
                                if hasattr(scorer, "reseed"):
                                    scorer.reseed((set_name, int(seed_size), int(repeat)))
                                score_cache[scorer_name] = scorer.score(seeds)
                            metrics = _compute_metrics_in_pool(score_cache[scorer_name], seeds, heldout, cand_mask)
                        except Exception as exc:
                            print(f"  [warn] {set_name} seed={seed_size} rep={repeat} {scorer_name}/{pool_name}: {exc}")
                            metrics = {f"recall@{k}": float("nan") for k in METRIC_KS}
                            metrics.update({
                                "recall@top1pct": float("nan"),
                                "recall@top5pct": float("nan"),
                                "mrr": float("nan"),
                                "ndcg@100": float("nan"),
                                "auroc": float("nan"),
                                "enrichment@100": float("nan"),
                                "n_held_out": int(heldout.size),
                                "n_candidates": int(cand_mask.sum()),
                            })
                        rows.append(
                            {
                                "gene_set": set_name,
                                "source": source,
                                "n_genes": n_total_set,
                                "size_bin": _size_bin(n_total_set),
                                "n_seed_pool": int(seed_pool.size),
                                "n_discovery_heldout": int(heldout.size),
                                "seed_size": int(seed_size),
                                "seed_fraction": spec.seed_fraction,
                                "seed_fraction_label": spec.seed_fraction_label,
                                "repeat": int(repeat),
                                "candidate_pool": pool_name,
                                "scorer": scorer_name,
                                **metrics,
                            }
                        )
        if (set_i + 1) == 1 or (set_i + 1) % args.flush_every == 0 or (set_i + 1) == len(split_df):
            print(f"  [eval] {set_i + 1}/{len(split_df)} gene sets rows={len(rows):,}")
            _write_outputs(raw_path, summary_path, existing, rows)

    all_rows = _write_outputs(raw_path, summary_path, existing, rows)
    print(f"[save] raw={raw_path}")
    print(f"[save] summary={summary_path}")
    if not all_rows.empty:
        quick_cols = ["candidate_pool", "seed_fraction_label", "seed_size", "scorer"] if "seed_fraction_label" in all_rows.columns else ["candidate_pool", "seed_size", "scorer"]
        quick = all_rows.groupby(quick_cols)[["recall@100", "ndcg@100", "auroc"]].mean().reset_index()
        print(quick.to_string(index=False))
    print("[done]")


if __name__ == "__main__":
    main()
