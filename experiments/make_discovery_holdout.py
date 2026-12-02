"""Annotation-depletion graph: python -m experiments.make_discovery_holdout.

From 60 HPO phenotypes and the Genomics England panels, 25% of each set's genes
are held out, preferring weakly annotated genes; all direct GO annotations of
the 2,100 held-out genes are removed from the graph and from a masked GAF,
while seed genes keep theirs. Defaults are the settings used in the paper.
Writes ``graph.pt``, ``masked.gaf``, ``gene_set_splits.csv``,
``discovery_genes.csv`` and ``metadata.json`` to ``data/processed/discovery_holdout``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch

from genefacet import paths
from genefacet.evaluation.gene_sets import catalog_to_gene_sets, load_catalog
from genefacet.evaluation.hpo_evaluation import load_hpo_phenotypes, select_diverse_phenotypes
from genefacet.evaluation.utils import load_panels


GENE_TERM = ("gene", "related_to", "term")
TERM_GENE = ("term", "related_to", "gene")


def _parse_sources(raw: str) -> set[str]:
    return {token.strip() for token in raw.split(",") if token.strip()}


def _max_genes_enabled(args: argparse.Namespace) -> bool:
    return args.max_genes is not None and args.max_genes > 0


def _within_size_limit(n_genes: int, args: argparse.Namespace) -> bool:
    return not _max_genes_enabled(args) or n_genes <= args.max_genes


def _write_csv(path: Path, rows: Iterable[dict], fieldnames: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _load_gene_sets(args: argparse.Namespace, gene_to_idx: Dict[str, int]) -> List[dict]:
    rows: List[dict] = []

    if args.gene_set_catalog:
        catalog = load_catalog(Path(args.gene_set_catalog), max_gene_sets=args.max_gene_sets)
        gene_sets, metadata = catalog_to_gene_sets(catalog)
        for set_id, symbols in gene_sets.items():
            genes = sorted({s for s in symbols if s in gene_to_idx})
            if genes and _within_size_limit(len(genes), args):
                rows.append(
                    {
                        "gene_set": set_id,
                        "source": str(metadata.get(set_id, {}).get("source", "unknown")),
                        "genes": genes,
                    }
                )
        return rows

    sources = _parse_sources(args.sources)

    if "panels" in sources:
        panel_dir = Path(args.panels)
        for name, symbols in load_panels(panel_dir).items():
            genes = sorted({s for s in symbols if s in gene_to_idx})
            if genes and _within_size_limit(len(genes), args):
                rows.append({"gene_set": name, "source": "panels", "genes": genes})

    if "hpo" in sources:
        hpo_path = Path(args.hpo)
        phenotypes = load_hpo_phenotypes(str(hpo_path), gene_to_idx, min_genes=args.hpo_min_genes)
        if _max_genes_enabled(args):
            phenotypes = {
                hpo_id: item
                for hpo_id, item in phenotypes.items()
                if len(item[1]) <= args.max_genes
            }
        selected = select_diverse_phenotypes(phenotypes, n=args.hpo_n, seed=args.hpo_seed)
        for hpo_id, (hpo_name, symbols) in selected.items():
            genes = sorted({s for s in symbols if s in gene_to_idx})
            if genes and _within_size_limit(len(genes), args):
                rows.append({"gene_set": f"hpo::{hpo_id}::{hpo_name}", "source": "hpo", "genes": genes})

    return rows


def _annotation_counts(data) -> np.ndarray:
    edge = data[GENE_TERM].edge_index
    return torch.bincount(edge[0], minlength=data["gene"].num_nodes).cpu().numpy().astype(int)


def _sample_holdouts_for_set(
    gene_indices: List[int],
    ann_count: np.ndarray,
    rng: np.random.Generator,
    *,
    holdout_frac: float,
    min_heldout: int,
    min_seeds: int,
    low_ann_fraction: float,
    strategy: str,
) -> List[int]:
    n_genes = len(gene_indices)
    if n_genes < min_seeds + min_heldout:
        return []

    n_holdout = max(min_heldout, int(round(n_genes * holdout_frac)))
    n_holdout = min(n_holdout, n_genes - min_seeds)
    if n_holdout < min_heldout:
        return []

    genes = list(gene_indices)
    if strategy == "random":
        return sorted(rng.choice(genes, size=n_holdout, replace=False).tolist())

    if strategy == "stratified":
        order = sorted(genes, key=lambda g: (ann_count[g], g))
        bins = np.array_split(order, min(3, len(order)))
        selected: List[int] = []
        for bin_genes in bins:
            if len(selected) >= n_holdout:
                break
            quota = max(1, int(round(n_holdout * len(bin_genes) / n_genes)))
            quota = min(quota, len(bin_genes), n_holdout - len(selected))
            if quota > 0:
                selected.extend(rng.choice(bin_genes.tolist(), size=quota, replace=False).tolist())
        remaining = [g for g in genes if g not in set(selected)]
        if len(selected) < n_holdout:
            selected.extend(rng.choice(remaining, size=n_holdout - len(selected), replace=False).tolist())
        return sorted(selected)

    if strategy != "low_enriched":
        raise ValueError(f"Unknown split strategy: {strategy!r}")

    order = sorted(genes, key=lambda g: (ann_count[g], g))
    low_cut = max(1, len(order) // 2)
    low_pool = order[:low_cut]
    n_low = min(len(low_pool), int(round(n_holdout * low_ann_fraction)))
    selected: List[int] = []
    if n_low > 0:
        selected.extend(rng.choice(low_pool, size=n_low, replace=False).tolist())
    selected_set = set(selected)
    remaining = [g for g in genes if g not in selected_set]
    if len(selected) < n_holdout:
        selected.extend(rng.choice(remaining, size=n_holdout - len(selected), replace=False).tolist())
    return sorted(selected)


def _build_splits(gene_sets: List[dict], gene_to_idx: Dict[str, int], idx_to_gene: Dict[int, str], ann_count: np.ndarray, args: argparse.Namespace) -> Tuple[List[dict], set[int]]:
    rng = np.random.default_rng(args.seed)
    set_gene_indices: Dict[str, set[int]] = {}
    initial_holdouts: Dict[str, set[int]] = {}
    source_by_set: Dict[str, str] = {}

    for item in gene_sets:
        name = item["gene_set"]
        source_by_set[name] = item["source"]
        gene_indices = sorted({gene_to_idx[g] for g in item["genes"] if g in gene_to_idx})
        set_gene_indices[name] = set(gene_indices)
        held = _sample_holdouts_for_set(
            gene_indices,
            ann_count,
            rng,
            holdout_frac=args.holdout_frac,
            min_heldout=args.min_heldout,
            min_seeds=args.min_seeds,
            low_ann_fraction=args.low_ann_fraction,
            strategy=args.split_strategy,
        )
        initial_holdouts[name] = set(held)

    global_initial = set().union(*initial_holdouts.values()) if initial_holdouts else set()

    first_pass: List[dict] = []
    for name, genes in set_gene_indices.items():
        held = genes & global_initial
        seeds = genes - held
        if len(held) >= args.min_heldout and len(seeds) >= args.min_seeds:
            first_pass.append({"gene_set": name, "source": source_by_set[name], "seeds": seeds, "held": held, "all": genes})

    final_global = set().union(*(row["held"] for row in first_pass)) if first_pass else set()
    rows: List[dict] = []
    for row in first_pass:
        genes = row["all"]
        held = sorted(genes & final_global)
        seeds = sorted(genes - final_global)
        if len(held) < args.min_heldout or len(seeds) < args.min_seeds:
            continue
        held_counts = ann_count[np.asarray(held, dtype=int)] if held else np.asarray([], dtype=int)
        seed_counts = ann_count[np.asarray(seeds, dtype=int)] if seeds else np.asarray([], dtype=int)
        rows.append(
            {
                "gene_set": row["gene_set"],
                "source": row["source"],
                "n_genes": len(genes),
                "n_seed_pool": len(seeds),
                "n_heldout": len(held),
                "seed_gene_symbols": ";".join(idx_to_gene[g] for g in seeds),
                "heldout_gene_symbols": ";".join(idx_to_gene[g] for g in held),
                "heldout_ann_mean": float(held_counts.mean()) if held_counts.size else float("nan"),
                "heldout_ann_median": float(np.median(held_counts)) if held_counts.size else float("nan"),
                "seed_ann_mean": float(seed_counts.mean()) if seed_counts.size else float("nan"),
            }
        )

    final_global = set()
    for row in rows:
        for symbol in row["heldout_gene_symbols"].split(";"):
            if symbol:
                final_global.add(gene_to_idx[symbol])
    return rows, final_global


def _filter_edge_store(data, edge_type: Tuple[str, str, str], keep_mask: torch.Tensor) -> int:
    store = data[edge_type]
    original = int(store.edge_index.size(1))
    for key in list(store.keys()):
        value = store[key]
        if key == "edge_index":
            store[key] = value[:, keep_mask]
        elif torch.is_tensor(value) and value.size(0) == original:
            store[key] = value[keep_mask]
    return original - int(store.edge_index.size(1))


def _mask_graph(data, discovery_gene_idx: set[int]) -> Dict[str, int]:
    if GENE_TERM not in data.edge_types:
        raise KeyError(f"Missing edge type: {GENE_TERM}")

    gterm_ei = data[GENE_TERM].edge_index
    keep_forward = torch.tensor([int(g) not in discovery_gene_idx for g in gterm_ei[0]], dtype=torch.bool)
    removed_forward = _filter_edge_store(data, GENE_TERM, keep_forward)

    removed_reverse = 0
    if TERM_GENE in data.edge_types:
        tgene_ei = data[TERM_GENE].edge_index
        keep_reverse = torch.tensor([int(g) not in discovery_gene_idx for g in tgene_ei[1]], dtype=torch.bool)
        removed_reverse = _filter_edge_store(data, TERM_GENE, keep_reverse)

    return {"removed_gene_term_edges": int(removed_forward), "removed_term_gene_edges": int(removed_reverse)}


def _write_masked_gaf(src: Path, dst: Path, discovery_symbols: set[str]) -> Dict[str, int]:
    kept = 0
    removed = 0
    headers = 0
    with src.open("r", encoding="utf-8") as inp, dst.open("w", encoding="utf-8", newline="\n") as out:
        for line in inp:
            raw = line.rstrip("\n").rstrip("\r")
            if raw.startswith("!"):
                headers += 1
                out.write(raw + "\n")
                continue
            if not raw:
                continue
            fields = raw.split("\t")
            if len(fields) > 2 and fields[2] in discovery_symbols:
                removed += 1
                continue
            out.write(raw + "\n")
            kept += 1
    return {"gaf_headers": headers, "gaf_records_kept": kept, "gaf_records_removed": removed}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a disease/HPO discovery holdout graph.")
    parser.add_argument("--graph", default=str(paths.GRAPH))
    parser.add_argument("--gaf", default=str(paths.GOA_GAF))
    parser.add_argument("--panels", default=str(paths.PANELS_DIR))
    parser.add_argument("--hpo", default=str(paths.HPO_GENES))
    parser.add_argument("--sources", default="panels,hpo")
    parser.add_argument("--gene-set-catalog", default=None, help="Normalized L5 catalog directory; overrides --sources.")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hpo-n", type=int, default=60)
    parser.add_argument("--hpo-min-genes", type=int, default=10)
    parser.add_argument("--max-genes", type=int, default=250, help="Exclude broad gene sets above this size; use 0 to disable.")
    parser.add_argument("--hpo-seed", type=int, default=42)
    parser.add_argument("--holdout-frac", type=float, default=0.25)
    parser.add_argument("--min-heldout", type=int, default=3)
    parser.add_argument("--min-seeds", type=int, default=10)
    parser.add_argument("--split-strategy", choices=["low_enriched", "stratified", "random"], default="low_enriched")
    parser.add_argument("--low-ann-fraction", type=float, default=0.6)
    parser.add_argument("--max-gene-sets", type=int, default=None, help="Optional smoke-test cap after loading sources.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    graph_path = Path(args.graph)
    gaf_path = Path(args.gaf)
    out_dir = Path(args.output_dir) if args.output_dir else paths.DISCOVERY_HOLDOUT
    out_dir.mkdir(parents=True, exist_ok=True)

    masked_graph_path = out_dir / "graph.pt"
    masked_gaf_path = out_dir / "masked.gaf"
    split_path = out_dir / "gene_set_splits.csv"
    discovery_path = out_dir / "discovery_genes.csv"
    metadata_path = out_dir / "metadata.json"

    print(f"[load] graph={graph_path}")
    data = torch.load(graph_path, map_location="cpu", weights_only=False)
    gene_to_idx = {str(k): int(v) for k, v in data.gene_to_idx.items()}
    idx_to_gene = {v: k for k, v in gene_to_idx.items()}
    ann_count = _annotation_counts(data)

    gene_sets = _load_gene_sets(args, gene_to_idx)
    if args.max_gene_sets is not None:
        gene_sets = gene_sets[: args.max_gene_sets]
    print(f"[gene_sets] loaded={len(gene_sets):,}")

    split_rows, discovery_idx = _build_splits(gene_sets, gene_to_idx, idx_to_gene, ann_count, args)
    if not split_rows or not discovery_idx:
        raise RuntimeError("No valid discovery splits selected; relax min counts or holdout fraction.")

    discovery_symbols = {idx_to_gene[i] for i in discovery_idx}
    removal_counts = _mask_graph(data, discovery_idx)
    gaf_counts = _write_masked_gaf(gaf_path, masked_gaf_path, discovery_symbols)
    torch.save(data, masked_graph_path)

    _write_csv(
        split_path,
        split_rows,
        [
            "gene_set", "source", "n_genes", "n_seed_pool", "n_heldout",
            "seed_gene_symbols", "heldout_gene_symbols",
            "heldout_ann_mean", "heldout_ann_median", "seed_ann_mean",
        ],
    )

    membership: Dict[int, List[str]] = {i: [] for i in discovery_idx}
    for row in split_rows:
        for symbol in row["heldout_gene_symbols"].split(";"):
            if symbol:
                membership[gene_to_idx[symbol]].append(row["gene_set"])
    discovery_rows = [
        {
            "gene_symbol": idx_to_gene[i],
            "gene_idx": int(i),
            "original_go_annotation_count": int(ann_count[i]),
            "n_gene_sets": len(membership.get(i, [])),
            "gene_sets": ";".join(sorted(membership.get(i, []))),
        }
        for i in sorted(discovery_idx, key=lambda x: idx_to_gene[x])
    ]
    _write_csv(discovery_path, discovery_rows, ["gene_symbol", "gene_idx", "original_go_annotation_count", "n_gene_sets", "gene_sets"])

    metadata = {
        "args": vars(args),
        "graph": paths.rel(graph_path),
        "gaf": paths.rel(gaf_path),
        "masked_graph": paths.rel(masked_graph_path),
        "masked_gaf": paths.rel(masked_gaf_path),
        "gene_set_splits": paths.rel(split_path),
        "discovery_genes": paths.rel(discovery_path),
        "n_gene_sets_loaded": len(gene_sets),
        "n_gene_sets_eval": len(split_rows),
        "n_discovery_genes": len(discovery_idx),
        **removal_counts,
        **gaf_counts,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"[save] masked_graph={masked_graph_path}")
    print(f"[save] masked_gaf={masked_gaf_path}")
    print(f"[save] splits={split_path}")
    print(f"[save] discovery_genes={discovery_path}")
    print(f"[save] metadata={metadata_path}")
    print(
        "[done] "
        f"gene_sets={len(split_rows):,} discovery_genes={len(discovery_idx):,} "
        f"removed_edges={removal_counts['removed_gene_term_edges']:,} "
        f"removed_gaf={gaf_counts['gaf_records_removed']:,}"
    )


if __name__ == "__main__":
    main()
