"""Mask GO annotations for the annotation-recovery experiment: python -m experiments.make_go_holdout --seed 1.

For GO biological-process terms annotated to 20-500 genes (UniProtKB, non-IEA),
20% of the direct gene-term annotations are hidden, keeping at least ten
retained and five hidden genes per term. The hidden edges are removed from the
graph (both directions) and from a masked copy of the GAF used by Resnik/Lin.
Writes ``graph.pt``, ``masked.gaf``, ``term_splits.csv``, ``holdout_edges.csv``
and ``metadata.json`` to ``data/processed/go_holdout/seed<seed>``.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from genefacet import paths

GENE_TERM = ("gene", "related_to", "term")
TERM_GENE = ("term", "related_to", "gene")


@dataclass(frozen=True)
class GafRecord:
    """One non-comment GAF row plus its original text."""

    line_no: int
    raw: str
    fields: List[str]

    @property
    def db(self) -> str:
        return self.fields[0] if len(self.fields) > 0 else ""

    @property
    def gene_symbol(self) -> str:
        return self.fields[2] if len(self.fields) > 2 else ""

    @property
    def qualifier(self) -> str:
        return self.fields[3] if len(self.fields) > 3 else ""

    @property
    def go_id(self) -> str:
        return self.fields[4] if len(self.fields) > 4 else ""

    @property
    def evidence(self) -> str:
        return self.fields[6] if len(self.fields) > 6 else ""

    @property
    def aspect(self) -> str:
        return self.fields[8] if len(self.fields) > 8 else ""

    @property
    def date(self) -> str:
        return self.fields[13] if len(self.fields) > 13 else ""


def _parse_csv_set(raw: str) -> set[str]:
    return {token.strip() for token in raw.split(",") if token.strip()}


def _read_gaf(path: Path) -> Tuple[List[str], List[GafRecord]]:
    headers: List[str] = []
    records: List[GafRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            raw = line.rstrip("\n").rstrip("\r")
            if raw.startswith("!"):
                headers.append(raw)
                continue
            if not raw:
                continue
            records.append(GafRecord(line_no=line_no, raw=raw, fields=raw.split("\t")))
    return headers, records


def _record_edge(
    record: GafRecord,
    gene_to_idx: Dict[str, int],
    term_to_idx: Dict[str, int],
) -> Optional[Tuple[int, int]]:
    gene_idx = gene_to_idx.get(record.gene_symbol)
    term_idx = term_to_idx.get(record.go_id)
    if gene_idx is None or term_idx is None:
        return None
    return int(gene_idx), int(term_idx)


def _is_not_qualifier(qualifier: str) -> bool:
    return "NOT" in {token.strip() for token in qualifier.split("|") if token.strip()}


def _eligible_records(
    records: Sequence[GafRecord],
    *,
    gene_to_idx: Dict[str, int],
    term_to_idx: Dict[str, int],
    graph_edges: set[Tuple[int, int]],
    db: str,
    aspect: str,
    excluded_evidence: set[str],
) -> Dict[Tuple[int, int], List[GafRecord]]:
    edge_records: Dict[Tuple[int, int], List[GafRecord]] = {}
    for record in records:
        if len(record.fields) < 15:
            continue
        if db and record.db != db:
            continue
        if aspect and record.aspect != aspect:
            continue
        if record.evidence in excluded_evidence:
            continue
        if _is_not_qualifier(record.qualifier):
            continue
        edge = _record_edge(record, gene_to_idx, term_to_idx)
        if edge is None or edge not in graph_edges:
            continue
        edge_records.setdefault(edge, []).append(record)
    return edge_records


def _choose_holdouts(
    edge_records: Dict[Tuple[int, int], List[GafRecord]],
    *,
    idx_to_gene: Dict[int, str],
    idx_to_goid: Dict[int, str],
    seed: int,
    holdout_frac: float,
    min_train_genes: int,
    min_holdout_genes: int,
    min_term_gene_count: int,
    max_term_gene_count: int,
    max_terms: Optional[int],
) -> Tuple[set[Tuple[int, int]], List[dict]]:
    rng = np.random.default_rng(seed)

    term_to_genes: Dict[int, set[int]] = {}
    for gene_idx, term_idx in edge_records:
        term_to_genes.setdefault(term_idx, set()).add(gene_idx)

    candidate_terms: List[int] = []
    for term_idx, genes in term_to_genes.items():
        n_genes = len(genes)
        if min_term_gene_count <= n_genes <= max_term_gene_count:
            max_hold = n_genes - min_train_genes
            desired_hold = max(min_holdout_genes, int(round(n_genes * holdout_frac)))
            if max_hold >= min_holdout_genes and desired_hold > 0:
                candidate_terms.append(term_idx)

    candidate_terms = sorted(candidate_terms, key=lambda idx: idx_to_goid.get(idx, str(idx)))
    if max_terms is not None and len(candidate_terms) > max_terms:
        candidate_terms = sorted(rng.choice(candidate_terms, size=max_terms, replace=False).tolist())

    holdout_edges: set[Tuple[int, int]] = set()
    split_rows: List[dict] = []

    for term_idx in candidate_terms:
        genes = sorted(term_to_genes[term_idx])
        n_genes = len(genes)
        n_holdout = max(min_holdout_genes, int(round(n_genes * holdout_frac)))
        n_holdout = min(n_holdout, n_genes - min_train_genes)
        if n_holdout < min_holdout_genes:
            continue

        holdout_genes = sorted(rng.choice(genes, size=n_holdout, replace=False).tolist())
        holdout_gene_set = set(holdout_genes)
        train_genes = [gene_idx for gene_idx in genes if gene_idx not in holdout_gene_set]

        for gene_idx in holdout_genes:
            holdout_edges.add((gene_idx, term_idx))

        split_rows.append(
            {
                "go_id": idx_to_goid.get(term_idx, str(term_idx)),
                "term_idx": int(term_idx),
                "n_total_eligible": int(n_genes),
                "n_train": int(len(train_genes)),
                "n_holdout": int(len(holdout_genes)),
                "train_gene_symbols": ";".join(idx_to_gene[g] for g in train_genes),
                "holdout_gene_symbols": ";".join(idx_to_gene[g] for g in holdout_genes),
            }
        )

    return holdout_edges, split_rows


def _edge_set(edge_index: torch.Tensor) -> set[Tuple[int, int]]:
    return set(zip(edge_index[0].tolist(), edge_index[1].tolist()))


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


def _mask_graph_edges(data, holdout_edges: set[Tuple[int, int]]) -> Dict[str, int]:
    if GENE_TERM not in data.edge_types:
        raise KeyError(f"Missing required edge type: {GENE_TERM}")

    gterm_ei = data[GENE_TERM].edge_index
    keep_forward = torch.tensor(
        [(int(g), int(t)) not in holdout_edges for g, t in zip(gterm_ei[0], gterm_ei[1])],
        dtype=torch.bool,
    )
    removed_forward = _filter_edge_store(data, GENE_TERM, keep_forward)

    removed_reverse = 0
    if TERM_GENE in data.edge_types:
        tgene_ei = data[TERM_GENE].edge_index
        keep_reverse = torch.tensor(
            [(int(g), int(t)) not in holdout_edges for t, g in zip(tgene_ei[0], tgene_ei[1])],
            dtype=torch.bool,
        )
        removed_reverse = _filter_edge_store(data, TERM_GENE, keep_reverse)

    return {
        "removed_gene_term_edges": int(removed_forward),
        "removed_term_gene_edges": int(removed_reverse),
    }


def _write_masked_gaf(
    path: Path,
    headers: Sequence[str],
    records: Sequence[GafRecord],
    *,
    holdout_edges: set[Tuple[int, int]],
    gene_to_idx: Dict[str, int],
    term_to_idx: Dict[str, int],
) -> int:
    kept = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for header in headers:
            handle.write(header + "\n")
        for record in records:
            edge = _record_edge(record, gene_to_idx, term_to_idx)
            if edge is not None and edge in holdout_edges:
                continue
            handle.write(record.raw + "\n")
            kept += 1
    return kept


def _write_csv(path: Path, rows: Iterable[dict], fieldnames: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a masked GO annotation holdout graph.")
    parser.add_argument("--graph", default=str(paths.GRAPH))
    parser.add_argument("--gaf", default=str(paths.GOA_GAF))
    parser.add_argument("--output-dir", default=None, help="Default: data/processed/go_holdout/seed<seed>.")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--holdout-frac", type=float, default=0.20)
    parser.add_argument("--min-train-genes", type=int, default=10)
    parser.add_argument("--min-holdout-genes", type=int, default=5)
    parser.add_argument("--min-term-gene-count", type=int, default=20)
    parser.add_argument("--max-term-gene-count", type=int, default=500)
    parser.add_argument("--max-terms", type=int, default=None, help="Optional cap for smoke runs.")
    parser.add_argument("--db", default="UniProtKB")
    parser.add_argument("--aspect", default="P", help="GAF aspect; P is biological process.")
    parser.add_argument("--exclude-evidence", default="IEA")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    graph_path = Path(args.graph)
    gaf_path = Path(args.gaf)

    out_dir = Path(args.output_dir) if args.output_dir else paths.GO_HOLDOUT / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    masked_graph_path = out_dir / "graph.pt"
    masked_gaf_path = out_dir / "masked.gaf"
    split_path = out_dir / "term_splits.csv"
    heldout_path = out_dir / "holdout_edges.csv"
    metadata_path = out_dir / "metadata.json"

    print(f"[load] graph={graph_path}")
    data = torch.load(graph_path, map_location="cpu", weights_only=False)
    gene_to_idx = {str(k): int(v) for k, v in data.gene_to_idx.items()}
    idx_to_gene = {v: k for k, v in gene_to_idx.items()}
    term_to_idx = {str(k): int(v) for k, v in data.name_to_idx.items()}
    idx_to_goid = {v: k for k, v in term_to_idx.items()}
    graph_edges = _edge_set(data[GENE_TERM].edge_index)

    print(f"[load] gaf={gaf_path}")
    headers, records = _read_gaf(gaf_path)
    excluded_evidence = _parse_csv_set(args.exclude_evidence)
    edge_records = _eligible_records(
        records,
        gene_to_idx=gene_to_idx,
        term_to_idx=term_to_idx,
        graph_edges=graph_edges,
        db=args.db,
        aspect=args.aspect,
        excluded_evidence=excluded_evidence,
    )
    print(f"[eligible] unique_gene_term_edges={len(edge_records):,}")

    holdout_edges, split_rows = _choose_holdouts(
        edge_records,
        idx_to_gene=idx_to_gene,
        idx_to_goid=idx_to_goid,
        seed=args.seed,
        holdout_frac=args.holdout_frac,
        min_train_genes=args.min_train_genes,
        min_holdout_genes=args.min_holdout_genes,
        min_term_gene_count=args.min_term_gene_count,
        max_term_gene_count=args.max_term_gene_count,
        max_terms=args.max_terms,
    )
    if not holdout_edges:
        raise RuntimeError("No held-out edges selected; relax term/count filters.")

    removal_counts = _mask_graph_edges(data, holdout_edges)
    masked_rows_kept = _write_masked_gaf(
        masked_gaf_path,
        headers,
        records,
        holdout_edges=holdout_edges,
        gene_to_idx=gene_to_idx,
        term_to_idx=term_to_idx,
    )

    torch.save(data, masked_graph_path)

    _write_csv(
        split_path,
        split_rows,
        [
            "go_id",
            "term_idx",
            "n_total_eligible",
            "n_train",
            "n_holdout",
            "train_gene_symbols",
            "holdout_gene_symbols",
        ],
    )

    heldout_rows = [
        {
            "go_id": idx_to_goid.get(term_idx, str(term_idx)),
            "term_idx": int(term_idx),
            "gene_symbol": idx_to_gene[gene_idx],
            "gene_idx": int(gene_idx),
        }
        for gene_idx, term_idx in sorted(holdout_edges, key=lambda x: (idx_to_goid.get(x[1], str(x[1])), idx_to_gene[x[0]]))
    ]
    _write_csv(heldout_path, heldout_rows, ["go_id", "term_idx", "gene_symbol", "gene_idx"])

    metadata = {
        "args": vars(args),
        "graph": paths.rel(graph_path),
        "gaf": paths.rel(gaf_path),
        "masked_graph": paths.rel(masked_graph_path),
        "masked_gaf": paths.rel(masked_gaf_path),
        "term_splits": paths.rel(split_path),
        "holdout_edges": paths.rel(heldout_path),
        "n_gaf_headers": len(headers),
        "n_gaf_records": len(records),
        "n_masked_gaf_records": int(masked_rows_kept),
        "n_selected_terms": len(split_rows),
        "n_holdout_pairs": len(holdout_edges),
        **removal_counts,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"[save] masked_graph={masked_graph_path}")
    print(f"[save] masked_gaf={masked_gaf_path}")
    print(f"[save] term_splits={split_path}")
    print(f"[save] holdout_edges={heldout_path}")
    print(f"[save] metadata={metadata_path}")
    print(
        "[done] "
        f"terms={len(split_rows):,} holdout_pairs={len(holdout_edges):,} "
        f"removed_forward={removal_counts['removed_gene_term_edges']:,} "
        f"removed_reverse={removal_counts['removed_term_gene_edges']:,}"
    )


if __name__ == "__main__":
    main()
