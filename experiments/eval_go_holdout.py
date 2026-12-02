"""Annotation recovery on a masked GO graph: python -m experiments.eval_go_holdout --seed 1.

For each masked GO term the retained annotated genes are the seeds and the
hidden genes are the targets. Scorers:

* ``gnn_ctx_target_term``  GeneFacet with the target term as the only context token;
* ``gnn_global_seed``      the global backbone (same checkpoint), seed centroid;
* ``resnik`` / ``lin``     best match between the target term and a candidate's
                           remaining BP annotations in the masked GAF;
* external embeddings learned without GO (scGPT, Geneformer, Gene2Vec, ESM-2), seed centroid;
* ``random``.

Reads ``data/processed/go_holdout/seed<seed>`` and the checkpoint retrained on
that graph; writes ``results/go_holdout/seed<seed>``.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import Tensor

from genefacet import paths
from genefacet.evaluation.prioritization import _compute_metrics, build_scorers
from genefacet.evaluation.utils import contextual_from_precomputed, genes_to_idx, load_graph, load_model


METRIC_COLS = ["recall@10", "recall@50", "recall@100", "recall@500", "mrr", "ndcg@100", "auroc"]
EXTERNAL_SCORERS = {"scgpt_token", "geneformer_token", "gene2vec", "esm2"}
DEFAULT_SCORERS = "random,gnn_global_seed,gnn_ctx_target_term,resnik,lin,scgpt_token,geneformer_token,gene2vec,esm2"


class SemanticTermScorer(Protocol):
    def score_term(self, term_idx: int) -> np.ndarray:
        ...


def _pick_device(raw: str) -> str:
    if raw == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return raw


def _parse_scorers(raw: str) -> List[str]:
    scorers = [token.strip() for token in raw.split(",") if token.strip()]
    allowed = {"random", "gnn_global_seed", "gnn_ctx_target_term", "resnik", "lin"} | EXTERNAL_SCORERS
    unknown = sorted(set(scorers) - allowed)
    if unknown:
        raise ValueError(f"Unknown scorer(s): {unknown}. Allowed: {sorted(allowed)}")
    return scorers


def _parse_csv_set(raw: str) -> set[str]:
    return {token.strip() for token in raw.split(",") if token.strip()}


def _split_symbols(raw: object) -> List[str]:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return []
    text = str(raw).strip()
    if not text:
        return []
    return [token for token in text.split(";") if token]


def _stable_seed(*parts: object) -> int:
    payload = "::".join(str(part) for part in parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="little") & 0xFFFFFFFF


def _seed_centroid_scores(emb_norm: Tensor, seed_idx: np.ndarray) -> np.ndarray:
    if seed_idx.size == 0:
        return np.full(emb_norm.size(0), np.nan, dtype=np.float32)
    seed_t = torch.from_numpy(seed_idx).long().to(emb_norm.device)
    centroid = emb_norm[seed_t].mean(dim=0, keepdim=True)
    centroid = F.normalize(centroid, dim=-1)
    return (emb_norm @ centroid.t()).squeeze(-1).detach().cpu().numpy()


@torch.no_grad()
def _target_term_context_scores(
    *,
    model,
    h_dict: Dict[str, Tensor],
    term_idx: int,
    seed_idx: np.ndarray,
    device: str,
) -> np.ndarray:
    if seed_idx.size == 0:
        return np.full(h_dict["gene"].size(0), np.nan, dtype=np.float32)

    empty_tissues = torch.empty(0, dtype=torch.long, device=device)
    term_t = torch.tensor([int(term_idx)], dtype=torch.long, device=device)
    h_ctx = contextual_from_precomputed(
        model,
        h_dict,
        empty_tissues,
        term_t,
        gene_idx=None,
        celltypes=None,
    )
    h_ctx = F.normalize(h_ctx, dim=-1)
    seed_t = torch.from_numpy(seed_idx).long().to(device)
    centroid = F.normalize(h_ctx[seed_t].mean(dim=0, keepdim=True), dim=-1)
    return (h_ctx @ centroid.t()).squeeze(-1).detach().cpu().numpy()


def _random_scores(n_genes: int, go_id: str) -> np.ndarray:
    rng = np.random.default_rng(_stable_seed("go_holdout_random", go_id))
    return rng.random(n_genes).astype(np.float32)


def _load_splits(path: Path, max_terms: Optional[int]) -> pd.DataFrame:
    splits = pd.read_csv(path)
    required = {"go_id", "term_idx", "train_gene_symbols", "holdout_gene_symbols"}
    missing = required - set(splits.columns)
    if missing:
        raise ValueError(f"{path} missing required columns: {sorted(missing)}")
    if max_terms is not None:
        splits = splits.head(max_terms)
    return splits


def _is_not_qualifier(qualifier: str) -> bool:
    return "NOT" in {token.strip() for token in qualifier.split("|") if token.strip()}


class TargetTermSemanticScorer:
    """Fast target-term Resnik/Lin scorer for annotation completion."""

    def __init__(
        self,
        *,
        name: str,
        method: str,
        data,
        masked_gaf_path: Path,
        counter,
        db: str,
        aspect: str,
        excluded_evidence: set[str],
    ) -> None:
        self.name = name
        self.method = method
        self.counter = counter
        self.n_genes = int(data["gene"].num_nodes)
        self.idx_to_goid = {int(v): str(k) for k, v in data.name_to_idx.items()}
        self._term_sim_cache: Dict[str, np.ndarray] = {}

        gene_to_idx = {str(k): int(v) for k, v in data.gene_to_idx.items()}
        valid_terms = {str(k) for k in data.name_to_idx}

        ann_genes: List[int] = []
        ann_terms: List[str] = []
        unique_terms: set[str] = set()
        with masked_gaf_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line or line.startswith("!"):
                    continue
                fields = line.rstrip("\n").rstrip("\r").split("\t")
                if len(fields) < 15:
                    continue
                if db and fields[0] != db:
                    continue
                if aspect and fields[8] != aspect:
                    continue
                if fields[6] in excluded_evidence:
                    continue
                if _is_not_qualifier(fields[3]):
                    continue
                gene_idx = gene_to_idx.get(fields[2])
                go_id = fields[4]
                if gene_idx is None or go_id not in valid_terms:
                    continue
                ann_genes.append(gene_idx)
                ann_terms.append(go_id)
                unique_terms.add(go_id)

        self.unique_terms = sorted(unique_terms)
        term_to_code = {term: i for i, term in enumerate(self.unique_terms)}
        self.ann_gene_idx = np.asarray(ann_genes, dtype=np.int64)
        self.ann_term_code = np.asarray([term_to_code[t] for t in ann_terms], dtype=np.int64)
        print(
            f"  [semantic-target] {name}: genes_with_annotations="
            f"{len(set(ann_genes)):,} unique_terms={len(self.unique_terms):,} "
            f"annotations={len(ann_genes):,}"
        )

    def _term_similarities(self, target_go_id: str) -> np.ndarray:
        cached = self._term_sim_cache.get(target_go_id)
        if cached is not None:
            return cached

        import go3

        if not self.unique_terms:
            sims = np.asarray([], dtype=np.float32)
        else:
            targets = [target_go_id] * len(self.unique_terms)
            try:
                sims = np.asarray(
                    go3.batch_similarity(targets, self.unique_terms, self.method, self.counter),
                    dtype=np.float32,
                )
            except Exception as exc:
                print(f"  [warn] semantic target={target_go_id} method={self.method}: {exc}")
                sims = np.full(len(self.unique_terms), np.nan, dtype=np.float32)
        self._term_sim_cache[target_go_id] = sims
        return sims

    def score_term(self, term_idx: int) -> np.ndarray:
        target_go_id = self.idx_to_goid.get(int(term_idx))
        if target_go_id is None:
            return np.full(self.n_genes, np.nan, dtype=np.float32)

        term_sims = self._term_similarities(target_go_id)
        scores = np.full(self.n_genes, -np.inf, dtype=np.float32)
        if term_sims.size == 0 or self.ann_gene_idx.size == 0:
            return scores

        ann_scores = term_sims[self.ann_term_code]
        finite = np.isfinite(ann_scores)
        if finite.any():
            np.maximum.at(scores, self.ann_gene_idx[finite], ann_scores[finite])
        return scores


def _build_semantic_scorers(
    *,
    obo_path: Path,
    masked_gaf_path: Path,
    data,
    requested: Sequence[str],
    semantic_db: str,
    semantic_aspect: str,
    semantic_excluded_evidence: set[str],
) -> Dict[str, object]:
    semantic_requested = [name for name in requested if name in {"resnik", "lin"}]
    if not semantic_requested:
        return {}

    from genefacet.evaluation.references import GO3Similarity

    print(f"[load] go3 obo={obo_path} gaf={masked_gaf_path}")
    go3_sim = GO3Similarity(str(obo_path), str(masked_gaf_path))

    return {
        name: TargetTermSemanticScorer(
            name=name,
            method=name,
            data=data,
            masked_gaf_path=masked_gaf_path,
            counter=go3_sim.counter,
            db=semantic_db,
            aspect=semantic_aspect,
            excluded_evidence=semantic_excluded_evidence,
        )
        for name in semantic_requested
    }


def _summarize(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame()

    rows: List[dict] = []
    for scorer, sub in raw.groupby("scorer"):
        row = {
            "scorer": scorer,
            "n_terms_eval": int(sub["auroc"].notna().sum()),
            "n_holdout_mean": float(sub["n_holdout"].mean()),
            "n_train_mean": float(sub["n_train"].mean()),
        }
        for metric in METRIC_COLS:
            vals = sub[metric].to_numpy(dtype=float)
            finite = np.isfinite(vals)
            row[f"{metric}_mean"] = float(np.nanmean(vals)) if finite.any() else float("nan")
            row[f"{metric}_std"] = float(np.nanstd(vals, ddof=1)) if finite.sum() > 1 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows).sort_values("scorer")


def _metric_nan_row() -> Dict[str, float]:
    return {
        "recall@10": float("nan"),
        "recall@50": float("nan"),
        "recall@100": float("nan"),
        "recall@500": float("nan"),
        "mrr": float("nan"),
        "ndcg@100": float("nan"),
        "auroc": float("nan"),
        "n_held_out": float("nan"),
    }


def _run_term(
    *,
    row: pd.Series,
    data,
    requested_scorers: Sequence[str],
    h_gene_norm: Optional[Tensor],
    model,
    h_dict: Optional[Dict[str, Tensor]],
    semantic_scorers: Dict[str, object],
    device: str,
    embedding_scorers: Optional[Dict[str, object]] = None,
) -> List[dict]:
    go_id = str(row["go_id"])
    term_idx = int(row["term_idx"])
    seed_symbols = _split_symbols(row["train_gene_symbols"])
    held_symbols = _split_symbols(row["holdout_gene_symbols"])
    seed_idx = genes_to_idx(seed_symbols, data.gene_to_idx).numpy()
    held_idx = genes_to_idx(held_symbols, data.gene_to_idx).numpy()

    base = {
        "go_id": go_id,
        "term_idx": term_idx,
        "n_train": int(seed_idx.size),
        "n_holdout": int(held_idx.size),
    }
    if seed_idx.size == 0 or held_idx.size == 0:
        return [{**base, "scorer": scorer, **_metric_nan_row()} for scorer in requested_scorers]

    rows: List[dict] = []
    n_genes = int(data["gene"].num_nodes)

    for scorer in requested_scorers:
        try:
            if scorer == "random":
                scores = _random_scores(n_genes, go_id)
            elif scorer == "gnn_global_seed":
                if h_gene_norm is None:
                    raise RuntimeError("GNN embeddings were not computed")
                scores = _seed_centroid_scores(h_gene_norm, seed_idx)
            elif scorer == "gnn_ctx_target_term":
                if model is None or h_dict is None:
                    raise RuntimeError("GNN model/embeddings were not computed")
                scores = _target_term_context_scores(
                    model=model,
                    h_dict=h_dict,
                    term_idx=term_idx,
                    seed_idx=seed_idx,
                    device=device,
                )
            elif embedding_scorers and scorer in embedding_scorers:
                scores = embedding_scorers[scorer].score(seed_idx)
            elif scorer in semantic_scorers:
                semantic = semantic_scorers[scorer]
                if hasattr(semantic, "score_term"):
                    scores = semantic.score_term(term_idx)
                else:
                    scores = semantic.score(seed_idx)
            else:
                scores = np.full(n_genes, np.nan, dtype=np.float32)
            metrics = _compute_metrics(scores, seed_idx, held_idx)
        except Exception as exc:
            print(f"  [warn] {go_id} scorer={scorer}: {exc}")
            metrics = _metric_nan_row()

        rows.append({**base, "scorer": scorer, **metrics})

    return rows


def _write_outputs(path_raw: Path, path_summary: Path, existing: pd.DataFrame, rows: List[dict]) -> pd.DataFrame:
    raw_new = pd.DataFrame(rows)
    if not existing.empty and not raw_new.empty:
        raw_all = pd.concat([existing, raw_new], ignore_index=True)
    elif not existing.empty:
        raw_all = existing.copy()
    else:
        raw_all = raw_new
    raw_all.to_csv(path_raw, index=False)
    _summarize(raw_all).to_csv(path_summary, index=False)
    return raw_all


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate annotation recovery on a masked GO graph.")
    parser.add_argument("--seed", type=int, required=True, help="GO mask seed (1-3).")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--scorers", default=DEFAULT_SCORERS)
    parser.add_argument("--skip-semantic", action="store_true")
    parser.add_argument("--semantic-db", default="UniProtKB")
    parser.add_argument("--semantic-aspect", default="P")
    parser.add_argument("--semantic-exclude-evidence", default="IEA")
    parser.add_argument("--max-terms", type=int, default=None, help="Optional cap for smoke runs.")
    parser.add_argument("--output", default=None, help="Default: results/go_holdout/seed<seed>.")
    parser.add_argument("--resume", action="store_true", help="Append to existing raw CSV and skip completed term/scorer rows.")
    parser.add_argument("--flush-every", type=int, default=25, help="Write partial outputs every N terms.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = _pick_device(args.device)
    requested_scorers = _parse_scorers(args.scorers)
    if args.skip_semantic:
        requested_scorers = [name for name in requested_scorers if name not in {"resnik", "lin"}]

    mask_dir = paths.go_holdout_dir(args.seed)
    data_path = mask_dir / "graph.pt"
    checkpoint_path = paths.go_holdout_checkpoint_dir(args.seed) / "phase2.pt"
    splits_path = mask_dir / "term_splits.csv"
    masked_gaf_path = mask_dir / "masked.gaf"
    obo_path = paths.GO_BASIC_OBO
    output_dir = Path(args.output) if args.output else paths.GO_HOLDOUT_RESULTS / f"seed{args.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "go_annotation_holdout_raw.csv"
    summary_path = output_dir / "go_annotation_holdout_summary.csv"

    print(f"[load] data={data_path}")
    data = load_graph(data_path, device="cpu")

    splits = _load_splits(splits_path, args.max_terms).reset_index(drop=True)
    print(f"[load] term_splits={splits_path} terms={len(splits):,}")

    semantic_scorers = _build_semantic_scorers(
        obo_path=obo_path,
        masked_gaf_path=masked_gaf_path,
        data=data,
        requested=requested_scorers,
        semantic_db=args.semantic_db,
        semantic_aspect=args.semantic_aspect,
        semantic_excluded_evidence=_parse_csv_set(args.semantic_exclude_evidence),
    )

    embedding_scorers: Dict[str, object] = {}
    if EXTERNAL_SCORERS & set(requested_scorers):
        extra_paths = {k: str(v) for k, v in paths.EXTERNAL_EMBEDDINGS.items()}
        embedding_scorers = build_scorers(
            None, data, include_gnn=False, include_random=False,
            extra_embedding_paths=extra_paths,
        )

    model = None
    h_dict: Optional[Dict[str, Tensor]] = None
    h_gene_norm: Optional[Tensor] = None
    needs_gnn = any(name in {"gnn_global_seed", "gnn_ctx_target_term"} for name in requested_scorers)
    if needs_gnn:
        print(f"[load] checkpoint={checkpoint_path}")
        model = load_model(checkpoint_path, device=device)
        model.eval()
        print("[encode] global graph embeddings")
        data_dev = data.to(device)
        with torch.no_grad():
            h_dict = model.encode_global(data_dev)
            h_dict = {key: value.detach() for key, value in h_dict.items()}
        h_gene_norm = F.normalize(h_dict["gene"], dim=-1)

    existing = pd.DataFrame()
    completed: set[tuple[str, str]] = set()
    if args.resume and raw_path.exists():
        existing = pd.read_csv(raw_path)
        if {"go_id", "scorer"}.issubset(existing.columns):
            completed = set(zip(existing["go_id"].astype(str), existing["scorer"].astype(str)))
        print(f"[resume] existing_rows={len(existing):,} completed_term_scorers={len(completed):,}")

    rows: List[dict] = []
    for i, (_, split_row) in enumerate(splits.iterrows(), 1):
        go_id = str(split_row["go_id"])
        remaining_scorers = [
            scorer for scorer in requested_scorers
            if (go_id, scorer) not in completed
        ]
        if not remaining_scorers:
            if i == 1 or i % 25 == 0 or i == len(splits):
                print(f"  [skip] {i}/{len(splits)} terms already complete")
            continue

        rows.extend(
            _run_term(
                row=split_row,
                data=data,
                requested_scorers=remaining_scorers,
                h_gene_norm=h_gene_norm,
                model=model,
                h_dict=h_dict,
                semantic_scorers=semantic_scorers,
                device=device,
                embedding_scorers=embedding_scorers,
            )
        )
        if i == 1 or i % 25 == 0 or i == len(splits):
            print(f"  [eval] {i}/{len(splits)} terms")
        if args.flush_every > 0 and i % args.flush_every == 0:
            _write_outputs(raw_path, summary_path, existing, rows)

    raw_all = _write_outputs(raw_path, summary_path, existing, rows)
    summary = _summarize(raw_all)

    print(f"[save] raw={raw_path}")
    print(f"[save] summary={summary_path}")
    if not summary.empty:
        display_cols = ["scorer", "n_terms_eval", "recall@100_mean", "ndcg@100_mean", "auroc_mean"]
        print(summary[[col for col in display_cols if col in summary.columns]].to_string(index=False))
    print("[done]")


if __name__ == "__main__":
    main()
