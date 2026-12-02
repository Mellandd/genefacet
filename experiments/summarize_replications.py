"""Collect the three-seed experiments into one table: python -m experiments.summarize_replications.

Reads ``results/replications/seed<k>/{context,panels,balanced,loss_ablation}`` and
``results/go_holdout/seed<k>`` and writes ``results/replications/summary/``
(``metrics_by_seed.csv``, ``metrics_across_seeds.csv``).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from genefacet import paths

CONTEXT_VARIANTS = (
    "global", "tis", "ct", "terms", "combined", "terms_ct",
    "tis_ct", "combined_ct", "neg_mean",
)
RETRIEVAL_METRICS = (
    "recall@100_mean", "recall@500_mean", "mrr_mean",
    "ndcg@100_mean", "auroc_mean",
)


def _seed_dirs(root: Path) -> list[tuple[int, Path]]:
    found = []
    for path in root.glob("seed*"):
        match = re.fullmatch(r"seed(\d+)", path.name)
        if match and path.is_dir():
            found.append((int(match.group(1)), path))
    return sorted(found)


def _row(
    seed: int,
    experiment: str,
    method: str,
    metric: str,
    value: float,
    n_entities: int,
    *,
    source: str = "all",
    condition: str = "default",
) -> dict:
    return {
        "seed": seed,
        "experiment": experiment,
        "source": source,
        "condition": condition,
        "method": method,
        "metric": metric,
        "value": value,
        "n_entities": n_entities,
    }


def _context_rows(seed: int, seed_dir: Path) -> list[dict]:
    context_dir = seed_dir / "context"
    metrics_path = context_dir / "metrics.json"
    if not metrics_path.exists():
        return []

    payload = json.loads(metrics_path.read_text())
    rows = []
    separation = payload.get("separation", {})
    n_contexts = int(separation.get("n_contexts_evaluated", 0))
    for metric in ("auc", "ap"):
        for method in ("global", "contextual"):
            key = f"{metric}_{method}_mean"
            if key in separation:
                rows.append(_row(
                    seed, "level2_separation", method, metric,
                    float(separation[key]), n_contexts,
                ))

    discrimination = payload.get("discrimination", {})
    n_disc = int(discrimination.get("n_contexts_evaluated", 0))
    for metric in ("accuracy", "mean_margin"):
        if metric in discrimination:
            rows.append(_row(
                seed, "level2_discrimination", "contextual", metric,
                float(discrimination[metric]), n_disc,
            ))

    for dataset, filename in (("panels", "panel_results.csv"), ("hpo", "hpo_results.csv")):
        path = context_dir / filename
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        for metric in ("ratio", "silhouette"):
            for variant in CONTEXT_VARIANTS:
                if variant == "global":
                    column = f"{metric}_global"
                elif variant == "neg_mean":
                    column = f"{metric}_neg_mean"
                else:
                    column = f"{metric}_ctx_{variant}"
                if column not in frame:
                    continue
                values = pd.to_numeric(frame[column], errors="coerce")
                rows.append(_row(
                    seed, f"{dataset}_context", variant, metric,
                    float(values.mean()), int(values.notna().sum()),
                ))

        for variant in CONTEXT_VARIANTS[1:-1]:
            token_cols = [
                column for column in (
                    f"n_ctx_tis_{variant}",
                    f"n_ctx_terms_{variant}",
                    f"n_ctx_ct_{variant}",
                ) if column in frame
            ]
            if not token_cols:
                continue
            available = frame[token_cols].fillna(0).sum(axis=1) > 0
            rows.append(_row(
                seed, f"{dataset}_context", variant, "availability_fraction",
                float(available.mean()), int(len(available)),
            ))
    return rows


def _retrieval_rows(
    seed: int,
    path: Path,
    experiment: str,
    *,
    condition_prefix: str = "",
) -> list[dict]:
    if not path.exists():
        return []
    frame = pd.read_csv(path)
    frame["source"] = frame.get("source", "panels")
    fraction_labels = frame.get("seed_fraction_label")
    if fraction_labels is not None and not fraction_labels.astype(str).eq("legacy").all():
        condition = fraction_labels.astype(str)
    else:
        condition = "seed_size=" + frame["seed_size"].astype(int).astype(str)
    if "candidate_pool" in frame:
        condition = condition + "|" + frame["candidate_pool"].astype(str)
    frame["condition"] = condition_prefix + condition

    rows = []
    group_cols = ["source", "condition", "scorer"]
    for keys, group in frame.groupby(group_cols, dropna=False):
        source, condition_label, scorer = keys
        n_entities = int(group["gene_set"].nunique())
        for column in RETRIEVAL_METRICS:
            if column not in group:
                continue
            values = pd.to_numeric(group[column], errors="coerce")
            rows.append(_row(
                seed, experiment, str(scorer), column.removesuffix("_mean"),
                float(values.mean()), n_entities,
                source=str(source), condition=str(condition_label),
            ))
    return rows


def _go_rows(seed: int, experiment: str = "go_holdout") -> list[dict]:
    path = paths.GO_HOLDOUT_RESULTS / f"seed{seed}" / "go_annotation_holdout_summary.csv"
    if not path.exists():
        return []
    frame = pd.read_csv(path)
    rows = []
    for _, record in frame.iterrows():
        for column in RETRIEVAL_METRICS:
            if column not in frame:
                continue
            rows.append(_row(
                seed, experiment, str(record["scorer"]),
                column.removesuffix("_mean"), float(record[column]),
                int(record["n_terms_eval"]), source="go",
            ))
    return rows


def _ablation_rows(seed: int, seed_dir: Path) -> list[dict]:
    root = seed_dir / "loss_ablation"
    rows = []
    for ablation_dir in sorted(root.glob("no_*")):
        context_path = ablation_dir / "context" / "metrics.json"
        if context_path.exists():
            payload = json.loads(context_path.read_text())
            separation = payload.get("separation", {})
            n_sep = int(separation.get("n_contexts_evaluated", 0))
            for method in ("global", "contextual"):
                key = f"auc_{method}_mean"
                if key in separation:
                    rows.append(_row(
                        seed, "phase2_ablation_context", method, "auc",
                        float(separation[key]), n_sep,
                        condition=ablation_dir.name,
                    ))
            discrimination = payload.get("discrimination", {})
            if "accuracy" in discrimination:
                rows.append(_row(
                    seed, "phase2_ablation_context", "contextual", "accuracy",
                    float(discrimination["accuracy"]),
                    int(discrimination.get("n_contexts_evaluated", 0)),
                    condition=ablation_dir.name,
                ))
        rows.extend(_retrieval_rows(
            seed,
            ablation_dir / "panels" / "prioritization_summary.csv",
            "phase2_ablation_fixed",
            condition_prefix=f"{ablation_dir.name}|",
        ))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default=str(paths.REPLICATIONS))
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    root = Path(args.results_root)
    output = Path(args.output) if args.output else root / "summary"
    rows = []
    for seed, seed_dir in _seed_dirs(root):
        rows.extend(_context_rows(seed, seed_dir))
        rows.extend(_retrieval_rows(
            seed, seed_dir / "panels" / "prioritization_summary.csv",
            "fixed_panels_retrieval",
        ))
        rows.extend(_retrieval_rows(
            seed, seed_dir / "balanced" / "prioritization_summary.csv",
            "balanced_l5_retrieval",
        ))
        rows.extend(_go_rows(seed))
        rows.extend(_ablation_rows(seed, seed_dir))

    if not rows:
        raise SystemExit(f"No completed results found under {root}")

    by_seed = pd.DataFrame(rows).sort_values(
        ["experiment", "source", "condition", "method", "metric", "seed"]
    )
    group_cols = ["experiment", "source", "condition", "method", "metric"]
    across = by_seed.groupby(group_cols, as_index=False).agg(
        n_seeds=("seed", "nunique"),
        mean=("value", "mean"),
        std=("value", "std"),
        minimum=("value", "min"),
        maximum=("value", "max"),
        n_entities_min=("n_entities", "min"),
    )

    output.mkdir(parents=True, exist_ok=True)
    by_seed.to_csv(output / "metrics_by_seed.csv", index=False)
    across.to_csv(output / "metrics_across_seeds.csv", index=False)
    print(f"[save] {output / 'metrics_by_seed.csv'} rows={len(by_seed)}")
    print(f"[save] {output / 'metrics_across_seeds.csv'} rows={len(across)}")


if __name__ == "__main__":
    main()
