"""Build the manuscript tables, LaTeX macros and figures: python -m paper.build_assets.

Reads the evaluation outputs under ``results/`` only (no model is loaded) and writes
``paper/generated/`` (tables ``table_*.tex``, ``results_macros.tex``,
``revision_macros.tex`` and the intermediate CSVs) and the result figures in
``paper/figures/``. The output names are those ``\\input`` by the manuscript.
``--figures-only`` re-renders the figures from saved summaries.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from genefacet import paths
from genefacet.evaluation.stats import benjamini_hochberg
from paper.figures import build_figures
from paper.table_layout import format_table


GENERATED = paths.PAPER_GENERATED
FIGURES = paths.PAPER_FIGURES
V2_SOURCE_COUNTS = {
    "clinvar": 716,
    "gencc": 232,
    "gwas": 4675,
    "hpo": 6307,
    "orphanet": 269,
    "panels": 14,
    "phewas": 1358,
}
# Scorers of the multi-source benchmark (Fig. 3, Suppl. Tables S8-S9).
V2_SCORERS = [
    "gnn_ctx_improved_ct",
    "gnn_ctx_terms",
    "gnn_ctx_wrong",
    "gnn_global",
    "geneformer_token",
    "scgpt_token",
    "gene2vec",
    "esm2",
    "node2vec",
    "onto2vec",
    "random",
    "gnn_ctx_improved_tis_ct",
]
# GO-only ORA yields no context when no GO term annotates >=2 seeds, which is
# common for 2-3 seed queries; its metrics are reported over covered sets only.
V2_PARTIAL_SCORERS = {"gnn_ctx_terms"}
V2_FRACTIONS = ["10pct"]
V2_FOCUS = "gnn_ctx_improved_ct"
V2_COMPARATORS = ["gnn_global", "gnn_ctx_wrong", "geneformer_token", "scgpt_token", "random"]
V2_METRICS = ["recall@100_mean", "recall@500_mean", "ndcg@100_mean", "auroc_mean"]
LABELS = {
    "clinvar": "ClinVar", "gencc": "GenCC", "gwas": "GWAS", "hpo": "HPO",
    "orphanet": "Orphanet", "panels": "Genomics England panels", "phewas": "PheWAS",
    "gnn_ctx_improved_ct": "GeneFacet (IC-ORA+cell type)",
    "gnn_ctx_improved_tis_ct": "GeneFacet (GO+tissue+cell type)",
    "gnn_ctx_correct": "GeneFacet (GO+tissue; standard selection)",
    "gnn_ctx_tis": "GeneFacet (tissue only; standard selection)",
    "gnn_ctx_terms": "GeneFacet (GO only; standard selection)",
    "gnn_ctx_ct": "GeneFacet (cell type only)",
    "gnn_ctx_tis_ct": "GeneFacet (tissue+cell type)",
    "gnn_ctx_improved": "GeneFacet (GO+tissue; refined selection)",
    "gnn_ctx_improved_tis": "GeneFacet (tissue only; refined selection)",
    "gnn_ctx_improved_terms": "GeneFacet (GO only; IC-weighted)",
    "gnn_ctx_wrong": "GeneFacet (mismatched context)", "gnn_global": "Global backbone",
    "geneformer_token": "Geneformer token embedding", "geneformer": "Geneformer token embedding",
    "scgpt_token": "scGPT token embedding", "scgpt": "scGPT token embedding", "gene2vec": "Gene2Vec",
    "esm2": "ESM-2", "node2vec": "Node2Vec", "onto2vec": "Onto2Vec",
    "resnik": "Resnik (GO reference)", "lin": "Lin (GO reference)", "random": "Random",
    "gnn_ctx_target_term": "GeneFacet", "gnn_global_seed": "Global backbone",
}


def _require(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required result artifact is missing: {paths.rel(path)}")
    return path


def _read_csv(path: Path, columns: set[str] | None = None) -> pd.DataFrame:
    frame = pd.read_csv(_require(path), low_memory=False)
    if columns and (missing := columns - set(frame.columns)):
        raise ValueError(f"{paths.rel(path)} is missing columns: {sorted(missing)}")
    return frame


def _assert_unique(frame: pd.DataFrame, key: list[str], name: str) -> None:
    duplicated = frame.duplicated(key, keep=False)
    if duplicated.any():
        rows = frame.loc[duplicated, key].head(5).to_dict("records")
        raise ValueError(f"Duplicate {name} keys: {rows}")


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.name.startswith("table_") and path.suffix == ".tex":
        content = format_table(content)
    path.write_text(content.rstrip() + "\n", encoding="utf-8")


def _escape(value: object) -> str:
    replacements = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in str(value))


def _fmt(value: object, digits: int = 3, signed: bool = False) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return _escape(value)
    if not math.isfinite(number):
        return "--"
    return ("+" if signed and number > 0 else "") + f"{number:.{digits}f}"


def _p(value: object) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "--"
    if not math.isfinite(number):
        return "--"
    return f"{number:.2e}" if number < 0.001 else f"{number:.3f}"


def _table(headers: list[str], rows: list[list[str]], *, caption: str, label: str, note: str = "", placement: str = "table") -> str:
    body = "\n".join(" & ".join(row) + r" \\" for row in rows)
    columns = "l" + "r" * (len(headers) - 1)
    note_tex = f"\n\\begin{{minipage}}{{0.98\\textwidth}}\\footnotesize {note}\\end{{minipage}}" if note else ""
    return rf"""\begin{{{placement}}}[t]
\centering
\caption{{{caption}}}
\label{{{label}}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{{columns}}}
\toprule
{' & '.join(headers)} \\
\midrule
{body}
\bottomrule
\end{{tabular}}%
}}{note_tex}
\end{{{placement}}}
"""


def _longtable(headers: list[str], rows: list[list[str]], caption: str, label: str) -> str:
    columns = "l" + "r" * (len(headers) - 1)
    body = "\n".join(" & ".join(row) + r" \\" for row in rows)
    return rf"""\begingroup
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{longtable}}{{{columns}}}
\caption{{{caption}}}\label{{{label}}}\\
\toprule
{' & '.join(headers)} \\
\midrule
\endfirsthead
\multicolumn{{{len(headers)}}}{{c}}{{\tablename\ \thetable\ -- continued}}\\
\toprule
{' & '.join(headers)} \\
\midrule
\endhead
\bottomrule
\endfoot
{body}
\end{{longtable}}
\endgroup
"""


def _bootstrap_ci(values: np.ndarray, seed: int, n_bootstrap: int = 1000) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size <= 1:
        return (float(values[0]), float(values[0])) if values.size else (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = np.empty(n_bootstrap, dtype=float)
    batch = max(1, min(n_bootstrap, 1_000_000 // values.size))
    for start in range(0, n_bootstrap, batch):
        stop = min(start + batch, n_bootstrap)
        indices = rng.integers(0, values.size, size=(stop - start, values.size))
        means[start:stop] = values[indices].mean(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]).tolist())


def _paired_stats(baseline: np.ndarray, variant: np.ndarray, seed: int) -> dict[str, float | int]:
    baseline, variant = np.asarray(baseline, dtype=float), np.asarray(variant, dtype=float)
    mask = np.isfinite(baseline) & np.isfinite(variant)
    baseline, variant = baseline[mask], variant[mask]
    delta = variant - baseline
    if not delta.size:
        raise ValueError("No finite pairs for the requested comparison")
    low, high = _bootstrap_ci(delta, seed)
    try:
        p_wilcoxon = float(stats.wilcoxon(delta, zero_method="wilcox").pvalue) if np.any(delta) else 1.0
    except ValueError:
        p_wilcoxon = np.nan
    sd = delta.std(ddof=1) if delta.size > 1 else np.nan
    return {
        "n": int(delta.size), "baseline_mean": float(baseline.mean()),
        "focus_mean": float(variant.mean()), "delta_mean": float(delta.mean()),
        "delta_ci_low": float(low), "delta_ci_high": float(high),
        "p_wilcoxon": p_wilcoxon,
        "cohen_dz": float(delta.mean() / sd) if np.isfinite(sd) and sd > 0 else np.nan,
    }


def _build_level_one() -> dict[str, float]:
    """Backbone diagnostics on the training graph (Suppl. Table S2)."""
    metrics = json.loads(_require(paths.DIAGNOSTICS / "metrics.json").read_text())
    required = {"link_prediction", "expression_ranking", "celltype_expression_ranking", "neighbourhood"}
    if missing := required - set(metrics):
        raise ValueError(f"{paths.rel(paths.DIAGNOSTICS / 'metrics.json')} is missing sections: {sorted(missing)}")
    rows = []
    for relation, values in metrics["link_prediction"].items():
        if relation != "average":
            rows.append([_escape(relation), "Observed-edge discrimination", _fmt(values["auc"], 4), _fmt(values["ap"], 4)])
    expression = metrics["expression_ranking"]
    rows.append(["Gene--tissue expression", "Ranking", _fmt(expression["spearman_mean"], 4), _fmt(expression["tissue_hit@10"], 4)])
    cell = metrics["celltype_expression_ranking"]
    rows.append(["Gene--cell-type expression", "Ranking", _fmt(cell["celltype_spearman_mean"], 4), _fmt(cell["celltype_hit@10"], 4)])
    for relation, values in metrics["neighbourhood"].items():
        rows.append([_escape(relation), "Neighbourhood", _fmt(values["hit@10"], 4), _fmt(values["hit@50"], 4)])
    _write(GENERATED / "table_level1.tex", _table(
        ["Relation", "Protocol", "AUROC / Spearman / Hit@10", "AP / Hit@10 / Hit@50"], rows,
        caption="Training-graph diagnostics. For observed-edge discrimination the final columns are AUROC and average precision; for expression they are mean Spearman correlation and hit@10; for neighbourhood preservation they are hit@10 and hit@50.",
        label="tab:level1", note="Embeddings were computed from the complete graph before evaluation, so observed-edge discrimination is not held-out link prediction. Uniformly sampled non-edges make AUROC optimistic. Expression edges are evaluated as rankings because their subgraphs are dense.", placement="table*"))
    return {
        "l1_auc": float(metrics["link_prediction"]["average"]["auc"]),
        "l1_ap": float(metrics["link_prediction"]["average"]["ap"]),
        "l1_tissue_spearman": float(expression["spearman_mean"]),
        "l1_cell_spearman": float(cell["celltype_spearman_mean"]),
        "l1_gene_go_hit50": float(metrics["neighbourhood"]["gene-related_to-term"]["hit@50"]),
        "l1_cell_hit50": float(metrics["neighbourhood"]["cell_type-cl_rel-cell_type"]["hit@50"]),
    }


def _build_fixed_l5() -> None:
    frame = _read_csv(
        paths.PANEL_RETRIEVAL / "prioritization_summary.csv",
        {"gene_set", "seed_size", "scorer", "n_repeats_eval", *V2_METRICS},
    )
    _assert_unique(frame, ["gene_set", "seed_size", "scorer"], "fixed-seed prioritization")
    if not set(frame["seed_size"].unique()) <= {5, 10, 20}:
        raise ValueError("Fixed-seed prioritization contains an unexpected seed size")
    summary = frame.groupby(["seed_size", "scorer"], as_index=False)[V2_METRICS].mean()
    supp_rows = [
        [
            str(int(row.seed_size)), LABELS.get(row.scorer, _escape(row.scorer)),
            _fmt(row["recall@100_mean"]), _fmt(row["recall@500_mean"]),
            _fmt(row["ndcg@100_mean"]), _fmt(row["auroc_mean"]),
        ]
        for _, row in summary.sort_values(["seed_size", "scorer"]).iterrows()
    ]
    _write(
        GENERATED / "table_supp_l5_fixed_all.tex",
        _longtable(
            ["Seeds", "Scorer", "R@100", "R@500", "NDCG@100", "AUROC"],
            supp_rows,
            "Fixed-seed Genomics England panel retrieval for every evaluated scorer and seed size.",
            "tab:supp-l5-fixed",
        ),
    )


def _load_v2() -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest = json.loads(_require(paths.CATALOG / "source_manifest.json").read_text())
    if manifest.get("n_gene_sets") != 13571:
        raise ValueError(f"Expected 13,571 v2 gene sets, found {manifest.get('n_gene_sets')}")
    observed_counts = {
        source: int(item["n_gene_sets"]) for source, item in manifest["sources"].items()
    }
    if observed_counts != V2_SOURCE_COUNTS:
        raise ValueError(f"Unexpected multi-source catalog counts: {observed_counts}")

    # Nested recall cut-offs over ~16,900 all-graph candidates (100 < 1% < 500 < 5%)
    # must be ordered; a violation means metric columns were written out of order.
    order_cols = ["recall@100_mean", "recall@top1pct_mean", "recall@500_mean", "recall@top5pct_mean"]
    usecols = [
        "gene_set", "source", "seed_fraction_label", "candidate_pool", "scorer",
        "n_repeats_eval", *V2_METRICS, *[c for c in order_cols if c not in V2_METRICS],
    ]
    main_chunks: list[pd.DataFrame] = []
    seen: set[tuple[str, str, str]] = set()
    counts: defaultdict[tuple[str, str, str], int] = defaultdict(int)
    complete_counts: defaultdict[tuple[str, str, str], int] = defaultdict(int)
    full_repeat_counts: defaultdict[tuple[str, str, str], int] = defaultdict(int)
    sums: defaultdict[tuple[str, str, str, str], float] = defaultdict(float)
    metric_counts: defaultdict[tuple[str, str, str, str], int] = defaultdict(int)

    for path in [_require(paths.MULTISOURCE / "prioritization_summary.csv")]:
        for chunk in pd.read_csv(path, usecols=usecols, chunksize=200_000, low_memory=False):
            chunk = chunk[
                chunk["candidate_pool"].eq("all_graph")
                & chunk["seed_fraction_label"].eq("10pct")
                & chunk["scorer"].isin(V2_SCORERS)
            ].copy()
            if chunk.empty:
                continue
            ordered = chunk[order_cols].dropna()
            misordered = (ordered.diff(axis=1).iloc[:, 1:] < -1e-9).any(axis=1)
            if misordered.any():
                raise ValueError(
                    f"{paths.rel(path)} has {int(misordered.sum())} rows whose nested "
                    "recall cut-offs are out of order (scrambled metric columns?)"
                )
            missing_metric = chunk[V2_METRICS].isna().any(axis=1)
            partial = chunk["scorer"].isin(V2_PARTIAL_SCORERS)
            if (missing_metric & chunk["seed_fraction_label"].eq("10pct") & ~partial).any():
                bad = chunk[chunk[V2_METRICS].isna().any(axis=1)]
                examples = bad[
                    ["gene_set", "source", "seed_fraction_label", "scorer",
                     "n_repeats_eval", *V2_METRICS]
                ].head(5).to_dict("records")
                raise ValueError(
                    f"{paths.rel(path)} contains missing primary headline metrics: "
                    f"rows={len(bad)}, examples={examples}"
                )
            invalid_repeat = ~chunk["n_repeats_eval"].between(1, 10)
            allowed_secondary_gap = (
                chunk["n_repeats_eval"].eq(0)
                & missing_metric
                & (~chunk["seed_fraction_label"].eq("10pct") | partial)
            )
            if (invalid_repeat & ~allowed_secondary_gap).any():
                bad = chunk[invalid_repeat & ~allowed_secondary_gap]
                raise ValueError(
                    f"{paths.rel(path)} contains invalid repeat counts: "
                    f"{bad['n_repeats_eval'].value_counts().sort_index().to_dict()}"
                )
            local_key = ["gene_set", "seed_fraction_label", "scorer"]
            if chunk.duplicated(local_key).any():
                raise ValueError(f"Duplicate multi-source rows inside {paths.rel(path)}")
            keys = list(chunk[local_key].itertuples(index=False, name=None))
            duplicates = [key for key in keys if key in seen]
            if duplicates:
                raise ValueError(f"Duplicate multi-source result keys: {duplicates[:3]}")
            seen.update(keys)
            for (source, fraction, scorer), group in chunk.groupby(
                ["source", "seed_fraction_label", "scorer"], sort=False
            ):
                counts[(source, fraction, scorer)] += len(group)
                complete_counts[(source, fraction, scorer)] += int(
                    group[V2_METRICS].notna().all(axis=1).sum()
                )
                full_repeat_counts[(source, fraction, scorer)] += int(
                    group["n_repeats_eval"].eq(10).sum()
                )
                for metric in V2_METRICS:
                    key = (source, fraction, scorer, metric)
                    sums[key] += float(group[metric].sum())
                    metric_counts[key] += int(group[metric].count())
            main_chunks.append(
                chunk[chunk["seed_fraction_label"].eq("10pct")][
                    ["gene_set", "source", "scorer", *V2_METRICS]
                ]
            )

    for source, n_sets in V2_SOURCE_COUNTS.items():
        for fraction in V2_FRACTIONS:
            for scorer in V2_SCORERS:
                observed = counts[(source, fraction, scorer)]
                if fraction == "10pct" and observed != n_sets:
                    raise ValueError(
                        f"Incomplete multi-source results for {source}/{fraction}/{scorer}: "
                        f"expected {n_sets}, found {observed}"
                    )

    main = pd.concat(main_chunks, ignore_index=True)
    _assert_unique(main, ["gene_set", "scorer"], "multi-source 10pct")
    expected_main = 13571 * len(V2_SCORERS)
    if len(main) != expected_main:
        raise ValueError(f"Expected {expected_main:,} primary v2 rows, found {len(main):,}")
    aggregate = pd.DataFrame([
        {
            "source": source, "seed_fraction_label": fraction, "scorer": scorer,
            "metric": metric, "mean": total / metric_counts[(source, fraction, scorer, metric)],
            "n": metric_counts[(source, fraction, scorer, metric)],
        }
        for (source, fraction, scorer, metric), total in sums.items()
    ])
    audit = pd.DataFrame([
        {
            "source": source, "seed_fraction_label": fraction, "scorer": scorer,
            "n_rows": counts[(source, fraction, scorer)], "expected": n_sets,
            "n_complete_metrics": complete_counts[(source, fraction, scorer)],
            "n_full_repeats": full_repeat_counts[(source, fraction, scorer)],
            "complete": complete_counts[(source, fraction, scorer)] == n_sets,
        }
        for source, n_sets in V2_SOURCE_COUNTS.items()
        for fraction in V2_FRACTIONS
        for scorer in V2_SCORERS
    ])
    audit.to_csv(GENERATED / "l5_v2_completeness.csv", index=False, lineterminator="\n")
    return main, aggregate


def _build_v2() -> dict[str, float | int]:
    main, aggregate = _load_v2()
    meta = main[["gene_set", "source"]].drop_duplicates()
    if len(meta) != 13571:
        raise ValueError(f"Expected 13,571 unique v2 keys, found {len(meta):,}")
    wide = meta.set_index(["gene_set", "source"])
    for metric in V2_METRICS:
        pivot = main.pivot(index=["gene_set", "source"], columns="scorer", values=metric)
        complete = [scorer for scorer in V2_SCORERS if scorer not in V2_PARTIAL_SCORERS]
        if set(pivot.columns) != set(V2_SCORERS) or pivot[complete].isna().any().any():
            raise ValueError(f"Incomplete scorer matrix for {metric}")
        for scorer in V2_SCORERS:
            wide[f"{scorer}::{metric}"] = pivot[scorer]
    wide = wide.reset_index()

    stat_rows = []
    seed = 4000
    for source in V2_SOURCE_COUNTS:
        group = wide[wide["source"].eq(source)]
        for metric in V2_METRICS:
            focus = group[f"{V2_FOCUS}::{metric}"].to_numpy(float)
            for comparator in V2_COMPARATORS:
                seed += 1
                row = _paired_stats(
                    group[f"{comparator}::{metric}"].to_numpy(float), focus, seed
                )
                row.update({
                    "source": source, "metric": metric, "focus": V2_FOCUS,
                    "comparator": comparator,
                })
                stat_rows.append(row)
    paired = pd.DataFrame(stat_rows)
    paired["p_wilcoxon_bh"] = np.nan
    for _, group in paired.groupby("metric", sort=False):
        paired.loc[group.index, "p_wilcoxon_bh"] = benjamini_hochberg(
            group["p_wilcoxon"].to_numpy()
        )
    columns = [
        "source", "metric", "focus", "comparator", "n", "baseline_mean",
        "focus_mean", "delta_mean", "delta_ci_low", "delta_ci_high",
        "p_wilcoxon", "p_wilcoxon_bh", "cohen_dz",
    ]
    paired[columns].to_csv(
        GENERATED / "l5_v2_paired_stats.csv", index=False, lineterminator="\n"
    )

    stat_table_rows = []
    for item in paired[
        paired["metric"].isin(["recall@100_mean", "ndcg@100_mean"])
    ].itertuples(index=False):
        stat_table_rows.append([
            LABELS[item.source],
            "R@100" if item.metric == "recall@100_mean" else "NDCG@100",
            {
                "gnn_global": "Global backbone",
                "gnn_ctx_wrong": "Wrong context",
                "geneformer_token": "Geneformer",
                "scgpt_token": "scGPT",
                "random": "Random",
            }[item.comparator], str(item.n),
            _fmt(item.delta_mean, 4, signed=True)
            + f" [{_fmt(item.delta_ci_low, 4)}, {_fmt(item.delta_ci_high, 4)}]",
            _p(item.p_wilcoxon_bh), _fmt(item.cohen_dz, 2, signed=True),
        ])
    _write(
        GENERATED / "table_supp_l5_v2_stats.tex",
        _longtable(
            ["Source", "Metric", "Comparator", r"$n$", r"$\Delta$ [95\% CI]", r"BH $q$", r"$d_z$"],
            stat_table_rows,
            r"Paired source-specific retrieval comparisons for the reported 10\% seed fraction.",
            "tab:supp-l5-v2-stats",
        ),
    )

    agg_wide = aggregate.pivot_table(
        index=["source", "seed_fraction_label", "scorer", "n"],
        columns="metric", values="mean",
    ).reset_index()
    rows = [
        [
            LABELS[row.source], LABELS.get(row.scorer, _escape(row.scorer)),
            str(int(row.n)), _fmt(row["recall@100_mean"]),
            _fmt(row["recall@500_mean"]), _fmt(row["ndcg@100_mean"]),
            _fmt(row["auroc_mean"]),
        ]
        for _, row in agg_wide[
            agg_wide["seed_fraction_label"].eq("10pct")
        ].sort_values(["source", "scorer"]).iterrows()
    ]
    _write(
        GENERATED / "table_supp_l5_v2_all_scorers.tex",
        _longtable(
            ["Source", "Scorer", r"$n$", "R@100", "R@500", "NDCG@100", "AUROC"],
            rows,
            r"Gene-set retrieval means for all 12 scorers by source at the 10\% seed fraction.",
            "tab:supp-l5-v2-all",
        ),
    )
    # Source-level means read by the benchmark figure (scripts/paper_figures.py).
    agg_wide[agg_wide["seed_fraction_label"].eq("10pct")].to_csv(
        GENERATED / "l5_v2_source_means.csv", index=False)
    return {"v2_sets": 13571, "v2_scorers": len(V2_SCORERS)}


def _build_replications() -> dict[str, float | int]:
    """Build three-seed robustness and loss-ablation assets."""
    frame = _read_csv(
        paths.REPLICATIONS / "summary" / "metrics_by_seed.csv",
        {"seed", "experiment", "source", "condition", "method", "metric", "value", "n_entities"},
    )

    def get(
        experiment: str,
        method: str,
        metric: str,
        *,
        source: str = "all",
        condition: str = "default",
    ) -> pd.Series:
        selected = frame[
            frame["experiment"].eq(experiment)
            & frame["source"].eq(source)
            & frame["condition"].eq(condition)
            & frame["method"].eq(method)
            & frame["metric"].eq(metric)
        ].set_index("seed")["value"].sort_index().astype(float)
        if set(selected.index) != {1, 2, 3}:
            raise ValueError(
                f"Expected seeds 1--3 for {experiment}/{source}/{condition}/{method}/{metric}; "
                f"found {selected.index.tolist()}"
            )
        return selected

    def mean_sd(series: pd.Series, digits: int = 3) -> str:
        return f"{series.mean():.{digits}f} $\\pm$ {series.std(ddof=1):.{digits}f}"

    global_auc = get("level2_separation", "global", "auc")
    global_ap = get("level2_separation", "global", "ap")
    context_auc = get("level2_separation", "contextual", "auc")
    context_ap = get("level2_separation", "contextual", "ap")
    accuracy = get("level2_discrimination", "contextual", "accuracy")
    margin = get("level2_discrimination", "contextual", "mean_margin")
    _write(GENERATED / "table_level2.tex", _table(
        ["Representation/test", "AUROC", "AP", "Accuracy/margin"],
        [
            ["Global", mean_sd(global_auc, 4), mean_sd(global_ap, 4), "--"],
            ["Contextual", mean_sd(context_auc, 4), mean_sd(context_ap, 4), "--"],
            ["Correct vs. wrong context", "--", "--", mean_sd(accuracy)],
            ["Mean correct-context margin", "--", "--", mean_sd(margin, 4)],
        ],
        caption="Context sensitivity and mismatch discrimination across three independently trained checkpoints. Values are mean $\\pm$ SD; each checkpoint was evaluated on the same 100 deterministic contexts.",
        label="tab:level2",
    ))

    context_labels = {
        "tis": "Tissue", "ct": "Cell type", "terms": "GO", "combined": "Tissue+GO",
        "terms_ct": "GO+cell type", "tis_ct": "Tissue+cell type",
        "combined_ct": "Tissue+GO+cell type", "neg_mean": "Mismatched context",
    }
    panel_global = get("panels_context", "global", "silhouette")
    hpo_global = get("hpo_context", "global", "silhouette")
    context_deltas = {}
    rows = []
    for method, label in context_labels.items():
        panel = get("panels_context", method, "silhouette")
        hpo = get("hpo_context", method, "silhouette")
        panel_delta, hpo_delta = panel - panel_global, hpo - hpo_global
        context_deltas["panels", method] = panel_delta
        context_deltas["hpo", method] = hpo_delta
        rows.append([label, mean_sd(panel), mean_sd(panel_delta), mean_sd(hpo), mean_sd(hpo_delta)])
    _write(GENERATED / "table_context_ablation.tex", _table(
        ["Context", "Panel silhouette", r"Panel $\Delta$", "HPO silhouette", r"HPO $\Delta$"],
        rows,
        caption="Direct context-composition evaluation across three independently trained checkpoints.",
        label="tab:context-ablation",
        note="Values are mean $\\pm$ SD across checkpoints; deltas are relative to the global embedding within checkpoint. All seven non-empty modality combinations were evaluated. Cell-type-only context was available for 55 of 60 HPO phenotypes; all other rows used 15 panels or 60 phenotypes.",
        placement="table*",
    ))

    fixed = {}
    rows = []
    for seed_size in (5, 10, 20):
        condition = f"seed_size={seed_size}|all_graph"
        for method in (V2_FOCUS, "gnn_ctx_wrong", "gnn_global"):
            for metric in ("recall@100", "recall@500", "auroc"):
                fixed[seed_size, method, metric] = get(
                    "fixed_panels_retrieval", method, metric,
                    source="panels", condition=condition,
                )
            rows.append([
                str(seed_size), LABELS[method],
                mean_sd(fixed[seed_size, method, "recall@100"]),
                mean_sd(fixed[seed_size, method, "recall@500"]),
                mean_sd(fixed[seed_size, method, "auroc"]),
            ])
    _write(GENERATED / "table_fixed_replication.tex", _table(
        ["Seeds", "Scorer", "R@100", "R@500", "AUROC"], rows,
        caption="Genomics England panel retrieval across three independently trained checkpoints.",
        label="tab:fixed-replication",
        note="Values are mean $\\pm$ SD across checkpoints after averaging repeated splits within each panel.",
        placement="table*",
    ))

    rows, robust_sources = [], 0
    for source in V2_SOURCE_COUNTS:
        contextual = get(
            "balanced_l5_retrieval", V2_FOCUS, "recall@100",
            source=source, condition="10pct|all_graph",
        )
        wrong = get(
            "balanced_l5_retrieval", "gnn_ctx_wrong", "recall@100",
            source=source, condition="10pct|all_graph",
        )
        global_ = get(
            "balanced_l5_retrieval", "gnn_global", "recall@100",
            source=source, condition="10pct|all_graph",
        )
        delta = contextual - global_
        positive = int((delta > 0).sum())
        robust_sources += positive == 3
        rows.append([
            LABELS[source], mean_sd(contextual, 4), mean_sd(wrong, 4),
            mean_sd(global_, 4), mean_sd(delta, 4), f"{positive}/3",
        ])
    _write(GENERATED / "table_balanced_replication.tex", _table(
        ["Source", "IC-ORA+cell type", "Wrong context", "Global", r"$\Delta$ vs. global", "Positive seeds"],
        rows,
        caption="Source-balanced Recall@100 across three independently trained checkpoints.",
        label="tab:balanced-replication",
        note="The same 50 sets per source were used for each checkpoint, except that all 14 Genomics England panels were retained. Positive seeds counts checkpoints for which IC-ORA+cell type exceeded the global embedding.",
        placement="table*",
    ))

    rows = []
    for condition, label in [
        ("default", "Full objective"),
        ("no_contrastive", r"Without $\mathcal{L}_{\mathrm{context}}$"),
        ("no_discrimination", r"Without $\mathcal{L}_{\mathrm{mismatch}}$"),
        ("no_similarity", r"Without $\mathcal{L}_{\mathrm{similarity}}$"),
    ]:
        if condition == "default":
            auc, acc = context_auc, accuracy
            recalls = [fixed[size, V2_FOCUS, "recall@100"] for size in (5, 10, 20)]
        else:
            auc = get("phase2_ablation_context", "contextual", "auc", condition=condition)
            acc = get("phase2_ablation_context", "contextual", "accuracy", condition=condition)
            recalls = [
                get(
                    "phase2_ablation_fixed", V2_FOCUS, "recall@100", source="panels",
                    condition=f"{condition}|seed_size={size}|all_graph",
                )
                for size in (5, 10, 20)
            ]
        rows.append([label, mean_sd(auc), mean_sd(acc), *(mean_sd(item) for item in recalls)])
    _write(GENERATED / "table_phase2_ablation.tex", _table(
        ["Objective", "L2 AUROC", "Matched accuracy", "R@100 (5)", "R@100 (10)", "R@100 (20)"],
        rows,
        caption="Phase-2 loss ablations across three independently trained contextual heads.",
        label="tab:phase2-ablation",
        note="Values are mean $\\pm$ SD across checkpoints. Retrieval columns use Genomics England panels; parentheses give the seed-set size.",
        placement="table*",
    ))

    go_order = ["gnn_ctx_target_term", "gnn_global_seed", "scgpt_token", "geneformer_token",
                "gene2vec", "esm2", "resnik", "lin", "random"]
    go = {}
    rows = []
    for method in go_order:
        metrics = []
        for metric in ("recall@100", "recall@500", "ndcg@100", "auroc"):
            go[method, metric] = get("go_holdout", method, metric, source="go")
            metrics.append(mean_sd(go[method, metric]))
        rows.append([LABELS[method], *metrics])
    _write(GENERATED / "table_go_holdout.tex", _table(
        ["Scorer", "R@100", "R@500", "NDCG@100", "AUROC"], rows,
        caption="GO-annotation recovery across three independently masked graphs and retrained checkpoints.",
        label="tab:go-holdout",
        note="Values are mean $\\pm$ SD across mask/training seeds. Each mask hid 9,325 gene--term pairs across 922 terms. External embeddings were learned without GO annotations and are scored by seed centroid. Resnik and Lin directly query GO information content and are GO-based reference methods.",
        placement="table*",
    ))

    panel_best = max(
        (context_deltas["panels", method] for method in context_labels if method != "neg_mean"),
        key=lambda item: item.mean(),
    )
    hpo_best = max(
        (context_deltas["hpo", method] for method in context_labels if method != "neg_mean"),
        key=lambda item: item.mean(),
    )
    no_contrast_auc = get(
        "phase2_ablation_context", "contextual", "auc", condition="no_contrastive"
    )
    return {
        "l2_global_auc": float(global_auc.mean()), "l2_global_auc_sd": float(global_auc.std(ddof=1)),
        "l2_global_ap": float(global_ap.mean()), "l2_global_ap_sd": float(global_ap.std(ddof=1)),
        "l2_context_auc": float(context_auc.mean()), "l2_context_auc_sd": float(context_auc.std(ddof=1)),
        "l2_context_ap": float(context_ap.mean()), "l2_context_ap_sd": float(context_ap.std(ddof=1)),
        "l2_accuracy": float(accuracy.mean()), "l2_accuracy_sd": float(accuracy.std(ddof=1)),
        "l2_margin": float(margin.mean()), "l2_margin_sd": float(margin.std(ddof=1)),
        "panel_context_delta": float(panel_best.mean()), "panel_context_sd": float(panel_best.std(ddof=1)),
        "hpo_context_delta": float(hpo_best.mean()), "hpo_context_sd": float(hpo_best.std(ddof=1)),
        "fixed_rep_context_r100": float(fixed[5, V2_FOCUS, "recall@100"].mean()),
        "fixed_rep_context_r100_sd": float(fixed[5, V2_FOCUS, "recall@100"].std(ddof=1)),
        "fixed_rep_global_r100": float(fixed[5, "gnn_global", "recall@100"].mean()),
        "fixed_rep_global_r100_sd": float(fixed[5, "gnn_global", "recall@100"].std(ddof=1)),
        "robust_sources": int(robust_sources),
        "no_contrast_auc": float(no_contrast_auc.mean()),
        "go_context_auc": float(go["gnn_ctx_target_term", "auroc"].mean()),
        "go_context_auc_sd": float(go["gnn_ctx_target_term", "auroc"].std(ddof=1)),
        "go_global_auc": float(go["gnn_global_seed", "auroc"].mean()),
        "go_global_auc_sd": float(go["gnn_global_seed", "auroc"].std(ddof=1)),
        "go_context_r100": float(go["gnn_ctx_target_term", "recall@100"].mean()),
        "go_context_r100_sd": float(go["gnn_ctx_target_term", "recall@100"].std(ddof=1)),
        "go_global_r100": float(go["gnn_global_seed", "recall@100"].mean()),
        "go_global_r100_sd": float(go["gnn_global_seed", "recall@100"].std(ddof=1)),
    }


def _build_failure_tables() -> dict[str, float | int]:
    discovery_metadata = json.loads(_require(paths.DISCOVERY_HOLDOUT / "metadata.json").read_text())
    if discovery_metadata.get("n_discovery_genes") != 2100 or discovery_metadata.get("n_gene_sets_eval") != 68:
        raise ValueError("Discovery-holdout metadata anchors changed")
    discovery = _read_csv(
        paths.DISCOVERY_RESULTS / "l5_discovery_summary.csv",
        {"source", "candidate_pool", "seed_size", "scorer",
         "recall@100_mean", "ndcg@100_mean", "auroc_mean"},
    )
    if "n_rows" not in discovery.columns:
        # Since the 2026-10-06 re-run the summary has one row per gene set; aggregate to
        # source level weighting each set by its evaluated repeats (= raw-row mean).
        metrics = ["recall@100_mean", "ndcg@100_mean", "auroc_mean"]
        discovery = discovery.dropna(subset=metrics).copy()
        weights = discovery["n_repeats_eval"].astype(float)
        for col in metrics:
            discovery[col] = discovery[col] * weights
        discovery["n_rows"] = weights
        discovery = discovery.groupby(
            ["source", "candidate_pool", "seed_size", "scorer"], as_index=False
        )[[*metrics, "n_rows"]].sum()
        for col in metrics:
            discovery[col] = discovery[col] / discovery["n_rows"]
    selected = discovery[
        discovery["candidate_pool"].eq("discovery")
        & discovery["seed_size"].eq(5)
        & discovery["scorer"].isin([V2_FOCUS, "gnn_global", "gnn_ctx_wrong", "random"])
    ].copy()
    rows = [
        [
            LABELS.get(row.source, row.source.title()),
            LABELS.get(row.scorer, _escape(row.scorer)), str(int(row.n_rows)),
            _fmt(row["recall@100_mean"]), _fmt(row["ndcg@100_mean"]),
            _fmt(row["auroc_mean"]),
        ]
        for _, row in selected.sort_values(["source", "scorer"]).iterrows()
    ]
    _write(
        GENERATED / "table_supp_discovery.tex",
        _table(
            ["Source", "Scorer", "Rows", "R@100", "NDCG@100", "AUROC"],
            rows,
            caption=f"Discovery-gene holdout at five seeds within the {discovery_metadata['n_discovery_genes']:,}-gene discovery candidate pool.",
            label="tab:supp-discovery", placement="table*",
        ),
    )

    tissue = _read_csv(
        paths.TISSUE_RETRIEVAL / "tissue_prioritization_summary.csv",
        {"gene_set", "seed_size", "scorer", "recall@100_mean", "ndcg@100_mean", "auroc_mean"},
    )
    tissue_scorer = next(
        scorer for scorer in [V2_FOCUS, "gnn_ctx_correct", "gnn_ctx_improved", "gnn_ctx_terms"]
        if scorer in set(tissue["scorer"])
    )
    tissue_selected = tissue[
        tissue["seed_size"].eq(5)
        & tissue["scorer"].isin(TISSUE_ORDER := [
            tissue_scorer, "gnn_ctx_wrong", "gnn_global", "scgpt_token", "geneformer_token",
            "gene2vec", "random"])
    ].groupby("scorer", as_index=False)[["recall@100_mean", "ndcg@100_mean", "auroc_mean"]].mean()
    tissue_selected = tissue_selected.set_index("scorer").loc[
        [m for m in TISSUE_ORDER if m in set(tissue_selected["scorer"])]].reset_index()
    rows = [
        [
            LABELS.get(row.scorer, _escape(row.scorer)),
            _fmt(row["recall@100_mean"]), _fmt(row["ndcg@100_mean"]),
            _fmt(row["auroc_mean"]),
        ]
        for _, row in tissue_selected.iterrows()
    ]
    _write(
        GENERATED / "table_supp_tissue.tex",
        _table(
            ["Scorer", "R@100", "NDCG@100", "AUROC"], rows,
            caption=(f"Tissue-specific retrieval at five seeds: mean over "
                     f"{tissue['gene_set'].nunique()} GTEx-derived tissue gene sets."),
            label="tab:supp-tissue",
        ),
    )

    focus_discovery = selected[selected["scorer"].eq(V2_FOCUS)]
    global_discovery = selected[selected["scorer"].eq("gnn_global")]
    tissue_index = tissue_selected.set_index("scorer")
    return {
        "discovery_sets": int(discovery_metadata["n_gene_sets_eval"]),
        "discovery_genes": int(discovery_metadata["n_discovery_genes"]),
        "discovery_context_r100": float(focus_discovery["recall@100_mean"].mean()),
        "discovery_global_r100": float(global_discovery["recall@100_mean"].mean()),
        "tissue_context_auc": float(tissue_index.loc[tissue_scorer, "auroc_mean"]),
    }


TEMPORAL_SCORERS = [
    "gnn_ctx_improved_ct", "gnn_ctx_terms", "gnn_ctx_wrong", "gnn_global",
    "scgpt_token", "geneformer_token", "gene2vec", "esm2", "node2vec", "onto2vec",
    "resnik", "lin",
]
TEMPORAL_MACROS = {
    "gnn_ctx_improved_ct": "Ctx", "gnn_global": "Global", "gnn_ctx_wrong": "Wrong",
    "scgpt_token": "ScGPT", "resnik": "Resnik", "lin": "Lin", "geneformer_token": "Geneformer",
}


def _build_temporal() -> dict[str, float | int]:
    """PanelApp temporal validation: seeds frozen at the GO snapshot, later-curated targets."""
    summary = _read_csv(
        paths.TEMPORAL / "summary.csv",
        {"method", "kind", "n_targets", "hits100", "hits500", "expected100", "expected500",
         "p_hits500", "median_top_percent", "fisher_p_null"},
    )
    ranks = _read_csv(paths.TEMPORAL / "target_ranks.csv",
                      {"panel", "gene", "kind", "method", "rank", "go_degree", "n_candidates"})
    targets = _read_csv(paths.TEMPORAL / "targets.csv", {"panel", "gene", "kind", "status_at_cutoff"})
    meta = json.loads(_require(paths.TEMPORAL / "metadata.json").read_text())
    history = pd.read_csv(_require(paths.PANELAPP_SUMMARY), dtype=str)
    # Degree-matched permutation and panel-level tests (experiments.temporal_stats).
    panel_stats = _read_csv(
        paths.TEMPORAL / "panel_stats.csv",
        {"method", "null_mean_hits500", "perm_p500", "panels_p_lt_0.05", "panel_fisher_p", "n_panels"},
    ).set_index("method")
    if missing := set(TEMPORAL_SCORERS) - set(summary["method"]):
        raise ValueError(f"Temporal summary lacks scorers: {sorted(missing)}")
    s = summary.set_index(["method", "kind"])

    def hits(method: str, kind: str, col: str) -> str:
        value = s.loc[(method, kind), col]
        n = int(s.loc[(method, kind), "n_targets"])
        shown = f"{value:.1f}" if method == "gnn_ctx_wrong" else f"{int(value)}"
        return f"{shown}/{n}"

    rows = [
        [
            LABELS[m], hits(m, "all", "hits100"), hits(m, "all", "hits500"),
            _fmt(panel_stats.loc[m, "null_mean_hits500"], 2), _p(panel_stats.loc[m, "perm_p500"]),
            hits(m, "promotion", "hits500"), hits(m, "discovery", "hits500"),
            _fmt(s.loc[(m, "promotion"), "median_top_percent"], 1),
            _fmt(s.loc[(m, "discovery"), "median_top_percent"], 1),
            _p(panel_stats.loc[m, "panel_fisher_p"]),
        ]
        for m in TEMPORAL_SCORERS
    ]
    n_all = int(s.loc[("gnn_global", "all"), "n_targets"])
    n_prom = int(s.loc[("gnn_global", "promotion"), "n_targets"])
    n_disc = int(s.loc[("gnn_global", "discovery"), "n_targets"])
    exp500 = float(s.loc[("gnn_global", "all"), "expected500"])
    _write(
        GENERATED / "table_temporal.tex",
        _table(
            ["Scorer", "Top-100", "Top-500", "Null top-500", "$p_{500}$", "Prom.\\ top-500",
             "Disc.\\ top-500", "Prom.\\ \\%", "Disc.\\ \\%", "Panel $p$"],
            rows,
            caption=(f"Temporal validation on Genomics England PanelApp: retrieval of {n_all} genes "
                     f"curated after the graph snapshot ({n_prom} promotions, {n_disc} discoveries) "
                     "from the green genes of each panel at the snapshot date."),
            label="tab:temporal", placement="table*",
            note=("Counts are targets ranked within the top $k$ of about 16,900 candidates (mid-ranks for "
                  "ties). Null top-500: expected count when each target is replaced by a random gene of "
                  "similar GO annotation depth, ranked by the same scores; $p_{500}$: permutation $p$-value "
                  "of the observed top-500 count against 10,000 such replicates. Prom./Disc.: promotions and "
                  "discoveries. \\%: median rank percentile of the targets (lower is better). Panel $p$: "
                  "Fisher combination of the panel-level permutation $p$-values, treating the "
                  f"{int(panel_stats['n_panels'].iloc[0])} panels with targets as independent units. "
                  f"Uniform ranking would expect {exp500:.2f} targets in the top 500. Mismatched context: "
                  "counts and percentiles are means and the permutation statistics medians over ten random "
                  "contexts per panel."),
        ),
    )

    # Per-target ranks (supplement).
    wide = (ranks[ranks["method"].isin(["gnn_ctx_improved_ct", "gnn_global", "scgpt_token", "resnik", "lin"])]
            .groupby(["panel", "gene", "method"])["rank"].mean().unstack("method"))
    info = ranks.drop_duplicates(["panel", "gene"]).set_index(["panel", "gene"])[["kind", "go_degree"]]
    status = targets.set_index(["panel", "gene"])["status_at_cutoff"]
    target_rows = []
    for (panel, gene), r in wide.join(info).sort_values(["kind", "panel", "gnn_ctx_improved_ct"]).iterrows():
        target_rows.append([
            _escape(panel), f"\\textit{{{gene}}}", r["kind"].title(), status[(panel, gene)],
            str(int(r["go_degree"])),
            *[("--" if pd.isna(r[m]) else f"{r[m]:,.0f}")
              for m in ["gnn_ctx_improved_ct", "gnn_global", "scgpt_token", "resnik", "lin"]],
        ])
    _write(
        GENERATED / "table_supp_temporal_targets.tex",
        _table(
            ["Panel", "Gene", "Type", "Status at snapshot", "GO terms", "IC-ORA+cell type",
             "Global backbone", "scGPT", "Resnik", "Lin"],
            target_rows,
            caption="Rank of each temporal-validation target among the non-seed genes of its panel (1 is best).",
            label="tab:supp-temporal-targets", placement="table*",
            note=f"Targets outside the graph (X-linked): {', '.join(meta['dropped_targets_not_in_graph'])}.",
        ),
    )

    # Panel versions (supplement).
    n_targets = targets[targets["in_graph"].astype(str).eq("True")].groupby("panel").size()
    version_rows = [
        [_escape(r["name"]), r["cutoff_version"], r["cutoff_version_date"], r["current_version"],
         r["current_date"], r["n_seeds_in_graph"], str(int(n_targets.get(r["name"], 0)))]
        for _, r in history.sort_values("name").iterrows()
        if isinstance(r.get("cutoff_version"), str)
    ]
    _write(
        GENERATED / "table_supp_temporal_panels.tex",
        _table(
            ["Panel", "Snapshot version", "Released", "Current version", "Released",
             "Seeds in graph", "Targets in graph"],
            version_rows,
            caption="PanelApp versions used for temporal validation (snapshot: 4 November 2024).",
            label="tab:supp-temporal-panels", placement="table*",
        ),
    )

    values: dict[str, float | int] = {
        "temporal_targets": n_all, "temporal_promotions": n_prom, "temporal_discoveries": n_disc,
        "temporal_panels": int((n_targets > 0).sum()), "temporal_exp500": exp500,
    }
    for method, name in TEMPORAL_MACROS.items():
        values[f"temporal_{name}_hits500"] = float(s.loc[(method, "all"), "hits500"])
        values[f"temporal_{name}_hits100"] = float(s.loc[(method, "all"), "hits100"])
        values[f"temporal_{name}_p500"] = float(s.loc[(method, "all"), "p_hits500"])
        values[f"temporal_{name}_fisher"] = float(s.loc[(method, "all"), "fisher_p_null"])
        values[f"temporal_{name}_perm_p500"] = float(panel_stats.loc[method, "perm_p500"])
        values[f"temporal_{name}_nullexp500"] = float(panel_stats.loc[method, "null_mean_hits500"])
        values[f"temporal_{name}_panel_fisher"] = float(panel_stats.loc[method, "panel_fisher_p"])
        values[f"temporal_{name}_panelsig"] = float(panel_stats.loc[method, "panels_p_lt_0.05"])
        for kind in ("promotion", "discovery"):
            values[f"temporal_{name}_{kind}_hits500"] = float(s.loc[(method, kind), "hits500"])
            values[f"temporal_{name}_{kind}_pct"] = float(s.loc[(method, kind), "median_top_percent"])
    return values



REVISION_LABELS = {
    "gnn_ctx_improved_ct": "GeneFacet (IC-ORA+cell type)", "gnn_ctx_wrong": "GeneFacet (mismatched context)",
    "gnn_global": "Global backbone", "scgpt_token": "scGPT token embedding", "scgpt": "scGPT token embedding",
    "geneformer_token": "Geneformer token embedding", "geneformer": "Geneformer token embedding",
    "gene2vec": "Gene2Vec", "esm2": "ESM-2", "resnik": "Resnik (GO reference)", "lin": "Lin (GO reference)",
}


def _revision_macro(name: str, value: float | int | str) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def _p_tex(value: float) -> str:
    """p-value for running text: three decimals, or scientific notation below 0.001."""
    if value < 0.001:
        mantissa, exponent = f"{value:.1e}".split("e")
        return f"\\ensuremath{{{mantissa}\\times10^{{{int(exponent)}}}}}"
    return f"{value:.3f}"


def _build_analysis_tables() -> None:
    """Supplementary tables S16-S23 and their macros (results/analyses)."""
    macros: list[str] = ["% Generated by paper.build_assets; do not edit."]
    seed_cols = ["5", "10", "20"]

    # Panels evaluable at every seed size (experiments.analyses.panel_composition).
    comp = _read_csv(paths.ANALYSES / "panel_composition_by_seed.csv",
                     {"scorer", "seed_size", "n_panels", "recall@100", "panel_set", "checkpoint", "min_held_out"})
    across = _read_csv(paths.ANALYSES / "panel_composition_across_seeds.csv",
                       {"panel_set", "scorer", "seed_size", "recall@100_mean", "recall@100_std"})
    common_label = next(p for p in comp["panel_set"].unique() if p.startswith("common"))
    n_common = int(common_label.split()[1])
    primary = comp[comp["checkpoint"].eq("primary")]
    rows = []
    for scorer in ["gnn_ctx_improved_ct", "gnn_ctx_wrong", "gnn_global", "scgpt_token", "geneformer_token",
                   "gene2vec", "esm2", "resnik", "lin"]:
        for panel_set in ["all evaluable", common_label]:
            part = primary[primary["scorer"].eq(scorer) & primary["panel_set"].eq(panel_set)].set_index("seed_size")
            rows.append([REVISION_LABELS[scorer], "all" if panel_set == "all evaluable" else f"common {n_common}",
                         *[_fmt(part.loc[int(s), "recall@100"]) for s in seed_cols]])
    counts = primary[primary["scorer"].eq("gnn_global") & primary["panel_set"].eq("all evaluable")].set_index("seed_size")
    _write(GENERATED / "table_supp_panel_common.tex", _table(
        ["Scorer", "Panels", "R@100 (5 seeds)", "R@100 (10 seeds)", "R@100 (20 seeds)"], rows,
        caption=(f"Genomics England panel retrieval on all evaluable panels and on the {n_common} panels "
                 "evaluable at every seed-set size (primary checkpoint)."),
        label="tab:supp-panel-common", placement="table*",
        note=("All evaluable: " + ", ".join(f"{int(counts.loc[int(s), 'n_panels'])} panels with {s} seeds"
                                            for s in seed_cols)
              + f". At least two held-out genes are required; the minimum held-out count is "
              f"{int(counts.loc[10, 'min_held_out'])} with 10 seeds. The five panels without enough genes for "
              "20 seeds are the smallest and among the easiest, so means over all evaluable panels are not "
              "comparable across seed-set sizes."),
    ))
    rep = across[across["panel_set"].eq(common_label)].set_index(["scorer", "seed_size"])
    macros.append(_revision_macro("PanelCommonN", n_common))
    for scorer, tag in [("gnn_ctx_improved_ct", "Ctx"), ("gnn_global", "Global"), ("gnn_ctx_wrong", "Wrong")]:
        for s, word in zip(seed_cols, ["Five", "Ten", "Twenty"]):
            macros.append(_revision_macro(f"PanelCommon{tag}{word}", _fmt(rep.loc[(scorer, int(s)), "recall@100_mean"])))
            macros.append(_revision_macro(f"PanelCommon{tag}{word}SD", _fmt(rep.loc[(scorer, int(s)), "recall@100_std"])))
    allrep = across[across["panel_set"].eq("all evaluable")].set_index(["scorer", "seed_size"])
    for scorer, tag in [("gnn_ctx_improved_ct", "Ctx"), ("gnn_global", "Global")]:
        for s, word in zip(seed_cols, ["Five", "Ten", "Twenty"]):
            macros.append(_revision_macro(f"PanelRep{tag}{word}", _fmt(allrep.loc[(scorer, int(s)), "recall@100_mean"])))
            macros.append(_revision_macro(f"PanelRep{tag}{word}SD", _fmt(allrep.loc[(scorer, int(s)), "recall@100_std"])))
    pc = primary[primary["panel_set"].eq(common_label)].set_index(["scorer", "seed_size"])
    for scorer, tag in [("gnn_ctx_improved_ct", "Ctx"), ("scgpt_token", "ScGPT")]:
        for s, word in zip(seed_cols, ["Five", "Ten", "Twenty"]):
            macros.append(_revision_macro(f"PanelPrimaryCommon{tag}{word}", _fmt(pc.loc[(scorer, int(s)), "recall@100"])))

    # Head transformation vs query-specific context (experiments.analyses.context_specificity).
    spec = _read_csv(paths.ANALYSES / "context_specificity_by_seed.csv",
                     {"metric", "source", "seed_bin", "n_sets", "global", "mismatched", "context",
                      "share_specific", "specific_ci_low", "specific_ci_high"})
    r100 = spec[spec["metric"].eq("recall@100_mean")]
    bin_order = ["2", "3", "4-5", "6-10", "11-20", "21-50", "all"]
    by_bin = r100[r100["source"].eq("all")].set_index("seed_bin")
    by_source = r100[r100["seed_bin"].eq("all") & r100["source"].ne("all")].set_index("source")
    def spec_row(label: str, r: pd.Series) -> list[str]:
        specific = r["context"] - r["mismatched"]
        specific = 0.0 if abs(specific) < 5e-4 else specific  # avoid printing -0.000
        # The share is reported only when both the total and the context-specific gains are positive.
        share = (f"{100 * r['share_specific']:.0f}\\%"
                 if r["context"] > r["global"] and specific > 0 else "--")
        return [label, f"{int(r['n_sets']):,}", _fmt(r["global"]), _fmt(r["mismatched"]), _fmt(r["context"]),
                _fmt(specific, 3, signed=True), share]

    rows = [spec_row(f"{b} seeds" if b != "all" else "All queries", by_bin.loc[b]) for b in bin_order]
    rows += [spec_row(LABELS[src], by_source.loc[src]) for src in V2_SOURCE_COUNTS]
    _write(GENERATED / "table_supp_context_specificity.tex", _table(
        ["Queries", "Sets", "Global backbone", "Mismatched context", "IC-ORA+cell type", "Context $-$ mismatched",
         "Context-specific share"],
        rows,
        caption=("Recall@100 in the 13,571-set benchmark by number of seed genes and by source: global "
                 "backbone, head with mismatched context and head with seed-derived context."),
        label="tab:supp-context-specificity", placement="table*",
        note=("Context-specific share: (IC-ORA+cell type $-$ mismatched) / (IC-ORA+cell type $-$ global), the "
              "part of the head's improvement that requires the query's own context; the remainder is "
              "reached by the learned transformation with any context. Shares are shown only where the head "
              "improves on both the backbone and the mismatched control."),
    ))
    two = by_bin.loc["2", "n_sets"] / by_bin.loc["all", "n_sets"]
    macros += [
        _revision_macro("TwoSeedShare", f"{100 * two:.0f}"),
        _revision_macro("SpecShareAll", f"{100 * by_bin.loc['all', 'share_specific']:.0f}"),
        _revision_macro("SpecShareLarge", f"{100 * by_bin.loc['21-50', 'share_specific']:.0f}"),
        _revision_macro("SpecShareEleven", f"{100 * by_bin.loc['11-20', 'share_specific']:.0f}"),
        _revision_macro("SpecLargeSets", f"{int(by_bin.loc['21-50', 'n_sets'])}"),
    ]

    # GO-semantic references on the balanced subset (experiments.analyses.balanced_semantic).
    bal = pd.read_csv(_require(paths.ANALYSES / "balanced_semantic_recall100.csv"), index_col=0)
    paired = _read_csv(paths.ANALYSES / "balanced_semantic_paired.csv",
                       {"source", "reference", "n_sets", "context_wins", "reference_wins", "wilcoxon_p"})
    cols = ["gnn_ctx_improved_ct", "gnn_ctx_wrong", "gnn_global", "scgpt_token", "geneformer_token", "resnik", "lin"]
    rows = [[LABELS.get(src, "All (source-weighted)") if src in LABELS else "All (source-weighted)",
             *[_fmt(bal.loc[src, c]) for c in cols]] for src in bal.index]
    _write(GENERATED / "table_supp_balanced_semantic.tex", _table(
        ["Source", "IC-ORA+cell type", "Mismatched", "Global backbone", "scGPT", "Geneformer", "Resnik", "Lin"], rows,
        caption=("Recall@100 on the 314-set source-balanced subset, including the GO-semantic references "
                 "(identical splits for all scorers; primary checkpoint)."),
        label="tab:supp-balanced-semantic", placement="table*",
        note=("Fifty sets per source and all 14 panels, 10\\% seed fraction, five splits per set. Resnik and "
              "Lin read the GO hierarchy and information content directly from the annotation file."),
    ))
    pr = paired[paired["source"].eq("all") & paired["reference"].eq("resnik")].iloc[0]
    agg = bal.loc[bal.index[-1]]
    macros += [
        _revision_macro("BalCtx", _fmt(agg["gnn_ctx_improved_ct"])), _revision_macro("BalGlobal", _fmt(agg["gnn_global"])),
        _revision_macro("BalResnik", _fmt(agg["resnik"])), _revision_macro("BalLin", _fmt(agg["lin"])),
        _revision_macro("BalScGPT", _fmt(agg["scgpt_token"])),
        _revision_macro("BalResnikWins", int(pr["reference_wins"])),
        _revision_macro("BalCtxWins", int(pr["context_wins"])),
    ]

    # Query-builder sensitivity (experiments.analyses.query_builder --mode thresholds).
    sens = _read_csv(paths.ANALYSES / "query_builder_sensitivity.csv", {"benchmark", "scorer", "seed_size", "recall@100"})
    sens["setting"] = np.where(sens["benchmark"].eq("panels"), "P" + sens["seed_size"].astype(str), "B")
    wide = sens.pivot_table(index="scorer", columns="setting", values="recall@100")[["P5", "P10", "P20", "B"]]
    names = {"max_terms": "GO terms", "fdr": "$q$ threshold", "max_bg": "Max.\\ term size",
             "ct_fold": "Cell-type enrichment", "n_ct": "Cell types"}
    order = ["default"] + [s for s in wide.index if s != "default"]
    rows = []
    for setting in order:
        if setting == "default":
            label = "Default (15, 0.05, 2,000, 1.2, 5)"
        else:
            key, value = setting.split("=")
            value = "none" if value == "1000000000" else value
            label = f"{names[key]} = {value}"
        rows.append([label, *[_fmt(wide.loc[setting, c]) for c in wide.columns]])
    glob_panels = primary[primary["scorer"].eq("gnn_global") & primary["panel_set"].eq("all evaluable")].set_index("seed_size")
    glob = [glob_panels.loc[int(s), "recall@100"] for s in seed_cols] + [agg["gnn_global"]]
    rows.append(["Global backbone (reference)", *[_fmt(v) for v in glob]])
    _write(GENERATED / "table_supp_query_builder.tex", _table(
        ["IC-ORA+cell type setting", "Panels, 5 seeds", "Panels, 10 seeds", "Panels, 20 seeds", "Balanced subset"],
        rows,
        caption="Sensitivity of retrieval (Recall@100) to the query-builder settings, varied one at a time.",
        label="tab:supp-query-builder", placement="table*",
        note=("Same splits as the main analyses (primary checkpoint). Panels: 14 Genomics England panels "
              "(nine with 20 seeds); balanced subset: 314 sets, source-weighted mean."),
    ))
    variants = wide.drop(index="default")
    above = bool((variants.to_numpy() > np.array(glob)).all())
    if not above:
        raise ValueError("A query-builder variant fell below the global backbone; revise the manuscript claim")
    macros += [_revision_macro("QBVariants", len(variants)),
               _revision_macro("QBMinFive", _fmt(variants["P5"].min())),
               _revision_macro("QBMinBal", _fmt(variants["B"].min()))]

    # Reference coverage (experiments.analyses.query_builder --mode coverage).
    cov = _read_csv(paths.ANALYSES / "coverage_intersection.csv", {"benchmark", "scorer", "seed_size", "recall@100"})
    cov["setting"] = np.where(cov["benchmark"].eq("panels"), "P" + cov["seed_size"].astype(str), "B")
    cw = cov.pivot_table(index="scorer", columns="setting", values="recall@100")[["P5", "P10", "P20", "B"]]
    rows = [[REVISION_LABELS[s], *[_fmt(cw.loc[s, c]) for c in cw.columns]]
            for s in ["gnn_ctx_improved_ct", "gnn_ctx_wrong", "gnn_global", "scgpt_token", "geneformer_token",
                      "gene2vec", "esm2"]]
    _write(GENERATED / "table_supp_coverage.tex", _table(
        ["Scorer", "Panels, 5 seeds", "Panels, 10 seeds", "Panels, 20 seeds", "Balanced subset"], rows,
        caption=("Recall@100 restricted to the genes covered by every external embedding (no zero-filled "
                 "vectors for any scorer)."),
        label="tab:supp-coverage", placement="table*",
        note=("Gene sets keep only covered genes and uncovered candidates are ranked last for every scorer; "
              "splits therefore differ from the main analyses."),
    ))

    # Variant- and association-derived sources (experiments.analyses.variant_sources, .genomic_proximity).
    strat = pd.read_csv(_require(paths.ANALYSES / "variant_sources_by_stratum.csv"), index_col=0)
    strat_auc = pd.read_csv(_require(paths.ANALYSES / "variant_sources_by_stratum_auroc.csv"), index_col=0)
    prox = _read_csv(paths.ANALYSES / "genomic_proximity_similarity.csv", {"representation", "AUROC 0-1 Mb vs random"})
    strata = {"clinvar_cnv": "ClinVar, copy-number regions", "clinvar_other": "ClinVar, other variants",
              "gwas": "GWAS", "phewas": "PheWAS"}
    cols = ["gnn_ctx_improved_ct", "gnn_global", "scgpt_token", "geneformer_token", "gene2vec", "esm2"]
    rows = [[strata[s], f"{int(strat.loc[s, 'n_sets']):,}",
             *[f"{_fmt(strat.loc[s, c])} ({_fmt(strat_auc.loc[s, c], 2)})" for c in cols]] for s in strata]
    p = prox.set_index("representation")["AUROC 0-1 Mb vs random"]
    rows.append(["Neighbours within 1 Mb vs random pairs", "--",
                 *[_fmt(p[k], 2) for k in ["gnn_global", "gnn_global", "scgpt", "geneformer", "gene2vec", "esm2"]]])
    rows[-1][2] = "--"
    _write(GENERATED / "table_supp_variant_sources.tex", _table(
        ["Stratum", "Sets", "IC-ORA+cell type", "Global backbone", "scGPT", "Geneformer", "Gene2Vec", "ESM-2"], rows,
        caption=("Variant- and association-derived gene sets: Recall@100 (AUROC) by stratum, and how strongly "
                 "each representation places genomic neighbours together."),
        label="tab:supp-variant-sources", placement="table*",
        note=("ClinVar copy-number regions are sets named by a GRCh37 cytoband and coordinate interval, i.e. "
              "contiguous genes. Last row: AUROC for separating gene pairs within 1 Mb on the same chromosome "
              "(GRCh38) from random pairs by embedding cosine similarity; shown for the global embedding."),
    ))
    sets = pd.read_csv(_require(paths.ANALYSES / "variant_sources_by_stratum.csv"), index_col=0)["n_sets"]
    macros += [
        _revision_macro("ClinVarCNV", int(sets["clinvar_cnv"])),
        _revision_macro("ClinVarSets", int(sets["clinvar_cnv"] + sets["clinvar_other"])),
        _revision_macro("ClinVarCNVCtxAUC", _fmt(strat_auc.loc["clinvar_cnv", "gnn_ctx_improved_ct"], 2)),
        _revision_macro("ClinVarCNVScGPTAUC", _fmt(strat_auc.loc["clinvar_cnv", "scgpt_token"], 2)),
        _revision_macro("ProxScGPT", _fmt(p["scgpt"], 2)), _revision_macro("ProxGeneformer", _fmt(p["geneformer"], 2)),
        _revision_macro("ProxGNN", _fmt(p["gnn_global"], 2)),
    ]

    # Context-token distinctness (experiments.analyses.context_tokens).
    tok = _read_csv(paths.ANALYSES / "context_token_distinctness.csv",
                    {"node_type", "space", "n", "mean_cos", "min_cos", "participation_ratio"})
    rows = [[{"tissue": "Tissue", "cell_type": "Cell type", "term": "GO term"}[r.node_type], r.space, str(int(r.n)),
             _fmt(r.mean_cos), _fmt(r.min_cos), _fmt(r.participation_ratio, 1)] for r in tok.itertuples()]
    _write(GENERATED / "table_supp_context_tokens.tex", _table(
        ["Node type", "Space", "Nodes", "Mean cosine", "Min.\\ cosine", "Effective dimension"], rows,
        caption="Distinctness of context tokens before (PubMedBERT features) and after the backbone.",
        label="tab:supp-context-tokens", placement="table*",
        note=("Mean and minimum off-diagonal cosine similarity among nodes of each type (cell types and GO terms "
              "subsampled to 3,000) and participation ratio of the centred embeddings."),
    ))
    t = tok.set_index(["node_type", "space"])["mean_cos"]
    macros += [_revision_macro("TissueCosBackbone", _fmt(t[("tissue", "backbone output")])),
               _revision_macro("TissueCosInput", _fmt(t[("tissue", "input (PubMedBERT)")], 2)),
               _revision_macro("CellCosBackbone", _fmt(t[("cell_type", "backbone output")], 2)),
               _revision_macro("TermCosBackbone", _fmt(t[("term", "backbone output")], 2))]

    # Genes outside the gene universe (experiments.analyses.gene_universe_loss).
    loss = pd.read_csv(_require(paths.ANALYSES / "gene_universe_loss.csv"), index_col=0)
    rows = []
    for src in V2_SOURCE_COUNTS:
        r = loss.loc[src]
        total = int(r[["in graph", "chrX", "chrY", "chrMT", "autosomal, other filter", "symbol not in GTF"]].sum())
        rows.append([LABELS[src], f"{total:,}", f"{int(r['in graph']):,}", str(int(r["chrX"] + r["chrY"])),
                     f"{100 * r['share_chrX_Y']:.1f}\\%", str(int(r["autosomal, other filter"])),
                     str(int(r["symbol not in GTF"])), f"{int(r['sets_losing_chrX_Y_gene']):,}/{int(r['n_sets']):,}"])
    _write(GENERATED / "table_supp_gene_loss.tex", _table(
        ["Source", "Member genes", "In graph", "chrX/Y", "chrX/Y share", "Autosomal, absent",
         "Symbol not in Ensembl", "Sets losing a chrX/Y gene"], rows,
        caption="Benchmark member genes outside the graph's gene universe.",
        label="tab:supp-gene-loss", placement="table*",
        note=("Distinct member genes per source, classified by GRCh38 location (Ensembl 115). Counts cover the "
              "gene sets in the evaluated catalog, except HPO, which is classified over all HPO terms in the "
              "annotation file. Autosomal genes are absent from at least one source of the gene universe."),
    ))
    shares = loss.loc[list(V2_SOURCE_COUNTS), "share_chrX_Y"]
    macros += [_revision_macro("XYShareMin", f"{100 * shares.min():.0f}"),
               _revision_macro("XYShareMax", f"{100 * shares.max():.0f}"),
               _revision_macro("HPOTermsXY", f"{100 * loss.loc['hpo', 'sets_losing_chrX_Y_gene'] / loss.loc['hpo', 'n_sets']:.0f}")]

    # Per-source multi-source means and paired tests, for the main text (written by _build_v2).
    means = _read_csv(GENERATED / "l5_v2_source_means.csv", {"source", "scorer", "recall@100_mean"})
    m = means.pivot_table(index="source", columns="scorer", values="recall@100_mean")
    stats_v2 = _read_csv(GENERATED / "l5_v2_paired_stats.csv", {"source", "metric", "comparator", "p_wilcoxon_bh"})
    q = stats_v2[stats_v2["metric"].eq("recall@100_mean")].set_index(["source", "comparator"])["p_wilcoxon_bh"]
    learned = ["gnn_ctx_improved_ct", "gnn_global", "scgpt_token", "geneformer_token", "gene2vec", "esm2",
               "node2vec", "onto2vec"]
    best_learned = [src for src in V2_SOURCE_COUNTS if m.loc[src, learned].idxmax() == "gnn_ctx_improved_ct"]
    for src in V2_SOURCE_COUNTS:
        tag = {"gencc": "GenCC", "hpo": "HPO", "gwas": "GWAS", "clinvar": "ClinVar", "phewas": "PheWAS",
               "orphanet": "Orphanet", "panels": "Panels"}[src]
        for scorer, stag in [("gnn_ctx_improved_ct", "Ctx"), ("gnn_global", "Global"), ("gnn_ctx_wrong", "Wrong"),
                             ("scgpt_token", "ScGPT")]:
            macros.append(_revision_macro(f"V{stag}{tag}", _fmt(m.loc[src, scorer])))
        macros.append(_revision_macro(f"VqScGPT{tag}", _p_tex(q[(src, "scgpt_token")])))
    macros += [
        _revision_macro("VBestLearnedSources", ", ".join(LABELS[s] for s in best_learned[:-1])
                        + (" and " if len(best_learned) > 1 else "") + LABELS[best_learned[-1]]),
        _revision_macro("VNBestLearned", len(best_learned)),
        _revision_macro("VNAboveGlobal", int((m.loc[list(V2_SOURCE_COUNTS), "gnn_ctx_improved_ct"]
                                              > m.loc[list(V2_SOURCE_COUNTS), "gnn_global"]).sum())),
    ]

    _write(GENERATED / "revision_macros.tex", "\n".join(macros) + "\n")


def _build_analysis_records() -> None:
    """Suppl. Table S1: data, checkpoints and result files behind every analysis."""
    graph, ckpt = paths.rel(paths.GRAPH), paths.rel(paths.PRIMARY_CKPT)
    rel = paths.rel
    rows = [
        ["Backbone diagnostics", graph, ckpt, rel(paths.DIAGNOSTICS),
         "Observed-edge discrimination on the encoded training graph; expression ranking; neighbourhood recovery",
         "metrics.json"],
        ["Fixed-seed Genomics England panel retrieval", graph, ckpt, rel(paths.PANEL_RETRIEVAL),
         "14 panels; seeds 5/10/20; 10 repeats; all-graph candidates",
         "prioritization_raw.csv; prioritization_summary.csv"],
        ["Multi-source gene-set retrieval", graph, ckpt, rel(paths.MULTISOURCE),
         "13,571 sets from 7 resources; 10% seeds; 10 repeats; all-graph candidates",
         f"prioritization_summary.csv; {rel(paths.CATALOG / 'source_manifest.json')}"],
        ["Source-balanced subset", graph, ckpt, rel(paths.BALANCED),
         "50 sets per source and all 14 panels (314 sets, sampling seed 12345); 10% seeds; 5 repeats",
         "prioritization_raw.csv"],
        ["Three-seed robustness", graph, rel(paths.CHECKPOINTS / "seed{1,2,3}" / "phase2.pt"), rel(paths.REPLICATIONS),
         "Independent training seeds; context diagnostics and composition, fixed-panel and balanced retrieval",
         "summary/metrics_by_seed.csv; summary/metrics_across_seeds.csv"],
        ["Phase-2 loss ablations", graph, rel(paths.CHECKPOINTS / "loss_ablation"), rel(paths.REPLICATIONS),
         "Each phase-2 loss removed separately for three training seeds",
         "seed*/loss_ablation/*/{context/metrics.json,panels/prioritization_summary.csv}"],
        ["GO annotation recovery", rel(paths.GO_HOLDOUT / "seed{1,2,3}" / "graph.pt"),
         rel(paths.CHECKPOINTS / "go_holdout"), rel(paths.GO_HOLDOUT_RESULTS),
         "Three independent masks; 922 terms; 9,325 hidden gene-term pairs per mask",
         "seed*/go_annotation_holdout_{raw,summary}.csv"],
        ["Annotation depletion", rel(paths.DISCOVERY_HOLDOUT / "graph.pt"),
         rel(paths.DISCOVERY_CHECKPOINT_DIR / "phase2.pt"), rel(paths.DISCOVERY_RESULTS),
         "2,100 low-annotation-enriched genes stripped of GO annotations; 68 gene sets; seeds 5/10/20",
         f"l5_discovery_raw.csv; {rel(paths.DISCOVERY_HOLDOUT / 'metadata.json')}"],
        ["Tissue-specific retrieval", graph, ckpt, rel(paths.TISSUE_RETRIEVAL),
         "GTEx-derived tissue-specific gene sets; seeds 5/10/20",
         "tissue_prioritization_raw.csv"],
        ["PanelApp temporal validation", graph, ckpt, rel(paths.TEMPORAL),
         "16 panels frozen at 2024-11-04; 19 later-curated targets; GO-degree-matched nulls",
         f"target_ranks.csv; panel_stats.csv; {rel(paths.PANELAPP_SUMMARY)}"],
        ["Supplementary analyses", graph, ckpt, rel(paths.ANALYSES),
         "Panel composition, context specificity, GO-semantic references, query-builder settings, "
         "reference coverage, variant sources, context tokens, gene universe",
         "*.csv"],
    ]
    path = GENERATED / "analysis_records.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["claim_family", "graph", "checkpoint", "result_directory", "protocol", "raw_artifact"])
        writer.writerows(rows)
    body = "\n".join(" & ".join(_escape(value) for value in row) + r" \\" for row in rows)
    _write(GENERATED / "table_analysis_records.tex", rf"""\begingroup
\tiny
\setlength{{\tabcolsep}}{{2pt}}
\begin{{longtable}}{{p{{0.09\textwidth}}p{{0.15\textwidth}}p{{0.14\textwidth}}p{{0.14\textwidth}}p{{0.18\textwidth}}p{{0.20\textwidth}}}}
\caption{{Data sources and analysis records. Paths are relative to the code repository.}}\label{{tab:analysis-records}}\\
\toprule
Claim & Graph & Checkpoint & Result directory & Protocol & Raw artifact \\
\midrule
\endfirsthead
\multicolumn{{6}}{{c}}{{\tablename\ \thetable\ -- continued}}\\
\toprule
Claim & Graph & Checkpoint & Result directory & Protocol & Raw artifact \\
\midrule
\endhead
\bottomrule
\endfoot
{body}
\end{{longtable}}
\endgroup
""")


def _build_macros(values: dict[str, float | int]) -> None:
    source_macros = "\n".join(
        f"\\newcommand{{\\Vtwo{source.title()}Sets}}{{{count:,}}}"
        for source, count in V2_SOURCE_COUNTS.items()
    )
    def temporal_macro(key: str, value: float | int) -> str:
        name = "".join(part.title() for part in key.split("_"))
        name = name.replace("500", "FiveHundred").replace("100", "Hundred")
        if key.endswith(("_p500", "_fisher")):
            if value < 0.001:
                mantissa, exponent = f"{value:.1e}".split("e")
                text = f"\\ensuremath{{{mantissa}\\times10^{{{int(exponent)}}}}}"
            else:
                text = f"{value:.3f}"
        elif key.endswith("_pct"):
            text = f"{value:.1f}"
        elif key.endswith("exp500"):
            text = f"{value:.2f}"
        elif float(value).is_integer():
            text = f"{int(value)}"
        else:
            text = f"{value:.1f}"
        return f"\\newcommand{{\\{name}}}{{{text}}}"

    temporal_macros = "\n".join(
        temporal_macro(key, value) for key, value in values.items() if key.startswith("temporal_")
    )
    macros = rf"""% Generated by paper.build_assets; do not edit.
\newcommand{{\LoneMeanAUC}}{{{values['l1_auc']:.4f}}}
\newcommand{{\LoneMeanAP}}{{{values['l1_ap']:.4f}}}
\newcommand{{\LoneTissueSpearman}}{{{values['l1_tissue_spearman']:.3f}}}
\newcommand{{\LoneCellSpearman}}{{{values['l1_cell_spearman']:.3f}}}
\newcommand{{\LoneGeneGOHit}}{{{values['l1_gene_go_hit50']:.3f}}}
\newcommand{{\LoneCellHit}}{{{values['l1_cell_hit50']:.3f}}}
\newcommand{{\LtwoGlobalAUC}}{{{values['l2_global_auc']:.4f}}}
\newcommand{{\LtwoGlobalAUCSD}}{{{values['l2_global_auc_sd']:.4f}}}
\newcommand{{\LtwoGlobalAP}}{{{values['l2_global_ap']:.4f}}}
\newcommand{{\LtwoContextAUC}}{{{values['l2_context_auc']:.4f}}}
\newcommand{{\LtwoContextAUCSD}}{{{values['l2_context_auc_sd']:.4f}}}
\newcommand{{\LtwoContextAP}}{{{values['l2_context_ap']:.4f}}}
\newcommand{{\ContextAccuracy}}{{{values['l2_accuracy']:.2f}}}
\newcommand{{\ContextAccuracySD}}{{{values['l2_accuracy_sd']:.2f}}}
\newcommand{{\ContextMargin}}{{{values['l2_margin']:.4f}}}
\newcommand{{\ContextMarginSD}}{{{values['l2_margin_sd']:.4f}}}
\newcommand{{\PanelSilDelta}}{{{values['panel_context_delta']:.3f}}}
\newcommand{{\HPOSilDelta}}{{{values['hpo_context_delta']:.3f}}}
\newcommand{{\FixedRepContextRecall}}{{{values['fixed_rep_context_r100']:.3f}}}
\newcommand{{\FixedRepContextRecallSD}}{{{values['fixed_rep_context_r100_sd']:.3f}}}
\newcommand{{\FixedRepGlobalRecall}}{{{values['fixed_rep_global_r100']:.3f}}}
\newcommand{{\FixedRepGlobalRecallSD}}{{{values['fixed_rep_global_r100_sd']:.3f}}}
\newcommand{{\RobustSources}}{{{values['robust_sources']}}}
\newcommand{{\NoContrastAUC}}{{{values['no_contrast_auc']:.3f}}}
\newcommand{{\VtwoSets}}{{{values['v2_sets']:,}}}
\newcommand{{\VtwoScorers}}{{{values['v2_scorers']}}}
\newcommand{{\GOContextAUC}}{{{values['go_context_auc']:.3f}}}
\newcommand{{\GOContextAUCSD}}{{{values['go_context_auc_sd']:.3f}}}
\newcommand{{\GOGlobalAUC}}{{{values['go_global_auc']:.3f}}}
\newcommand{{\GOGlobalAUCSD}}{{{values['go_global_auc_sd']:.3f}}}
\newcommand{{\GOContextRecall}}{{{values['go_context_r100']:.3f}}}
\newcommand{{\GOContextRecallSD}}{{{values['go_context_r100_sd']:.3f}}}
\newcommand{{\GOGlobalRecall}}{{{values['go_global_r100']:.3f}}}
\newcommand{{\GOGlobalRecallSD}}{{{values['go_global_r100_sd']:.3f}}}
\newcommand{{\DiscoveryContextRecall}}{{{values['discovery_context_r100']:.3f}}}
\newcommand{{\DiscoveryGlobalRecall}}{{{values['discovery_global_r100']:.3f}}}
{source_macros}
{temporal_macros}
"""
    _write(GENERATED / "results_macros.tex", macros)


def _tree_digest() -> str:
    digest = hashlib.sha256()
    for path in sorted([*GENERATED.glob("*"), *FIGURES.glob("*.pdf")]):
        digest.update(path.relative_to(paths.PAPER).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures-only", action="store_true",
                        help="Render figures from saved summaries without rebuilding tables or statistics")
    args = parser.parse_args()
    if args.figures_only:
        build_figures()
        return
    GENERATED.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    values: dict[str, float | int] = {}
    values.update(_build_level_one())
    _build_fixed_l5()
    values.update(_build_v2())
    values.update(_build_failure_tables())
    values.update(_build_temporal())
    _build_analysis_records()
    values.update(_build_replications())
    _build_analysis_tables()
    _build_macros(values)
    build_figures()
    print(f"[paper] generated assets in {paths.rel(GENERATED)}")
    print(f"[paper] deterministic digest {_tree_digest()}")


if __name__ == "__main__":
    main()
