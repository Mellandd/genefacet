"""Panel-aware statistics for the PanelApp temporal test: python -m experiments.temporal_stats.

Reads the score vectors saved by experiments.temporal_retrieval and replaces the
independence-based tests (Poisson tail for top-500 hits, Fisher over targets):

* ``perm_p500``: permutation test for the number of targets in the top 500. Each
  target is replaced by a random gene from its own GO-degree-matched null pool (as in
  the per-target null), ranked by the same panel score vector.
* Panel level: per panel, the mean log10 mid-rank of its targets is compared with the
  same statistic for degree-matched replacements; panels are the independent units
  (7 queries). Reported as the number of panels with p < 0.05 and a Fisher
  combination over panels, plus a sign test on panels beating the null median.

Mismatched context: statistics per random draw, summarised by the median over draws.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from experiments.temporal_retrieval import SPECIFIC_FRACTION, mid_ranks
from genefacet import paths
from genefacet.evaluation.hpo_evaluation import _build_graph_arrays
from genefacet.evaluation.utils import load_graph

N_PERM = 10_000


def null_pools(targets: pd.DataFrame, seeds: dict, ga, gene_to_idx: dict) -> dict:
    """Per-target GO-degree-matched null genes, as in experiments.temporal_retrieval."""
    n_genes = len(gene_to_idx)
    gene_terms = pd.DataFrame({"g": ga.gk_src, "t": ga.gk_dst}).groupby("g")["t"].apply(set).to_dict()
    deg = np.array([len(gene_terms.get(g, ())) for g in range(n_genes)])
    specific = set(np.where(ga.bg_term_count <= SPECIFIC_FRACTION * n_genes)[0].tolist())
    all_targets = [gene_to_idx[g] for g in targets.gene]
    pools = {}
    for r in targets.itertuples():
        cand = np.ones(n_genes, dtype=bool)
        cand[seeds[r.panel]] = False
        ti = gene_to_idx[r.gene]
        tol = max(1, round(0.2 * deg[ti]))
        banned = gene_terms.get(ti, set()) & specific
        ok = cand & (np.abs(deg - deg[ti]) <= tol)
        ok[all_targets] = False
        pools[(r.panel, r.gene)] = np.array([g for g in np.where(ok)[0] if not (gene_terms.get(g, set()) & banned)])
    return pools


def method_stats(scores: dict, targets: pd.DataFrame, seeds: dict, pools: dict, gene_to_idx: dict,
                 n_genes: int, rng: np.random.Generator) -> dict:
    hits_obs, hits_null = 0, np.zeros(N_PERM)
    panel_p, panel_better = [], []
    for panel, tp in targets.groupby("panel"):
        s = scores[panel]
        cand = np.ones(n_genes, dtype=bool)
        cand[seeds[panel]] = False
        obs = mid_ranks(s, np.array([gene_to_idx[g] for g in tp.gene]), cand)
        null = np.column_stack([
            mid_ranks(s, rng.choice(pools[(panel, g)], N_PERM), cand) for g in tp.gene
        ])  # [N_PERM, n_targets]
        hits_obs += int((obs <= 500).sum())
        hits_null += (null <= 500).sum(1)
        stat_obs = np.log10(obs).mean()
        stat_null = np.log10(null).mean(1)
        panel_p.append((1 + (stat_null <= stat_obs).sum()) / (1 + N_PERM))
        panel_better.append(stat_obs < np.median(stat_null))
    n_better = int(sum(panel_better))
    return {
        "hits500": hits_obs, "null_mean_hits500": hits_null.mean(),
        "perm_p500": (1 + (hits_null >= hits_obs).sum()) / (1 + N_PERM),
        "n_panels": len(panel_p), "panels_p_lt_0.05": int(sum(p < 0.05 for p in panel_p)),
        "panel_fisher_p": stats.combine_pvalues(panel_p, method="fisher").pvalue,
        "panels_beating_null_median": n_better,
        "panel_sign_test_p": stats.binomtest(n_better, len(panel_p), 0.5, alternative="greater").pvalue,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--temporal-dir", default=str(paths.TEMPORAL))
    args = p.parse_args()
    tdir = Path(args.temporal_dir)

    data = load_graph(paths.GRAPH)
    ga = _build_graph_arrays(data.cpu())
    gene_to_idx, n_genes = data.gene_to_idx, len(data.gene_to_idx)
    targets = pd.read_csv(tdir / "targets.csv")
    store = np.load(tdir / "panel_scores.npz")
    seeds = {p: store[f"{p}|seeds"] for p in targets.panel.unique()}
    pools = null_pools(targets, seeds, ga, gene_to_idx)

    runs: dict[tuple[str, int], dict] = {}
    for key in store.files:
        panel, *rest = key.split("|")
        if rest == ["seeds"] or panel not in seeds:
            continue
        method, draw = rest[0], int(rest[1])
        runs.setdefault((method, draw), {})[panel] = store[key]

    rows = []
    for (method, draw), scores in sorted(runs.items()):
        rng = np.random.default_rng(12345)  # same null draws for every method
        rows.append({"method": method, "draw": draw,
                     **method_stats(scores, targets, seeds, pools, gene_to_idx, n_genes, rng)})
    per_draw = pd.DataFrame(rows)
    out = per_draw.groupby("method").median(numeric_only=True).drop(columns="draw")
    out["n_draws"] = per_draw.groupby("method").size()
    out.to_csv(tdir / "panel_stats.csv")
    per_draw.to_csv(tdir / "panel_stats_per_draw.csv", index=False)
    with pd.option_context("display.width", 220):
        print(out.sort_values("perm_p500").round(4))


if __name__ == "__main__":
    main()
