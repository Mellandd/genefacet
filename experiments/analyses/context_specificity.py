"""Context-specific vs head-transformation gain in the multi-source benchmark: python -m experiments.analyses.context_specificity.

Splits the improvement of IC-ORA+cell type over the global backbone into the part
reached by mismatched context (a context-independent effect of the head) and the
remainder (query-specific context), by source and by number of seeds.
"""

import numpy as np
import pandas as pd

from genefacet import paths

SCORERS = ["gnn_global", "gnn_ctx_wrong", "gnn_ctx_improved_ct", "gnn_ctx_terms"]
OUTPUT = paths.ANALYSES
METRICS = ["recall@100_mean", "recall@500_mean", "ndcg@100_mean", "auroc_mean"]
SEED_BINS = [(2, 2), (3, 3), (4, 5), (6, 10), (11, 20), (21, 50)]


def load() -> pd.DataFrame:
    cols = ["gene_set", "source", "seed_fraction_label", "candidate_pool", "seed_size", "scorer", *METRICS]
    frame = pd.read_csv(paths.MULTISOURCE / "prioritization_summary.csv", usecols=cols, low_memory=False)
    return frame[frame.candidate_pool.eq("all_graph") & frame.seed_fraction_label.eq("10pct")
                 & frame.scorer.isin(SCORERS)]


def seed_bin(n: int) -> str:
    for lo, hi in SEED_BINS:
        if lo <= n <= hi:
            return f"{lo}" if lo == hi else f"{lo}-{hi}"
    return ">50"


def decompose(wide: pd.DataFrame, metric: str) -> dict:
    g, w, c = (wide[(s, metric)] for s in ("gnn_global", "gnn_ctx_wrong", "gnn_ctx_improved_ct"))
    total, specific = c.mean() - g.mean(), c.mean() - w.mean()
    rng = np.random.default_rng(0)
    diff = (c - w).to_numpy()
    boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(1000)]
    return {"n_sets": len(wide), "global": g.mean(), "mismatched": w.mean(), "context": c.mean(),
            "gain_total": total, "gain_context_specific": specific,
            "specific_ci_low": np.quantile(boot, 0.025), "specific_ci_high": np.quantile(boot, 0.975),
            "share_specific": specific / total if abs(total) > 1e-12 else np.nan,
            "go_only_coverage": wide[("gnn_ctx_terms", "recall@100_mean")].notna().mean()}


def main():
    data = load()
    wide = data.pivot_table(index=["gene_set", "source", "seed_size"], columns="scorer", values=METRICS)
    wide.columns = wide.columns.swaplevel()
    wide = wide.reset_index()
    wide["seed_bin"] = wide["seed_size"].map(seed_bin)
    rows = []
    for metric in ["recall@100_mean", "ndcg@100_mean"]:
        for source, group in [("all", wide), *wide.groupby("source")]:
            rows.append({"metric": metric, "source": source, "seed_bin": "all", **decompose(group, metric)})
            for sbin, sub in group.groupby("seed_bin"):
                rows.append({"metric": metric, "source": source, "seed_bin": sbin, **decompose(sub, metric)})
    out = pd.DataFrame(rows)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT / "context_specificity_by_seed.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(out[out.seed_bin.eq("all")].round(4).to_string(index=False))
        print(out[out.source.eq("all")].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
