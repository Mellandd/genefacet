"""GO-semantic references on the source-balanced subset: python -m experiments.analyses.balanced_semantic.

On the 314 source-balanced sets (identical splits for every scorer), compares
Resnik/Lin with the contextual pipeline, its backbone, the mismatched control and
the external embeddings, and reports source means and paired context-vs-reference
differences.
"""

import pandas as pd
from scipy import stats

from genefacet import paths

OUTPUT = paths.ANALYSES
KEY = ["gene_set", "seed_size", "repeat"]
METRICS = ["recall@100", "recall@500", "auroc"]
EXTERNAL = ["scgpt_token", "geneformer_token", "gene2vec", "esm2"]
FOCUS = "gnn_ctx_improved_ct"


def main():
    raw = pd.read_csv(paths.BALANCED / "prioritization_raw.csv")
    raw = raw[raw.candidate_pool.eq("all_graph") & raw.seed_fraction_label.eq("10pct")]
    splits = raw[KEY].drop_duplicates()
    scorers = [FOCUS, "gnn_global", "gnn_ctx_wrong", "resnik", "lin", *EXTERNAL]
    rows = raw[raw.scorer.isin(scorers)][["source", "scorer", *KEY, *METRICS]]
    n_splits = rows.groupby("scorer").size()
    assert (n_splits == len(splits)).all(), n_splits  # every scorer covers every split
    per_set = rows.groupby(["source", "scorer", "gene_set"], as_index=False)[METRICS].mean()

    means = per_set.pivot_table(index="source", columns="scorer", values="recall@100")
    means.loc["all (source-weighted)"] = means.mean()
    paired = []
    for source, group in [("all", per_set), *per_set.groupby("source")]:
        wide = group.pivot_table(index="gene_set", columns="scorer", values="recall@100")
        for ref in ("resnik", "lin", "scgpt_token"):
            d = wide[FOCUS] - wide[ref]
            nz = d[d != 0]
            p = stats.wilcoxon(nz).pvalue if len(nz) > 5 else float("nan")
            paired.append({"source": source, "reference": ref, "n_sets": len(d), "context_mean": wide[FOCUS].mean(),
                           "reference_mean": wide[ref].mean(), "delta": d.mean(), "context_wins": int((d > 0).sum()),
                           "reference_wins": int((d < 0).sum()), "wilcoxon_p": p})
    paired = pd.DataFrame(paired)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    means.to_csv(OUTPUT / "balanced_semantic_recall100.csv")
    paired.to_csv(OUTPUT / "balanced_semantic_paired.csv", index=False)
    auroc = per_set.pivot_table(index="source", columns="scorer", values="auroc")
    auroc.to_csv(OUTPUT / "balanced_semantic_auroc.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print("Recall@100\n", means.round(3))
        print("AUROC\n", auroc.round(3))
        print(paired.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
