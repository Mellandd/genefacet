"""Why the graph model trails scGPT on ClinVar: python -m experiments.analyses.variant_sources.

ClinVar gene sets in the catalog are named after their variant. Copy-number variants
("GRCh37/hg19 <band>(<chr:start-end>)x<copies>") define sets of contiguous genes,
which are positional rather than functional. This classifies ClinVar sets, counts
distinct regions, and compares scorers per stratum at the 10% seed fraction.
"""

import re
import pandas as pd

from genefacet import paths

SCORERS = ["gnn_ctx_improved_ct", "gnn_global", "gnn_ctx_wrong", "scgpt_token", "geneformer_token",
           "gene2vec", "esm2", "random"]
OUTPUT = paths.ANALYSES
CNV = re.compile(r"^GRCh3[78]/hg\d+\s+(\S+?)\((chr[\dXY]+):(\d+)-(\d+)\)(?:x(\d+))?")


def load() -> pd.DataFrame:
    cols = ["gene_set", "gene_set_name", "source", "seed_fraction_label", "candidate_pool", "seed_size",
            "scorer", "recall@100_mean", "recall@500_mean", "auroc_mean"]
    frame = pd.read_csv(paths.MULTISOURCE / "prioritization_summary.csv", usecols=cols, low_memory=False)
    return frame[frame.candidate_pool.eq("all_graph") & frame.seed_fraction_label.eq("10pct")
                 & frame.scorer.isin(SCORERS) & frame.source.isin(["clinvar", "phewas", "gwas"])]


def main():
    data = load()
    match = data.gene_set_name.str.extract(CNV)
    data["stratum"] = data.source
    is_cnv = data.source.eq("clinvar") & match[0].notna()
    data.loc[data.source.eq("clinvar"), "stratum"] = "clinvar_other"
    data.loc[is_cnv, "stratum"] = "clinvar_cnv"
    sets = data.drop_duplicates("gene_set")
    cnv = sets[sets.stratum.eq("clinvar_cnv")]
    bands = cnv.gene_set_name.str.extract(CNV)[0]
    print(f"ClinVar sets: {sets.source.eq('clinvar').sum()}, CNV-defined: {len(cnv)}, "
          f"distinct cytobands among CNVs: {bands.nunique()}")
    table = data.pivot_table(index="stratum", columns="scorer", values="recall@100_mean", aggfunc="mean")
    table.insert(0, "n_sets", sets.groupby("stratum").size())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT / "variant_sources_by_stratum.csv")
    auroc = data.pivot_table(index="stratum", columns="scorer", values="auroc_mean", aggfunc="mean")
    auroc.to_csv(OUTPUT / "variant_sources_by_stratum_auroc.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print("Recall@100\n", table.round(4))
        print("AUROC\n", auroc.round(3))
        print(sets[sets.stratum.eq("clinvar_other")].gene_set_name.head(10).tolist())


if __name__ == "__main__":
    main()
