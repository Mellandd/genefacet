"""Panel retrieval on the panels evaluable at every seed size: python -m experiments.analyses.panel_composition.

At 20 seeds only panels with enough genes remain, so means over "all evaluable
panels" mix different panels across seed sizes. This reports panel counts and
held-out sizes per seed size, and means over the panels evaluable at every size.
"""

import pandas as pd

from genefacet import paths

PRIMARY = paths.PANEL_RETRIEVAL / "prioritization_raw.csv"
REPLICATIONS = {seed: paths.REPLICATIONS / f"seed{seed}" / "panels" / "prioritization_raw.csv"
                for seed in (1, 2, 3)}
OUTPUT = paths.ANALYSES
METRICS = ["recall@100", "recall@500", "auroc"]


def panel_means(raw: pd.DataFrame) -> pd.DataFrame:
    """Mean over repeats within panel, as in the paper tables."""
    return raw.groupby(["scorer", "seed_size", "gene_set"], as_index=False)[METRICS + ["n_held_out"]].mean()


def summarize(per_panel: pd.DataFrame, panels: set[str] | None, label: str) -> pd.DataFrame:
    sub = per_panel if panels is None else per_panel[per_panel.gene_set.isin(panels)]
    out = sub.groupby(["scorer", "seed_size"]).agg(
        n_panels=("gene_set", "nunique"), min_held_out=("n_held_out", "min"),
        median_held_out=("n_held_out", "median"), **{m: (m, "mean") for m in METRICS}).reset_index()
    return out.assign(panel_set=label)


def main():
    primary = panel_means(pd.read_csv(PRIMARY))
    common = set.intersection(*(set(g.gene_set) for _, g in primary.groupby("seed_size")))
    tables = [summarize(primary, None, "all evaluable").assign(checkpoint="primary"),
              summarize(primary, common, f"common {len(common)}").assign(checkpoint="primary")]
    for seed, path in REPLICATIONS.items():
        rep = panel_means(pd.read_csv(path))
        tables += [summarize(rep, None, "all evaluable").assign(checkpoint=f"seed{seed}"),
                   summarize(rep, common, f"common {len(common)}").assign(checkpoint=f"seed{seed}")]
    out = pd.concat(tables, ignore_index=True)
    reps = out[out.checkpoint.str.startswith("seed")]
    across = reps.groupby(["panel_set", "scorer", "seed_size"])[METRICS].agg(["mean", "std"])
    across.columns = [f"{m}_{s}" for m, s in across.columns]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT / "panel_composition_by_seed.csv", index=False)
    across.reset_index().to_csv(OUTPUT / "panel_composition_across_seeds.csv", index=False)
    print("Panels evaluable at every seed size:", sorted(common))
    focus = ["gnn_ctx_improved_ct", "gnn_ctx_wrong", "gnn_global", "scgpt_token", "geneformer_token", "resnik", "lin"]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        p = out[(out.checkpoint == "primary") & out.scorer.isin(focus)]
        print(p.pivot_table(index=["panel_set", "scorer"], columns="seed_size", values="recall@100").round(3))
        print(p[p.scorer == "gnn_global"][["panel_set", "seed_size", "n_panels", "min_held_out", "median_held_out"]])
        print(across.round(3))


if __name__ == "__main__":
    main()
