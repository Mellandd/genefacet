"""Query-builder sensitivity and reference-coverage checks: python -m experiments.analyses.query_builder --mode {thresholds,coverage}.

``--mode thresholds`` varies one IC-ORA+cell type setting at a time around the
default (15 terms, q <= 0.05, terms with <= 2,000 genes, cell types with
enrichment >= 1.2, 5 cell types) and reruns retrieval on the 14 Genomics England
panels (5/10/20 seeds) and the 314-set source-balanced sample (10% seeds), with the
same splits as the paper.

``--mode coverage`` restricts the same benchmarks to genes covered by every
external embedding: gene sets keep only covered genes and uncovered candidates are
ranked last for every scorer, so zero-filled vectors no longer affect any method.

Runs on CPU (the head is cheap on cached backbone embeddings).
"""

import argparse
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from genefacet import paths
from genefacet.evaluation.gene_sets import catalog_to_gene_sets, legacy_sources_to_gene_sets, load_catalog
from genefacet.evaluation.hpo_evaluation import _build_graph_arrays, _top_celltypes
from genefacet.evaluation.prioritization import (
    EmbeddingScorer, SplitPlan, _ora_terms_ic_weighted, build_scorers, prioritization_evaluation,
)
from genefacet.evaluation.utils import contextual_from_precomputed, load_graph, load_model

GRAPH = paths.GRAPH
CHECKPOINT = paths.PRIMARY_CKPT
PANELS = paths.PANELS_DIR
CATALOG = paths.CATALOG
EXTERNAL = {name: paths.EXTERNAL_EMBEDDINGS[name] for name in ("scgpt", "geneformer", "gene2vec", "esm2")}
OUTPUT = paths.ANALYSES
DEFAULT = {"max_terms": 15, "fdr": 0.05, "max_bg": 2000, "ct_fold": 1.2, "n_ct": 5}
VARIATIONS = {
    "max_terms": [5, 10, 25],
    "fdr": [0.01, 0.10],
    "max_bg": [500, 1000, 5000, 10**9],
    "ct_fold": [1.1, 1.5],
    "n_ct": [0, 3, 10],
}


@dataclass
class BuilderScorer:
    """IC-ORA+cell type contextual scorer with configurable selection settings."""

    name: str
    model: object
    h_dict: dict
    ga: object
    params: dict = field(default_factory=lambda: dict(DEFAULT))
    needs_symbols: bool = False

    @torch.no_grad()
    def score(self, seed_idx: np.ndarray) -> np.ndarray:
        p = self.params
        terms = _ora_terms_ic_weighted(seed_idx, self.ga, p["fdr"], max_terms=p["max_terms"], max_bg_genes=p["max_bg"])
        ct = _top_celltypes(seed_idx, self.ga, p["n_ct"], min_fold=p["ct_fold"])
        if len(terms) == 0 and len(ct) == 0:
            return np.full(self.ga.n_genes, np.nan, dtype=np.float32)
        h = contextual_from_precomputed(
            self.model, self.h_dict, torch.empty(0, dtype=torch.long), torch.from_numpy(terms).long(),
            gene_idx=None, celltypes=torch.from_numpy(ct).long() if len(ct) else None,
        )
        centroid = F.normalize(h[torch.from_numpy(seed_idx).long()].mean(0, keepdim=True), dim=-1)
        return (F.normalize(h, dim=-1) @ centroid.T).squeeze(-1).numpy()


@dataclass
class MaskedScorer:
    """Ranks genes outside ``covered`` last (NaN) for any wrapped scorer."""

    name: str
    inner: object
    covered: np.ndarray
    needs_symbols: bool = False

    def reseed(self, key):
        if hasattr(self.inner, "reseed"):
            self.inner.reseed(key)

    def score(self, seed_idx):
        s = np.asarray(self.inner.score(seed_idx), dtype=np.float64).copy()
        s[~self.covered] = np.nan
        return s


def benchmarks(data):
    panels, panel_meta = legacy_sources_to_gene_sets(
        sources=("panels",), data=data, panels_dir=PANELS, hpo_path=None, hpo_n=0, hpo_min_genes=5)
    catalog = load_catalog(CATALOG, max_per_source=50, sample_seed=12345)
    balanced, balanced_meta = catalog_to_gene_sets(catalog)
    return {
        "panels": dict(gene_sets=panels, gene_set_metadata=panel_meta, seed_sizes=(5, 10, 20), n_repeats=10),
        "balanced": dict(gene_sets=balanced, gene_set_metadata=balanced_meta,
                         split_plan=SplitPlan(seed_fractions=(0.10,)), n_repeats=5),
    }


def run(data, scorers, bench):
    frames = []
    for name, spec in bench.items():
        df = prioritization_evaluation(data=data, scorers=scorers, min_held_out=2, base_seed=12345,
                                       verbose=False, **spec)
        frames.append(df.assign(benchmark=name))
    return pd.concat(frames, ignore_index=True)


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    per_set = raw.groupby(["benchmark", "scorer", "seed_size", "source", "gene_set"], as_index=False)[
        ["recall@100", "recall@500", "auroc"]].mean()
    # Panels: mean over panels per seed size; balanced: mean over sources of set means.
    panels = per_set[per_set.benchmark.eq("panels")].groupby(["benchmark", "scorer", "seed_size"])[
        ["recall@100", "recall@500", "auroc"]].mean().reset_index()
    bal = per_set[per_set.benchmark.eq("balanced")].groupby(["benchmark", "scorer", "source"])[
        ["recall@100", "recall@500", "auroc"]].mean().groupby(["benchmark", "scorer"]).mean().reset_index()
    return pd.concat([panels, bal.assign(seed_size="10%")], ignore_index=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", choices=["thresholds", "coverage"], required=True)
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    torch.set_num_threads(args.threads)

    data = load_graph(GRAPH)
    ga = _build_graph_arrays(data.cpu())
    model = load_model(CHECKPOINT, device="cpu").eval()
    with torch.no_grad():
        h_dict = {k: v.detach() for k, v in model.encode_global(data).items()}
    bench = benchmarks(data)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    if args.mode == "thresholds":
        scorers = {"default": BuilderScorer("default", model, h_dict, ga)}
        for key, values in VARIATIONS.items():
            for value in values:
                name = f"{key}={value}"
                scorers[name] = BuilderScorer(name, model, h_dict, ga, {**DEFAULT, key: value})
        raw = run(data, scorers, bench)
        out = summarize(raw)
        out.to_csv(OUTPUT / "query_builder_sensitivity.csv", index=False)
    else:
        base = build_scorers(model, data, h_dict=h_dict, ga=ga, include_random=False, device="cpu",
                             extra_embedding_paths={k: str(v) for k, v in EXTERNAL.items()}, verbose=False)
        keep = ["gnn_global", "gnn_ctx_improved_ct", "gnn_ctx_wrong", "scgpt_token", "geneformer_token",
                "gene2vec", "esm2"]
        covered = np.ones(ga.n_genes, dtype=bool)
        for name in ("scgpt_token", "geneformer_token", "gene2vec", "esm2"):
            emb = base[name].emb if isinstance(base[name], EmbeddingScorer) else None
            covered &= (emb.abs().sum(1) > 0).numpy()
        idx_to_gene = {v: k for k, v in data.gene_to_idx.items()}
        covered_symbols = {idx_to_gene[i] for i in np.where(covered)[0]}
        print(f"genes covered by every external embedding: {int(covered.sum())} of {ga.n_genes}")
        for spec in bench.values():
            spec["gene_sets"] = {k: [g for g in v if g in covered_symbols] for k, v in spec["gene_sets"].items()}
        scorers = {name: MaskedScorer(name, base[name], covered) for name in keep}
        raw = run(data, scorers, bench)
        out = summarize(raw)
        out.to_csv(OUTPUT / "coverage_intersection.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(out.pivot_table(index="scorer", columns=["benchmark", "seed_size"], values="recall@100").round(4))


if __name__ == "__main__":
    main()
