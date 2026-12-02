"""Temporal validation on PanelApp version history: python -m experiments.temporal_retrieval.

Seeds: Green genes of each local panel at its version on the GO/GAF snapshot
date (2024-11-04, see ``panelapp_history``). Targets, fixed before running:

* ``promotion``: Green now, Amber/Red at the cutoff (association known, evidence
  matured later);
* ``discovery``: absent from the panel at the cutoff and now Green, or Amber
  with a ``promote_green`` tag (PanelApp decided to promote it).

Panel versions are pinned in ``data/resources/panelapp`` (snapshot of 2026-10-06), so
the targets do not depend on the date the script is run.
Targets outside the graph (chrX: ABCD1, FLNA) are reported and dropped.
Each method scores all genes once per panel; ranks are mid-ranks among the
non-seed genes. Per-target null: every gene with similar GO degree (±20 %, at
least ±1) that is not a seed or target and shares no specific GO term
(<= 1 % of genes) with the target, ranked by the same scores.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

from genefacet import paths
from genefacet.evaluation.references import GO3Similarity
from genefacet.evaluation.hpo_evaluation import _build_graph_arrays
from genefacet.evaluation.prioritization import build_scorers
from genefacet.evaluation.stats import benjamini_hochberg
from genefacet.evaluation.utils import load_graph, load_model


GRAPH = paths.GRAPH
CHECKPOINT = paths.PRIMARY_CKPT
OUTPUT = paths.TEMPORAL
METHODS = ["gnn_global", "gnn_ctx_terms", "gnn_ctx_improved_ct", "gnn_ctx_wrong",
           "resnik", "lin", "scgpt_token", "geneformer_token", "gene2vec", "esm2", "node2vec", "onto2vec"]
N_WRONG_DRAWS = 10  # mismatched context is random: average its metrics over draws
STATUS = {"3": "green", "2": "amber", "1": "red", "0": "red"}
SPECIFIC_FRACTION = 0.01


def panel_genes(pid, version):
    d = json.loads((paths.PANELAPP_VERSIONS / f"{pid}_v{version}.json").read_text())
    return {g["gene_data"]["gene_symbol"]: (STATUS[str(g["confidence_level"])], g.get("tags", []))
            for g in d["genes"]}


def define_sets():
    """Seeds and targets per panel from the cached PanelApp versions."""
    summary = pd.read_csv(paths.PANELAPP_SUMMARY, dtype=str)
    seeds, targets = {}, []
    for r in summary.itertuples():
        if not isinstance(r.cutoff_version, str):
            continue
        cut, now = panel_genes(r.panel_id, r.cutoff_version), panel_genes(r.panel_id, r.current_version)
        seeds[r.name] = sorted(g for g, (s, _) in cut.items() if s == "green")
        for g, (s, tags) in now.items():
            before = cut.get(g, ("absent", []))[0]
            if before == "green":
                continue
            promote_tag = any("promote_green" in t for t in tags)
            if s == "green" or (before == "absent" and s == "amber" and promote_tag):
                targets.append({"panel": r.name, "gene": g, "status_at_cutoff": before, "status_now": s,
                                "promote_green_tag": promote_tag,
                                "kind": "discovery" if before == "absent" else "promotion"})
    return seeds, pd.DataFrame(targets)


def mid_ranks(scores, genes, cand_mask):
    """Mid-rank of each gene among candidates (itself excluded); NaN scores -> NaN."""
    cs = np.sort(scores[cand_mask & np.isfinite(scores)])
    s = scores[genes]
    greater = len(cs) - np.searchsorted(cs, s, side="right")
    equal = np.searchsorted(cs, s, side="right") - np.searchsorted(cs, s, side="left")
    equal = equal - cand_mask[genes]  # do not count the gene itself
    r = 1 + greater + 0.5 * np.maximum(equal, 0)
    return np.where(np.isfinite(s), r, np.nan)


@torch.no_grad()
def main():
    global OUTPUT
    parser = argparse.ArgumentParser(description="Temporal PanelApp retrieval")
    parser.add_argument("--output", default=str(OUTPUT))
    OUTPUT = Path(parser.parse_args().output)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds, targets = define_sets()
    data = load_graph(GRAPH)
    ga = _build_graph_arrays(data.cpu())
    idx, n_genes = data.gene_to_idx, len(data.gene_to_idx)
    targets["in_graph"] = targets.gene.isin(idx)
    dropped = targets[~targets.in_graph]
    targets = targets[targets.in_graph].reset_index(drop=True)
    print(f"{len(targets)} targets in graph ({targets.kind.value_counts().to_dict()}); "
          f"dropped: {dropped.gene.tolist()}", flush=True)

    gene_terms = pd.DataFrame({"g": ga.gk_src, "t": ga.gk_dst}).groupby("g")["t"].apply(set).to_dict()
    deg = np.array([len(gene_terms.get(g, ())) for g in range(n_genes)])
    specific = set(np.where(ga.bg_term_count <= SPECIFIC_FRACTION * n_genes)[0].tolist())
    all_targets = {idx[g] for g in targets.gene}

    model = load_model(CHECKPOINT, device=device)
    scorers = build_scorers(model, data, device=device, include_random=False,
                            node2vec_path=str(paths.NODE2VEC), onto2vec_path=str(paths.ONTO2VEC),
                            extra_embedding_paths={k: str(v) for k, v in paths.EXTERNAL_EMBEDDINGS.items()})
    print("Loading GO semantic reference", flush=True)
    scorers.update(build_scorers(None, data, include_gnn=False, include_random=False,
                                 go3_sim=GO3Similarity(str(paths.GO_BASIC_OBO), str(paths.GOA_GAF))))

    rows, null_rows, score_store = [], [], {}
    for panel, tp in targets.groupby("panel"):
        seed_idx = np.array(sorted(idx[g] for g in seeds[panel] if g in idx))
        cand = np.ones(n_genes, dtype=bool)
        cand[seed_idx] = False
        n_cand = int(cand.sum())
        nulls = {}
        for t in tp.gene:
            ti = idx[t]
            tol = max(1, round(0.2 * deg[ti]))
            banned = gene_terms.get(ti, set()) & specific
            ok = cand & (np.abs(deg - deg[ti]) <= tol)
            ok[list(all_targets)] = False
            nulls[t] = np.array([g for g in np.where(ok)[0] if not (gene_terms.get(g, set()) & banned)])
        runs = []
        for method in METHODS:
            if method == "gnn_ctx_wrong":
                for d in range(N_WRONG_DRAWS):
                    scorers[method].reseed((panel, d))
                    runs.append((method, d, scorers[method].score(seed_idx).astype(float)))
            else:
                runs.append((method, 0, scorers[method].score(seed_idx).astype(float)))
        score_store[f"{panel}|seeds"] = seed_idx
        for method, draw, scores in runs:
            # Full score vectors, kept for panel-level permutation tests (experiments.temporal_stats).
            score_store[f"{panel}|{method}|{draw}"] = scores.astype(np.float32)
            for r in tp.itertuples():
                ti = idx[r.gene]
                rank = float(mid_ranks(scores, np.array([ti]), cand)[0])
                null_r = mid_ranks(scores, nulls[r.gene], cand)
                null_r = null_r[np.isfinite(null_r)]
                rows.append({
                    "panel": panel, "gene": r.gene, "kind": r.kind, "method": method, "draw": draw,
                    "n_seeds": len(seed_idx), "n_candidates": n_cand, "go_degree": int(deg[ti]),
                    "rank": rank, "top_percent": 100 * rank / n_cand,
                    "hit100": rank <= 100, "hit500": rank <= 500,
                    "n_null": len(null_r), "null_median_rank": float(np.median(null_r)),
                    "p_null": (1 + (null_r <= rank).sum()) / (1 + len(null_r)) if np.isfinite(rank) else np.nan,
                })
                null_rows.append({"panel": panel, "gene": r.gene, "method": method, "draw": draw,
                                  "null_frac_top500": float((null_r <= 500).mean())})
        for method in METHODS:
            print(f"{panel[:40]:40s} {method:20s} " + " ".join(
                f"{x['gene']}:{x['rank']:.0f}" for x in rows
                if x["panel"] == panel and x["method"] == method and x["draw"] == 0), flush=True)

    res = pd.DataFrame(rows)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUTPUT / "target_ranks.csv", index=False)
    np.savez_compressed(OUTPUT / "panel_scores.npz", **score_store)
    pd.DataFrame(null_rows).to_csv(OUTPUT / "null_top500.csv", index=False)
    targets.to_csv(OUTPUT / "targets.csv", index=False)

    # Per method and target class: hits vs random, Fisher-combined null p-values.
    summ = []
    for (method, kind, draw), d in pd.concat([res, res.assign(kind="all")]).groupby(["method", "kind", "draw"]):
        exp100 = float((100 / d.n_candidates).sum())
        exp500 = float((500 / d.n_candidates).sum())
        # Poisson-binomial tail approximated by Poisson (small per-target probabilities).
        summ.append({
            "method": method, "kind": kind, "n_targets": len(d),
            "hits100": int(d.hit100.sum()), "expected100": exp100,
            "p_hits100": float(stats.poisson.sf(d.hit100.sum() - 1, exp100)),
            "hits500": int(d.hit500.sum()), "expected500": exp500,
            "p_hits500": float(stats.poisson.sf(d.hit500.sum() - 1, exp500)),
            "median_rank": float(d["rank"].median()), "median_top_percent": float(d.top_percent.median()),
            "n_p_null_lt_0.05": int((d.p_null < 0.05).sum()),
            "fisher_p_null": float(stats.combine_pvalues(d.p_null.dropna(), method="fisher").pvalue),
        })
    # Mismatched context: mean over draws (Fisher p: median over draws).
    summ = pd.DataFrame(summ)
    agg = {c: "mean" for c in summ.columns if c not in ("method", "kind", "fisher_p_null")}
    agg["fisher_p_null"] = "median"
    summ = summ.groupby(["method", "kind"], as_index=False).agg(agg)
    summ["n_draws"] = summ.method.map(lambda m: N_WRONG_DRAWS if m == "gnn_ctx_wrong" else 1)
    summ["fisher_p_null_bh"] = np.nan
    m = summ.kind == "all"
    summ.loc[m, "fisher_p_null_bh"] = benjamini_hochberg(summ.loc[m, "fisher_p_null"].to_numpy())
    summ.to_csv(OUTPUT / "summary.csv", index=False)

    # Context vs global, paired on targets (log10 rank).
    paired = []
    mean_rank = res.groupby(["method", "panel", "gene"])["rank"].mean()  # wrong context: mean over draws
    g = mean_rank.loc["gnn_global"]
    for method in [m for m in METHODS if m != "gnn_global"]:
        c = mean_rank.loc[method]
        d = pd.concat([g, c], axis=1, keys=["glob", "m"]).dropna()
        w = stats.wilcoxon(np.log10(d.m), np.log10(d.glob))
        paired.append({"method": method, "vs": "gnn_global", "n": len(d),
                       "method_better": int((d.m < d.glob).sum()),
                       "median_log10_ratio": float(np.median(np.log10(d.m / d.glob))),
                       "wilcoxon_p": float(w.pvalue)})
    pd.DataFrame(paired).to_csv(OUTPUT / "paired_vs_global.csv", index=False)

    (OUTPUT / "metadata.json").write_text(json.dumps({
        "graph": paths.rel(GRAPH), "checkpoint": paths.rel(CHECKPOINT),
        "cutoff": "2024-11-04 (GAF snapshot)", "panel_history": paths.rel(paths.PANELAPP_DIR),
        "seeds": "Green gene entities at the cutoff version, in graph",
        "targets": "promotion: Green now, Amber/Red at cutoff; discovery: absent at cutoff and now "
                   "Green or Amber with a promote_green tag",
        "dropped_targets_not_in_graph": dropped.gene.tolist(),
        "candidates": "all graph genes except the panel's seeds", "rank": "mid-rank, ties split",
        "null": f"GO degree ±20% (>= ±1), not seed/target, no shared GO term annotated to <= "
                f"{SPECIFIC_FRACTION:.0%} of genes with the target; p = (1 + #null rank <= target) / (1 + n)",
        "hits_test": "Poisson approximation of the number of hits under uniform random ranking",
        "methods": METHODS, "n_wrong_draws": N_WRONG_DRAWS,
        "external_embeddings": {k: paths.rel(v) for k, v in
                                {**paths.EXTERNAL_EMBEDDINGS, "node2vec": paths.NODE2VEC,
                                 "onto2vec": paths.ONTO2VEC}.items()},
        "device": device,
    }, indent=2) + "\n")
    print(summ.to_string(index=False))
    print(pd.DataFrame(paired).to_string(index=False))


if __name__ == "__main__":
    main()
