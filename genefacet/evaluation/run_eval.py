"""Evaluate a GeneFacet checkpoint: python -m genefacet.evaluation.run_eval.

Sections (each can be skipped):

* Level 1 (``--skip-global``): backbone diagnostics on the training graph --
  observed-edge discrimination, expression ranking, neighbourhood recovery.
* Level 2 (``--skip-contextual``): context separation and matched-context
  discrimination over sampled phase-2-style contexts.
* Level 3 (``--skip-panels``): context-composition test on Genomics England panels.
* Level 4 (``--hpo FILE``): context-composition test on HPO phenotypes.
* Level 5 (``--skip-prioritization``): seed-to-held-out gene-set retrieval, on
  the panels with fixed seed sizes (``--prio-seed-sizes``) or on the gene-set
  catalog with a seed fraction (``--prio-gene-set-catalog``).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from typing import Dict

import numpy as np
import torch

from genefacet import paths

from .contextual_metrics import discrimination_eval, separation_eval
from .global_metrics import celltype_expression_ranking_eval, expression_ranking_eval, link_prediction_eval, neighborhood_eval
from .hpo_evaluation import describe_hpo_contexts, hpo_evaluation, load_hpo_phenotypes, select_diverse_phenotypes
from .panel_evaluation import describe_panel_contexts, panel_evaluation
from .utils import load_graph, load_model, load_panels

def _resolve(path_str: str) -> Path:
    return Path(path_str)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a GeneFacet checkpoint.")
    p.add_argument("--checkpoint", type=str, default=str(paths.PRIMARY_CKPT))
    p.add_argument("--data", type=str, default=str(paths.GRAPH))
    p.add_argument("--panels", type=str, default=str(paths.PANELS_DIR))
    p.add_argument("--output", type=str, required=True)
    p.add_argument(
        "--device", type=str, default="auto", choices=["auto", "cpu", "cuda"]
    )
    p.add_argument(
        "--eval-seed", type=int, default=0,
        help="Seed for stochastic evaluation sampling; fixed across checkpoints by default.",
    )
    p.add_argument("--skip-global", action="store_true")
    p.add_argument("--skip-contextual", action="store_true")
    p.add_argument("--skip-panels", action="store_true")
    p.add_argument(
        "--hpo",
        type=str,
        default=None,
        metavar="FILE",
        help="Path to HPO phenotype_to_genes.txt. Enables Level 4 HPO phenotype evaluation.",
    )
    p.add_argument("--hpo-n", type=int, default=60, help="Number of diverse HPO phenotypes to evaluate.")
    p.add_argument("--hpo-min-genes", type=int, default=10, help="Min genes in graph per HPO phenotype.")
    p.add_argument("--hpo-fdr", type=float, default=0.05, help="FDR threshold for GO overrepresentation analysis.")
    p.add_argument("--n-contexts", type=int, default=100)
    p.add_argument("--node2vec", type=str, default=str(paths.NODE2VEC))
    p.add_argument("--onto2vec", type=str, default=str(paths.ONTO2VEC))
    p.add_argument("--obo", type=str, default=str(paths.GO_BASIC_OBO))
    p.add_argument("--gaf", type=str, default=str(paths.GOA_GAF))
    p.add_argument("--skip-semantic", action="store_true", help="Skip the Resnik/Lin references.")
    p.add_argument(
        "--extra-embeddings",
        type=str,
        default=",".join(f"{name}:{path}" for name, path in paths.EXTERNAL_EMBEDDINGS.items()),
        metavar="NAME:PATH[,NAME:PATH,...]",
        help="External gene embeddings scored by seed centroid in Level 5 (default: Gene2Vec, ESM-2, Geneformer, scGPT).",
    )
    # Level 5 — Gene prioritization
    p.add_argument("--skip-prioritization", action="store_true", help="Skip Level 5 (gene prioritization).")
    p.add_argument(
        "--prio-gene-set-catalog",
        type=str,
        default=None,
        help="Directory containing normalized gene_sets.csv and gene_set_members.csv.",
    )
    p.add_argument(
        "--prio-seed-sizes", type=str, default=None,
        help="Legacy comma-separated fixed seed sizes. If omitted, adaptive fractions are used.",
    )
    p.add_argument(
        "--prio-seed-fractions", type=str, default="0.10",
        help="Adaptive seed fractions used when --prio-seed-sizes is omitted.",
    )
    p.add_argument("--prio-min-seed", type=int, default=2)
    p.add_argument("--prio-max-seed", type=int, default=50)
    p.add_argument("--prio-n-repeats", type=int, default=10)
    p.add_argument(
        "--prio-sources", type=str, default="panels",
        help="Legacy comma-separated gene set sources for prioritization: panels[,hpo]. Ignored when a catalog is provided.",
    )
    p.add_argument(
        "--prio-candidate-pools", type=str, default="all_graph",
        help="Comma-separated pools: all_graph,eval_universe,source_universe.",
    )
    p.add_argument(
        "--prio-scorers", type=str, default=None,
        help="Optional comma-separated subset of prioritization scorers, e.g. random,gnn_global.",
    )
    p.add_argument("--prio-max-gene-sets", type=int, default=None, help="Optional smoke-test cap for Level 5 gene sets.")
    p.add_argument(
        "--prio-max-per-source", type=int, default=None,
        help="Deterministically sample at most this many gene sets per catalog source.",
    )
    p.add_argument("--prio-base-seed", type=int, default=12345)
    p.add_argument("--prio-min-held-out", type=int, default=2)
    p.add_argument(
        "--prio-flush-every-sets",
        type=int,
        default=100,
        help="Flush Level 5 raw CSV every N gene sets to limit memory and preserve partial progress.",
    )
    return p.parse_args()


def _parse_extra_embeddings(raw: str | None) -> Dict[str, str]:
    """Parse ``name1:path1,name2:path2`` into ``{name: path}``."""
    if not raw:
        return {}
    result: Dict[str, str] = {}
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        if ":" not in token:
            print(f"  [warn] --extra-embeddings: skipping malformed token '{token}' (expected name:path)")
            continue
        name, path = token.split(":", 1)
        result[name.strip()] = path.strip()
    return result


def _parse_str_tuple(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return tuple()
    return tuple(token.strip() for token in raw.split(",") if token.strip())


def _parse_int_tuple(raw: str | None) -> tuple[int, ...] | None:
    values = _parse_str_tuple(raw)
    return tuple(int(x) for x in values) if values else None


def _parse_float_tuple(raw: str | None) -> tuple[float, ...]:
    values = _parse_str_tuple(raw)
    return tuple(float(x) for x in values) if values else tuple()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.eval_seed)
    np.random.seed(args.eval_seed)
    selected = None  # HPO phenotypes, set in Level 4 block

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    data_path = _resolve(args.data)
    ckpt_path = _resolve(args.checkpoint)
    panel_dir = _resolve(args.panels)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    extra_emb_paths = _parse_extra_embeddings(args.extra_embeddings)
    if extra_emb_paths:
        print(f"[extra-embeddings] {list(extra_emb_paths.keys())}")

    print(f"[load] graph: {data_path}")
    data = load_graph(data_path, device="cpu")

    print(f"[load] checkpoint: {ckpt_path}")
    model = load_model(ckpt_path, cfg=None, device=device)

    all_results: dict = {}

    # ==================================================================
    # Level 1 — Global metrics
    # ==================================================================
    if not args.skip_global:
        print("\n" + "=" * 60)
        print("LEVEL 1 — Global Embedding Evaluation")
        print("=" * 60)

        t0 = time.time()
        with torch.no_grad():
            data_dev = data.to(device)
            h_dict = model.encode_global(data_dev)

        # Prepare collapsed edge_index_dict
        x_dict, edge_index_dict, edge_attr_dict = model.prepare_graph(data)
        edge_index_dict = {k: v.to(device) for k, v in edge_index_dict.items()}
        num_nodes_dict = {nt: int(data[nt].num_nodes) for nt in data.node_types}

        # Link prediction (sparse edges only: gene-term, term-term)
        print("  [link prediction — sparse edges]")
        lp_results = link_prediction_eval(
            h_dict, edge_index_dict, num_nodes_dict
        )
        for key, metrics in lp_results.items():
            print(f"    {key}: AUC={metrics['auc']:.4f}  AP={metrics['ap']:.4f}")
        all_results["link_prediction"] = lp_results

        # Gene-tissue expression ranking (replaces link pred for dense bipartite)
        print("  [gene-tissue expression ranking]")
        gt_store = data["gene", "expressed_in", "tissue"]
        expr_results = expression_ranking_eval(
            h_dict,
            gt_store.edge_index.to(device),
            gt_store.edge_weight.to(device),
            num_genes=num_nodes_dict["gene"],
            num_tissues=num_nodes_dict["tissue"],
        )
        parts = "  ".join(f"{k}={v:.4f}" for k, v in expr_results.items())
        print(f"    {parts}")
        all_results["expression_ranking"] = expr_results

        # Gene-cell_type expression ranking (sparse single-cell data)
        if "cell_type" in data.node_types:
            print("  [gene-cell_type expression ranking]")
            gct_store = data["gene", "expressed_in", "cell_type"]
            ct_expr_results = celltype_expression_ranking_eval(
                h_dict,
                gct_store.edge_index.to(device),
                gct_store.edge_weight.to(device),
                num_genes=num_nodes_dict["gene"],
                num_celltypes=num_nodes_dict["cell_type"],
            )
            if ct_expr_results:
                parts = "  ".join(f"{k}={v:.4f}" for k, v in ct_expr_results.items())
                print(f"    {parts}")
                all_results["celltype_expression_ranking"] = ct_expr_results

        # Neighbourhood preservation
        print("  [neighbourhood preservation]")
        nb_results = neighborhood_eval(h_dict, edge_index_dict)
        for key, metrics in nb_results.items():
            parts = "  ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            print(f"    {key}: {parts}")
        all_results["neighbourhood"] = nb_results

        print(f"  [done] Level 1 in {time.time() - t0:.1f}s")

    # ==================================================================
    # Level 2 — Contextual metrics
    # ==================================================================
    if not args.skip_contextual:
        print("\n" + "=" * 60)
        print("LEVEL 2 — Contextual Head Evaluation")
        print("=" * 60)

        n_ctx = args.n_contexts

        # Test 1 — Separation
        print(f"  [test 1: separation] ({n_ctx} contexts)")
        t0 = time.time()
        sep = separation_eval(model, data, n_contexts=n_ctx, device=device)
        print(
            f"    AUC  global={sep['auc_global_mean']:.4f}±{sep['auc_global_std']:.4f}"
            f"  ctx={sep['auc_contextual_mean']:.4f}±{sep['auc_contextual_std']:.4f}"
        )
        print(
            f"    AP   global={sep['ap_global_mean']:.4f}±{sep['ap_global_std']:.4f}"
            f"  ctx={sep['ap_contextual_mean']:.4f}±{sep['ap_contextual_std']:.4f}"
        )
        all_results["separation"] = sep
        print(f"    [{time.time() - t0:.1f}s]")

        # Test 2 — Discrimination
        print(f"  [test 2: discrimination] ({n_ctx} contexts)")
        t0 = time.time()
        disc = discrimination_eval(model, data, n_contexts=n_ctx, device=device)
        print(
            f"    accuracy={disc['accuracy']:.4f}  "
            f"mean_margin={disc['mean_margin']:.4f}"
        )
        all_results["discrimination"] = disc
        print(f"    [{time.time() - t0:.1f}s]")

    # ==================================================================
    # Level 3 — Panel evaluation
    # ==================================================================
    if not args.skip_panels:
        print("\n" + "=" * 60)
        print("LEVEL 3 — Genomics England Panel Evaluation")
        print("=" * 60)

        t0 = time.time()
        df_panels = panel_evaluation(model, data, str(panel_dir), device=device)

        if not df_panels.empty:
            # Print summary table
            cols = [
                "panel", "n_genes_in_graph",
                "ratio_global",
                "ratio_ctx_tis", "ratio_ctx_ct", "ratio_ctx_terms",
                "ratio_ctx_combined", "ratio_ctx_terms_ct", "ratio_ctx_combined_ct", "ratio_ctx_tis_ct",
                "ratio_neg_mean", "ratio_neg_std",
                "silhouette_global",
                "silhouette_ctx_tis", "silhouette_ctx_ct", "silhouette_ctx_terms",
                "silhouette_ctx_combined", "silhouette_ctx_terms_ct", "silhouette_ctx_combined_ct", "silhouette_ctx_tis_ct",
                "silhouette_neg_mean", "silhouette_neg_std",
            ]
            print(df_panels[[c for c in cols if c in df_panels.columns]].to_string(
                index=False, float_format="%.3f"
            ))

            # Averages
            for metric in [
                "ratio_global",
                "ratio_ctx_tis", "ratio_ctx_ct", "ratio_ctx_terms",
                "ratio_ctx_combined", "ratio_ctx_terms_ct", "ratio_ctx_combined_ct", "ratio_ctx_tis_ct",
                "ratio_neg_mean",
                "silhouette_global",
                "silhouette_ctx_tis", "silhouette_ctx_ct", "silhouette_ctx_terms",
                "silhouette_ctx_combined", "silhouette_ctx_terms_ct", "silhouette_ctx_combined_ct", "silhouette_ctx_tis_ct",
                "silhouette_neg_mean",
            ]:
                if metric in df_panels.columns:
                    print(f"  mean {metric}: {df_panels[metric].mean():.4f}")

            # Save results CSV
            csv_path = out_dir / "panel_results.csv"
            df_panels.to_csv(csv_path, index=False)
            print(f"  [save] {csv_path}")

            # Save context descriptions (tissues + GO terms per panel)
            panels_dict = load_panels(str(panel_dir))
            df_ctx = describe_panel_contexts(
                panels_dict, data, data.gene_to_idx
            )
            ctx_path = out_dir / "panel_contexts.csv"
            df_ctx.to_csv(ctx_path, index=False)
            print(f"  [save] {ctx_path}")

            all_results["panels"] = df_panels.to_dict(orient="records")

        print(f"  [done] Level 3 in {time.time() - t0:.1f}s")

    # ==================================================================
    # Level 5 — Gene prioritization
    # ==================================================================
    if not args.skip_prioritization:
        from .gene_sets import catalog_to_gene_sets, legacy_sources_to_gene_sets, load_catalog
        from .prioritization import (
            SplitPlan,
            aggregate_prioritization_csv,
            aggregate_prioritization_results,
            build_scorers,
            prioritization_evaluation,
        )

        print("\n" + "=" * 60)
        print("LEVEL 5 — Gene Prioritization")
        print("=" * 60)

        t0 = time.time()

        # 1. Assemble gene sets from either the normalized gene-set catalog or the
        # historical panel/HPO flags.
        if args.prio_gene_set_catalog:
            catalog_dir = _resolve(args.prio_gene_set_catalog)
            catalog = load_catalog(
                catalog_dir,
                max_gene_sets=args.prio_max_gene_sets,
                max_per_source=args.prio_max_per_source,
                sample_seed=args.prio_base_seed,
            )
            gene_sets, gene_set_metadata = catalog_to_gene_sets(catalog)
            print(f"  [load] catalog={catalog_dir} gene_sets={len(gene_sets)}")
        else:
            sources = _parse_str_tuple(args.prio_sources)
            if "hpo" in sources and args.hpo is None:
                print("  [warn] --prio-sources includes 'hpo' but --hpo not provided")
            gene_sets, gene_set_metadata = legacy_sources_to_gene_sets(
                sources=sources,
                data=data,
                panels_dir=panel_dir,
                hpo_path=_resolve(args.hpo) if args.hpo else None,
                hpo_n=args.hpo_n,
                hpo_min_genes=args.hpo_min_genes,
                max_gene_sets=args.prio_max_gene_sets,
            )
            by_source: Dict[str, int] = {}
            for item in gene_set_metadata.values():
                src = str(item.get("source", "unknown"))
                by_source[src] = by_source.get(src, 0) + 1
            print(f"  [load] legacy gene sets={len(gene_sets)} by_source={by_source}")

        if not gene_sets:
            print("  [warn] no gene sets to evaluate, skipping Level 5")
        else:
            requested_prio = set(_parse_str_tuple(args.prio_scorers)) if args.prio_scorers else None
            needs = lambda name: requested_prio is None or name in requested_prio
            needs_gnn = requested_prio is None or any(name.startswith("gnn_") for name in requested_prio)
            needs_semantic = requested_prio is None or bool({"resnik", "lin"} & requested_prio)

            # 2. Resolve the reference embedding paths.
            n2v_path = None
            o2v_path = None
            if needs("node2vec"):
                n2v_path_p = _resolve(args.node2vec)
                n2v_path = str(n2v_path_p) if n2v_path_p.exists() else None
            if needs("onto2vec"):
                o2v_path_p = _resolve(args.onto2vec)
                o2v_path = str(o2v_path_p) if o2v_path_p.exists() else None

            extra_prio_paths = extra_emb_paths or None
            if requested_prio is not None and extra_emb_paths:
                token_renames = {"geneformer": "geneformer_token", "scgpt": "scgpt_token"}
                extra_prio_paths = {
                    name: path
                    for name, path in extra_emb_paths.items()
                    if name in requested_prio or token_renames.get(name, name) in requested_prio
                } or None

            go3_sim = None
            if needs_semantic and not args.skip_semantic:
                obo_path_p = _resolve(args.obo)
                gaf_path_p = _resolve(args.gaf)
                if obo_path_p.exists() and gaf_path_p.exists():
                    from .references import GO3Similarity

                    print(f"  [load] go3: obo={obo_path_p}  gaf={gaf_path_p}")
                    go3_sim = GO3Similarity(str(obo_path_p), str(gaf_path_p))
                else:
                    print("  [warn] OBO/GAF not found, semantic baselines disabled")

            # 3. Build scorers (h_dict + ga computed once inside).
            scorers = build_scorers(
                model,
                data,
                node2vec_path=n2v_path,
                onto2vec_path=o2v_path,
                extra_embedding_paths=extra_prio_paths,
                go3_sim=go3_sim,
                include_random=needs("random"),
                include_gnn=needs_gnn,
                device=device,
            )
            if requested_prio is not None:
                missing = sorted(requested_prio - set(scorers))
                if missing:
                    print(f"  [warn] requested prioritization scorers unavailable: {missing}")
                scorers = {name: scorer for name, scorer in scorers.items() if name in requested_prio}
            print(f"  [scorers] {list(scorers.keys())}")

            # 4. Run prioritization.
            seed_sizes = _parse_int_tuple(args.prio_seed_sizes)
            split_plan = None
            if seed_sizes is None:
                split_plan = SplitPlan(
                    seed_fractions=_parse_float_tuple(args.prio_seed_fractions),
                    min_seed=args.prio_min_seed,
                    max_seed=args.prio_max_seed,
                    min_held_out=args.prio_min_held_out,
                )
            candidate_pools = _parse_str_tuple(args.prio_candidate_pools) or ("all_graph",)
            raw_path = out_dir / "prioritization_raw.csv"
            df_prio = prioritization_evaluation(
                gene_sets,
                data,
                scorers,
                seed_sizes=seed_sizes,
                split_plan=split_plan,
                candidate_pools=candidate_pools,
                gene_set_metadata=gene_set_metadata,
                n_repeats=args.prio_n_repeats,
                base_seed=args.prio_base_seed,
                min_held_out=args.prio_min_held_out,
                raw_output_path=raw_path,
                flush_every_sets=args.prio_flush_every_sets,
            )

            if raw_path.exists() and raw_path.stat().st_size > 0:
                print(f"  [save] {raw_path}")
                df_sum = aggregate_prioritization_csv(raw_path)
                sum_path = out_dir / "prioritization_summary.csv"
                df_sum.to_csv(sum_path, index=False)
                print(f"  [save] {sum_path}")

                metric_cols = [
                    c for c in df_sum.columns
                    if c.endswith("_mean")
                    and c[:-5].startswith(("recall@", "ndcg@", "auroc", "mrr", "enrichment@"))
                ]
                group_cols = ["candidate_pool", "scorer", "seed_size"]
                if "seed_fraction_label" in df_sum.columns and seed_sizes is None:
                    group_cols.insert(2, "seed_fraction_label")
                pivot = df_sum.groupby(group_cols)[metric_cols].mean(numeric_only=True)
                print("  [summary] mean metrics by pool × scorer × seed:")
                print(pivot.to_string(float_format="%.4f"))

                summary_records = pivot.reset_index().to_dict(orient="records")
                all_results["prioritization"] = summary_records
            elif df_prio.empty:
                print("  [warn] prioritization produced no rows")
            else:
                # Legacy in-memory path for direct API callers.
                raw_path = out_dir / "prioritization_raw.csv"
                df_prio.to_csv(raw_path, index=False)
                print(f"  [save] {raw_path}")

                df_sum = aggregate_prioritization_results(df_prio)
                sum_path = out_dir / "prioritization_summary.csv"
                df_sum.to_csv(sum_path, index=False)
                print(f"  [save] {sum_path}")

                metric_cols = [
                    c for c in df_prio.columns
                    if c.startswith(("recall@", "ndcg@", "auroc", "mrr", "enrichment@"))
                ]
                group_cols = ["candidate_pool", "scorer", "seed_size"]
                if "seed_fraction_label" in df_prio.columns and seed_sizes is None:
                    group_cols.insert(2, "seed_fraction_label")
                pivot = df_prio.groupby(group_cols)[metric_cols].mean(numeric_only=True)
                print("  [summary] mean metrics by pool × scorer × seed:")
                print(pivot.to_string(float_format="%.4f"))

                summary_records = pivot.reset_index().to_dict(orient="records")
                all_results["prioritization"] = summary_records

        print(f"  [done] Level 5 in {time.time() - t0:.1f}s")

    # ==================================================================
    # Level 4 — HPO phenotype evaluation
    # ==================================================================
    if args.hpo is not None:
        print("\n" + "=" * 60)
        print("LEVEL 4 — HPO Phenotype Evaluation")
        print("=" * 60)

        t0 = time.time()
        hpo_path = _resolve(args.hpo)
        print(f"  [load] HPO file: {hpo_path}")

        all_phenotypes = load_hpo_phenotypes(
            str(hpo_path),
            gene_to_idx=data.gene_to_idx,
            min_genes=args.hpo_min_genes,
        )
        print(f"  [filter] {len(all_phenotypes)} phenotypes with >= {args.hpo_min_genes} genes in graph")

        selected = select_diverse_phenotypes(all_phenotypes, n=args.hpo_n)
        print(f"  [select] {len(selected)} diverse phenotypes selected")

        df_hpo = hpo_evaluation(
            model,
            data,
            selected,
            device=device,
            fdr_threshold=args.hpo_fdr,
        )

        if not df_hpo.empty:
            cols = [
                "hpo_name", "n_genes_in_graph",
                "ratio_global",
                "ratio_ctx_tis", "ratio_ctx_ct", "ratio_ctx_terms",
                "ratio_ctx_combined", "ratio_ctx_terms_ct", "ratio_ctx_combined_ct", "ratio_ctx_tis_ct",
                "ratio_neg_mean", "ratio_neg_std",
                "silhouette_global",
                "silhouette_ctx_tis", "silhouette_ctx_ct", "silhouette_ctx_terms",
                "silhouette_ctx_combined", "silhouette_ctx_terms_ct", "silhouette_ctx_combined_ct", "silhouette_ctx_tis_ct",
                "silhouette_neg_mean", "silhouette_neg_std",
            ]
            print(df_hpo[[c for c in cols if c in df_hpo.columns]].to_string(
                index=False, float_format="%.3f"
            ))

            for metric in [
                "ratio_global",
                "ratio_ctx_tis", "ratio_ctx_ct", "ratio_ctx_terms",
                "ratio_ctx_combined", "ratio_ctx_terms_ct", "ratio_ctx_combined_ct", "ratio_ctx_tis_ct",
                "ratio_neg_mean",
                "silhouette_global",
                "silhouette_ctx_tis", "silhouette_ctx_ct", "silhouette_ctx_terms",
                "silhouette_ctx_combined", "silhouette_ctx_terms_ct", "silhouette_ctx_combined_ct", "silhouette_ctx_tis_ct",
                "silhouette_neg_mean",
            ]:
                if metric in df_hpo.columns:
                    print(f"  mean {metric}: {df_hpo[metric].mean():.4f}")

            csv_path = out_dir / "hpo_results.csv"
            df_hpo.to_csv(csv_path, index=False)
            print(f"  [save] {csv_path}")

            ctx_path = out_dir / "hpo_contexts.csv"
            df_ctx = describe_hpo_contexts(
                selected, data,
                fdr_threshold=args.hpo_fdr,
            )
            df_ctx.to_csv(ctx_path, index=False)
            print(f"  [save] {ctx_path}")

            all_results["hpo"] = df_hpo.to_dict(orient="records")

        print(f"  [done] Level 4 in {time.time() - t0:.1f}s")

    # ==================================================================
    # Save all results
    # ==================================================================
    json_path = out_dir / "metrics.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n[save] All metrics -> {json_path}")
    print("[done]")


if __name__ == "__main__":
    main()
