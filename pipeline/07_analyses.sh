#!/usr/bin/env bash
# Replicate summary and supplementary analyses (results/replications/summary, results/analyses).
source "$(dirname "$0")/common.sh"
A=results/analyses

summary() {  # three-seed table read by the paper (needs 05 replicates/ablations and 06 go_holdout)
    log "summarize replications"
    "${PY[@]}" -m experiments.summarize_replications
}

analyses() {
    run_unless "$A/panel_composition_by_seed.csv" "${PY[@]}" -m experiments.analyses.panel_composition
    run_unless "$A/context_specificity_by_seed.csv" "${PY[@]}" -m experiments.analyses.context_specificity
    run_unless "$A/balanced_semantic_recall100.csv" "${PY[@]}" -m experiments.analyses.balanced_semantic
    run_unless "$A/variant_sources_by_stratum.csv" "${PY[@]}" -m experiments.analyses.variant_sources
    run_unless "$A/genomic_proximity_similarity.csv" "${PY[@]}" -m experiments.analyses.genomic_proximity
    run_unless "$A/gene_universe_loss.csv" "${PY[@]}" -m experiments.analyses.gene_universe_loss
    run_unless "$A/context_token_distinctness.csv" "${PY[@]}" -m experiments.analyses.context_tokens
    run_unless "$A/query_builder_sensitivity.csv" "${PY[@]}" -m experiments.analyses.query_builder --mode thresholds
    run_unless "$A/coverage_intersection.csv" "${PY[@]}" -m experiments.analyses.query_builder --mode coverage
}

dispatch summary analyses -- "$@"
