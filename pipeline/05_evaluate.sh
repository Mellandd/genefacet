#!/usr/bin/env bash
# Evaluations of the primary checkpoint and of the three replicates / loss ablations.
#
#   bash pipeline/05_evaluate.sh                    # all steps below, in order
#   bash pipeline/05_evaluate.sh panels temporal    # selected steps
source "$(dirname "$0")/common.sh"
C=data/processed/checkpoints
R=results
CATALOG=data/processed/gene_sets
HPO=data/external/phenotype_to_genes.txt
SEEDS=(1 2 3)
EVAL=("${PY[@]}" -m genefacet.evaluation.run_eval)
# Retrieval only (Level 5): skip the diagnostics and the context-composition tests.
RETRIEVAL=(--skip-global --skip-contextual --skip-panels)

# Scorers of the fixed-seed panel table (Suppl. Table S6) and Fig. 2.
PANEL_SCORERS=random,gnn_global,gnn_ctx_correct,gnn_ctx_tis,gnn_ctx_terms,gnn_ctx_ct,gnn_ctx_tis_ct,\
gnn_ctx_improved,gnn_ctx_improved_tis,gnn_ctx_improved_terms,gnn_ctx_improved_ct,gnn_ctx_improved_tis_ct,\
gnn_ctx_wrong,node2vec,onto2vec,resnik,lin,gene2vec,esm2,geneformer_token,scgpt_token
# Scorers of the 13,571-set benchmark (Fig. 3, Suppl. Tables S8-S9).
MULTISOURCE_SCORERS=random,gnn_global,gnn_ctx_terms,gnn_ctx_improved_ct,gnn_ctx_improved_tis_ct,gnn_ctx_wrong,\
node2vec,onto2vec,gene2vec,esm2,geneformer_token,scgpt_token
# Scorers of the 314-set source-balanced subset (Suppl. Table S21).
BALANCED_SCORERS=gnn_global,gnn_ctx_wrong,gnn_ctx_improved_ct,resnik,lin,scgpt_token,geneformer_token,gene2vec,esm2
# Scorers evaluated on every replicate.
REPLICATE_SCORERS=gnn_global,gnn_ctx_wrong,gnn_ctx_improved_ct

panel_retrieval() {  # fixed 5/10/20 seeds, ten splits per panel
    local ckpt="$1" out="$2" scorers="$3"
    run_unless "$out/prioritization_summary.csv" "${EVAL[@]}" --checkpoint "$ckpt" --output "$out" "${RETRIEVAL[@]}" \
        --prio-sources panels --prio-seed-sizes 5,10,20 --prio-n-repeats 10 --prio-scorers "$scorers"
}

balanced_retrieval() {  # 50 sets per source + all 14 panels, 10% seeds, five splits
    local ckpt="$1" out="$2" scorers="$3"
    run_unless "$out/prioritization_summary.csv" "${EVAL[@]}" --checkpoint "$ckpt" --output "$out" "${RETRIEVAL[@]}" \
        --prio-gene-set-catalog "$CATALOG" --prio-seed-fractions 0.10 --prio-n-repeats 5 \
        --prio-max-per-source 50 --prio-scorers "$scorers" --prio-flush-every-sets 25
}

context_tests() {  # Level 2 (100 contexts) and, unless --no-composition, Levels 3-4
    local ckpt="$1" out="$2"; shift 2
    run_unless "$out/metrics.json" "${EVAL[@]}" --checkpoint "$ckpt" --output "$out" \
        --skip-global --skip-prioritization --n-contexts 100 "$@"
}

# --------------------------------------------------------------------------- primary checkpoint
diagnostics() {  # backbone diagnostics on the training graph (Suppl. Table S2)
    run_unless "$R/primary/diagnostics/metrics.json" "${EVAL[@]}" --output "$R/primary/diagnostics" \
        --skip-contextual --skip-panels --skip-prioritization
}

panels() {
    panel_retrieval "$C/primary/phase2.pt" "$R/primary/panels" "$PANEL_SCORERS"
}

multisource() {  # 13,571 gene sets, 10% seeds, ten splits (the longest step)
    run_unless "$R/primary/multisource/prioritization_summary.csv" "${EVAL[@]}" --output "$R/primary/multisource" \
        "${RETRIEVAL[@]}" --prio-gene-set-catalog "$CATALOG" --prio-seed-fractions 0.10 --prio-n-repeats 10 \
        --prio-scorers "$MULTISOURCE_SCORERS" --prio-flush-every-sets 25
}

balanced() {
    balanced_retrieval "$C/primary/phase2.pt" "$R/primary/balanced" "$BALANCED_SCORERS"
}

tissue() {
    run_unless "$R/primary/tissue/tissue_prioritization_summary.csv" "${PY[@]}" -m experiments.tissue_retrieval
}

temporal() {  # PanelApp versions pinned in data/resources/panelapp
    run_unless "$R/primary/temporal/summary.csv" "${PY[@]}" -m experiments.temporal_retrieval
    run_unless "$R/primary/temporal/panel_stats.csv" "${PY[@]}" -m experiments.temporal_stats
}

# --------------------------------------------------------------------------- replicates
replicates() {
    for seed in "${SEEDS[@]}"; do
        local ckpt="$C/seed$seed/phase2.pt" out="$R/replications/seed$seed"
        context_tests "$ckpt" "$out/context" --hpo "$HPO" --hpo-n 60
        panel_retrieval "$ckpt" "$out/panels" "$REPLICATE_SCORERS"
        balanced_retrieval "$ckpt" "$out/balanced" "$REPLICATE_SCORERS"
    done
}

ablations() {
    for seed in "${SEEDS[@]}"; do
        for ablation in no_contrastive no_discrimination no_similarity; do
            local ckpt="$C/loss_ablation/seed$seed/$ablation/phase2.pt"
            local out="$R/replications/seed$seed/loss_ablation/$ablation"
            context_tests "$ckpt" "$out/context" --skip-panels
            panel_retrieval "$ckpt" "$out/panels" "$REPLICATE_SCORERS"
        done
    done
}

dispatch diagnostics panels multisource balanced tissue temporal replicates ablations -- "$@"
