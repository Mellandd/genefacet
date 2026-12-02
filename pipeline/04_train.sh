#!/usr/bin/env bash
# Train GeneFacet: primary checkpoint (seed 42), three replicates (seeds 1-3) and
# the phase-2 loss ablations on each replicate's frozen backbone.
#
#   bash pipeline/04_train.sh                       # primary replicates ablations
#   bash pipeline/04_train.sh primary               # one step
source "$(dirname "$0")/common.sh"
C=data/processed/checkpoints
SEEDS=(1 2 3)

primary() {
    run_unless "$C/primary/phase2.pt" "${PY[@]}" -m genefacet.model.train --save-dir "$C/primary"
}

replicates() {
    for seed in "${SEEDS[@]}"; do
        run_unless "$C/seed$seed/phase2.pt" \
            "${PY[@]}" -m genefacet.model.train --save-dir "$C/seed$seed" --seed "$seed"
    done
}

ablations() {  # each phase-2 loss set to zero, phase 1 reused from the replicate
    for seed in "${SEEDS[@]}"; do
        for ablation in no_contrastive no_discrimination no_similarity; do
            case "$ablation" in
                no_contrastive) flag=--lambda-ctx-contrastive ;;
                no_discrimination) flag=--lambda-ctx-discrimination ;;
                no_similarity) flag=--lambda-ctx-similarity ;;
            esac
            out="$C/loss_ablation/seed$seed/$ablation"
            run_unless "$out/phase2.pt" "${PY[@]}" -m genefacet.model.train \
                --skip-phase1 --phase1-checkpoint "$C/seed$seed/phase1.pt" \
                --save-dir "$out" --seed "$seed" "$flag" 0
        done
    done
}

dispatch primary replicates ablations -- "$@"
