#!/usr/bin/env bash
# Masked-graph experiments: each mask is built, the full model is retrained on the
# masked graph, and the held-out annotations or genes are evaluated.
#
#   bash pipeline/06_holdouts.sh                    # go_holdout discovery
#   bash pipeline/06_holdouts.sh go_holdout         # annotation recovery only
source "$(dirname "$0")/common.sh"
C=data/processed/checkpoints

go_holdout() {  # annotation recovery, three independent masks (Fig. 4, Suppl. Table S11)
    for seed in 1 2 3; do
        local mask="data/processed/go_holdout/seed$seed"
        run_unless "$mask/graph.pt" "${PY[@]}" -m experiments.make_go_holdout --seed "$seed"
        run_unless "$C/go_holdout/seed$seed/phase2.pt" "${PY[@]}" -m genefacet.model.train \
            --data "$mask/graph.pt" --save-dir "$C/go_holdout/seed$seed" --seed "$seed"
        run_unless "results/go_holdout/seed$seed/go_annotation_holdout_summary.csv" \
            "${PY[@]}" -m experiments.eval_go_holdout --seed "$seed"
    done
}

discovery() {  # annotation depletion (Suppl. Table S15)
    local mask=data/processed/discovery_holdout
    run_unless "$mask/graph.pt" "${PY[@]}" -m experiments.make_discovery_holdout
    run_unless "$C/discovery_holdout/phase2.pt" "${PY[@]}" -m genefacet.model.train \
        --data "$mask/graph.pt" --save-dir "$C/discovery_holdout"
    run_unless results/discovery_holdout/l5_discovery_summary.csv "${PY[@]}" -m experiments.eval_discovery_holdout
}

dispatch go_holdout discovery -- "$@"
