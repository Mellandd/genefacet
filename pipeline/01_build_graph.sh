#!/usr/bin/env bash
# Build the heterogeneous graph (data/processed/graph.pt) from data/external/.
# The Ensembl step needs R with Bioconductor (see genefacet/graph/ensembl_attributes.R);
# PubMedBERT text encoding of 40,635 GO terms and 3,324 cell types benefits from a GPU.
#
#   bash pipeline/01_build_graph.sh                 # all steps
#   bash pipeline/01_build_graph.sh --from go       # resume from a step (see genefacet/graph/build.py)
source "$(dirname "$0")/common.sh"
log "build graph $*"
"${PY[@]}" -m genefacet.graph.build "$@"
