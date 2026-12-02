#!/usr/bin/env bash
# Build the 13,571-set benchmark catalog (data/processed/gene_sets) from the seven
# resources. Needs the dated source files in data/external/gene_set_sources/ (see README).
source "$(dirname "$0")/common.sh"
run_unless data/processed/gene_sets/gene_sets.csv "${PY[@]}" -m experiments.build_gene_set_catalog
