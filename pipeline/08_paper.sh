#!/usr/bin/env bash
# Manuscript tables, macros and figures (paper/generated, paper/figures) from results/.
source "$(dirname "$0")/common.sh"
log "paper assets"
"${PY[@]}" -m paper.build_assets "$@"
