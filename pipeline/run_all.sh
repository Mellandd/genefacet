#!/usr/bin/env bash
# End-to-end reproduction from the archived graph, catalog and embeddings:
# training, every evaluation, the analyses and the paper assets.
# Add 00-03 first to rebuild the inputs from the raw downloads.
set -euo pipefail
here="$(dirname "$0")"
bash "$here/04_train.sh"
bash "$here/05_evaluate.sh"
bash "$here/06_holdouts.sh"
bash "$here/07_analyses.sh"
bash "$here/08_paper.sh"
