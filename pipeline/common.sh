# Shared settings for the pipeline scripts (sourced, not executed).
#
#   PY       Python command (default: python of the active environment),
#            e.g. PY="micromamba run -n genefacet python".
#   FORCE=1  Re-run steps whose outputs already exist.
#   CUDA_VISIBLE_DEVICES selects the GPU as usual; every step runs on one device.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONUNBUFFERED=1
read -r -a PY <<< "${PY:-python}"
FORCE="${FORCE:-0}"

log() { echo "[$(date '+%F %T')] $*"; }

# run_unless <output> <command...>: run the command unless <output> exists (or FORCE=1).
run_unless() {
    local output="$1"; shift
    if [[ "$FORCE" != 1 && -e "$output" ]]; then
        log "skip ($output exists)"
        return 0
    fi
    log "$*"
    "$@"
}

# dispatch <default steps...> -- "$@": run the requested steps (functions) in order.
dispatch() {
    local defaults=()
    while [[ "$1" != "--" ]]; do defaults+=("$1"); shift; done
    shift
    local steps=("$@")
    (( ${#steps[@]} )) || steps=("${defaults[@]}")
    for step in "${steps[@]}"; do
        log "=== $step ==="
        "$step"
    done
}
