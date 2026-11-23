#!/bin/bash
# Resumable recovery runs on Leonardo (run from $Q on a login node).
#   bash deploy/submit-recover.sh new <label> <code_id> <area> [--sbatch "<extra sbatch opts>"] -- <recover train args>
#        (without --out/--state-dir; the output goes to artifacts/<area>/<run>)
#   bash deploy/submit-recover.sh continue runs/<run>      # resubmit after a failure (resumes from the saved state)
set -euo pipefail
. "$(dirname "$0")/env.sh"
cd "$Q"
case ${1:?new|continue} in
new)
    label=${2:?label}; code_id=${3:?code id}; area=${4:?area}; shift 4
    extra=""
    if [[ ${1:-} == --sbatch ]]; then extra=$2; shift 2; fi
    [[ ${1:-} == -- ]] || { echo "missing -- before the recover args" >&2; exit 2; }; shift
    run=$Q/runs/$(date -u +%Y%m%dT%H%M%SZ)-$label
    mkdir -p "$run"
    cp -a "$Q/code/$code_id" "$run/code"
    (cd "$run/code" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$run/code.sha256"
    printf '%s\n' "$@" > "$run/args.txt"
    echo "$area" > "$run/area"; echo "$code_id" > "$run/code_id"
    [[ -n $extra ]] && echo "$extra" > "$run/sbatch-opts"
    ;;
continue)
    run=$(realpath "${2:?run dir}"); extra=$(cat "$run/sbatch-opts" 2>/dev/null || true)
    ;;
*) echo "unknown command" >&2; exit 2 ;;
esac
# shellcheck disable=SC2086
job=$(sbatch --parsable -A "$ACCOUNT" --chdir="$Q" $extra "$run/code/deploy/recover-segment.sbatch" "$run")
echo "$run -> job $job"
