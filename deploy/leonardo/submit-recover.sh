#!/bin/bash
# Packs of resumable recovery runs sharing one GPU (run from $Q on a login node).
#   bash deploy/submit-recover.sh new <label> <code_id> <area> <members file> [--sbatch "<extra sbatch opts>"]
#        members file: one member per line, "<name> <recover train args...>" (no --out/--state-dir; output goes to
#        artifacts/<area>/<name>); blank lines and lines starting with # are ignored
#   bash deploy/submit-recover.sh continue runs/<pack>     # resubmit after a failure (members resume from their state)
set -euo pipefail
. "$(dirname "$0")/env.sh"
cd "$Q"
case ${1:?new|continue} in
new)
    label=${2:?label}; code_id=${3:?code id}; area=${4:?area}; members=${5:?members file}; shift 5
    extra=""; if [[ ${1:-} == --sbatch ]]; then extra=$2; fi
    pack=$Q/runs/$(date -u +%Y%m%dT%H%M%SZ)-$label
    mkdir -p "$pack/members"
    cp -a "$Q/code/$code_id" "$pack/code"
    (cd "$pack/code" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$pack/code.sha256"
    cp "$members" "$pack/members.txt"
    while read -r name rest; do
        [[ -z ${name:-} || $name == \#* ]] && continue
        [[ -e "$pack/members/$name" ]] && { echo "duplicate member $name" >&2; exit 2; }
        mkdir -p "$pack/members/$name"
        # shellcheck disable=SC2086
        printf '%s\n' $rest > "$pack/members/$name/args.txt"
    done < "$members"
    echo "$area" > "$pack/area"; echo "$code_id" > "$pack/code_id"
    [[ -n $extra ]] && echo "$extra" > "$pack/sbatch-opts"
    ;;
continue)
    pack=$(realpath "${2:?pack dir}"); extra=$(cat "$pack/sbatch-opts" 2>/dev/null || true)
    ;;
*) echo "unknown command" >&2; exit 2 ;;
esac
# shellcheck disable=SC2086
job=$(sbatch --parsable -A "$ACCOUNT" --chdir="$Q" $extra "$pack/code/deploy/recover-pack.sbatch" "$pack")
echo "$pack ($(ls "$pack/members" | wc -l) members) -> job $job"
