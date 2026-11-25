#!/bin/bash -l
#SBATCH --job-name=quic-wc-m4
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=03:00:00
#SBATCH --output=logs/quic-wc-m4-%j.out
# M4-lite evaluation of a plan. Usage (from $Q):
#   sbatch -A aifac_p02_1601 deploy/m4.sbatch <code_id> <area> <plan (relative to /work)> <out name> [m4_lite run args...]
#   e.g. extra args for a smoke test: --only dinov2_mlp:quic:L64 --max-frames 64
set -euo pipefail
. "${SLURM_SUBMIT_DIR:?}/deploy/env.sh"
code_id=${1:?code id}; area=${2:?area}; plan=${3:?plan}; name=${4:?out name}; shift 4
check_image
admin=$Q/runs/m4-$name; mkdir -p "$admin"; echo "$SLURM_JOB_ID" >> "$admin/job-ids.txt"
code=$admin/code-$SLURM_JOB_ID  # private copy: snapshots in $Q/code may be pruned by upload-code.sh
cp -a "$Q/code/$code_id" "$code"
record_inputs "$admin" "$Q/$plan"
mkdir -p "$Q/artifacts/$area"
set +e
wc_exec "$code" "$area" -- python -m quic_wc.pilot.m4_lite run --checkpoint "$CK" --dataset "$DS" --plan "$plan" \
    --out "artifacts/$area/$name" "$@" &
wait $!; rc=$?
set -e
echo "$SLURM_JOB_ID $rc" >> "$admin/exit-codes.txt"
[[ $rc -eq 0 ]] && echo "QUIC-WC M4 PASS" || echo "QUIC-WC M4 FAILED rc=$rc"
exit $rc
