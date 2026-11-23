#!/bin/bash -l
#SBATCH --job-name=quic-wc-fit
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --output=logs/quic-wc-fit-%A_%a.out
# Independent QuIC-WC L256 fit of one layer per array task (deploy/layers.txt, 46 lines).
# Usage (from $Q): sbatch -A aifac_p02_1601 --array=0-45 deploy/fit-l256.sbatch <code_id> <area> [grid]
set -euo pipefail
. "${SLURM_SUBMIT_DIR:?}/deploy/env.sh"
code=$Q/code/${1:?code id}; area=${2:?area under artifacts, e.g. pilot/2026-11-25-wc-l256}
grid=${3:-configs/group_dinov2_mlp_l256.json}
check_image
cal=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$code/deploy/layers.txt")
layer=$(basename "$cal")
out=artifacts/$area/fits/$layer
admin=$Q/runs/fits-$(basename "$area"); mkdir -p "$admin"
echo "$SLURM_ARRAY_JOB_ID $SLURM_ARRAY_TASK_ID $SLURM_JOB_ID $layer" >> "$admin/job-ids.txt"
if [[ -f "$Q/$out/results.json" ]]; then echo "QUIC-WC FIT SKIP (done) $layer"; exit 0; fi
rm -rf "$Q/$out"
record_inputs "$admin" "$code/$grid" "$Q/$cal"/*.safetensors "$Q/$cal"/*.json
set +e
wc_exec "$code" "$area" -- python -m quic_wc.pilot.run --calibration "$cal" --grid "/code/$grid" --out "$out"
rc=$?
set -e
echo "$SLURM_JOB_ID $layer $rc" >> "$admin/exit-codes.txt"
[[ $rc -eq 0 ]] && echo "QUIC-WC FIT PASS $layer" || echo "QUIC-WC FIT FAILED $layer rc=$rc"
exit $rc
