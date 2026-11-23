#!/bin/bash -l
#SBATCH --job-name=quic-wc-fit
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=110G
#SBATCH --time=03:00:00
#SBATCH --output=logs/quic-wc-fit-%A_%a.out
# Independent QuIC-WC fits of PER_TASK layers in parallel on one GPU per array task (deploy/layers.txt, 46 lines).
# Usage (from $Q): sbatch -A aifac_p02_1601 --array=0-<ceil(46/PER_TASK)-1> deploy/fit-l256.sbatch \
#                    <code_id> <area> [per_task=4] [grid=configs/group_dinov2_mlp_l256.json]
set -uo pipefail
. "${SLURM_SUBMIT_DIR:?}/deploy/env.sh"
code_id=${1:?code id}; area=${2:?area under artifacts, e.g. pilot/2026-11-25-wc-l256}
per=${3:-4}; grid=${4:-configs/group_dinov2_mlp_l256.json}
check_image || { echo "QUIC-WC FIT FAILED: image hash"; exit 1; }
admin=$Q/runs/fits-$(basename "$area"); mkdir -p "$admin"
code=$admin/code-$SLURM_JOB_ID  # private copy: snapshots in $Q/code may be pruned by upload-code.sh
cp -a "$Q/code/$code_id" "$code" || { echo "QUIC-WC FIT FAILED: no code snapshot $code_id"; exit 1; }
first=$(( SLURM_ARRAY_TASK_ID * per ))
mapfile -t cals < <(sed -n "$((first + 1)),$((first + per))p" "$code/deploy/layers.txt")
threads=$(( ${SLURM_CPUS_PER_TASK:-8} / ${#cals[@]} )); (( threads >= 1 )) || threads=1
declare -A pid
for cal in "${cals[@]}"; do
    layer=$(basename "$cal"); out=artifacts/$area/fits/$layer
    echo "$SLURM_ARRAY_JOB_ID $SLURM_ARRAY_TASK_ID $SLURM_JOB_ID $layer" >> "$admin/job-ids.txt"
    if [[ -f "$Q/$out/results.json" ]]; then echo "QUIC-WC FIT SKIP (done) $layer"; continue; fi
    rm -rf "${Q:?}/$out"
    record_inputs "$admin" "$code/$grid" "$Q/$cal"/*.safetensors "$Q/$cal"/*.json
    mv "$admin/inputs-$SLURM_JOB_ID.sha256" "$admin/inputs-$SLURM_JOB_ID-$layer.sha256"
    mkdir -p "$Q/artifacts/$area/fits"
    OMP_THREADS=$threads wc_exec "$code" "$area" -- python -m quic_wc.pilot.run --calibration "$cal" \
        --grid "/code/$grid" --out "$out" > "$admin/$layer.log" 2>&1 &
    pid[$layer]=$!
done
fail=0
for layer in "${!pid[@]}"; do
    wait "${pid[$layer]}"; rc=$?
    echo "$SLURM_JOB_ID $layer $rc" >> "$admin/exit-codes.txt"
    if [[ $rc -eq 0 ]]; then echo "QUIC-WC FIT PASS $layer"; else echo "QUIC-WC FIT FAILED $layer rc=$rc"; fail=1; fi
done
exit $fail
