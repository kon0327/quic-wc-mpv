#!/bin/bash -l
#SBATCH --job-name=quic-wc-rec
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=06:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/quic-wc-rec-%j.out
# One segment of a resumable recovery run (recover.py --state-dir), chained like the quic-b trainer:
#  - the successor is submitted first (afterany on this job);
#  - USR1 600 s before the limit is forwarded to the trainer, which saves its state and exits 75 -> successor resumes;
#  - exit 0 cancels the successor (run.json written); any other exit cancels it and reports failure.
# Created by submit-recover.sh; argument: the run admin directory $Q/runs/<run>.
set -uo pipefail
run=${1:?run dir}
. "$run/code/deploy/env.sh"
exec 9>"$run/segment.lock"
flock -n 9 || { echo "QUIC-WC RECOVER FAILED: another segment holds $run/segment.lock"; exit 1; }
area=$(cat "$run/area"); out=artifacts/$area/$(basename "$run")
if [[ -f "$Q/$out/run.json" ]]; then echo "QUIC-WC RECOVER DONE (run.json exists)"; exit 0; fi
if [[ -e "$run/STOP" ]]; then echo "QUIC-WC RECOVER STOPPED ($run/STOP)"; exit 0; fi
check_image || { echo "QUIC-WC RECOVER FAILED: image hash"; exit 1; }
echo "$SLURM_JOB_ID $(date -u +%FT%TZ)" >> "$run/job-ids.txt"
opts=(); [[ -f "$run/sbatch-opts" ]] && read -r -a opts < "$run/sbatch-opts"
succ=$(sbatch --parsable -A "$ACCOUNT" --chdir="$Q" --dependency=afterany:"$SLURM_JOB_ID" "${opts[@]}" \
    "$run/code/deploy/recover-segment.sbatch" "$run")
echo "successor $succ"
mapfile -t ARGS < "$run/args.txt"
record_inputs "$run" "$run/args.txt" "$run/code.sha256"
wc_exec "$run/code" "$area" -- python -m quic_wc.pilot.recover train "${ARGS[@]}" --out "$out" --state-dir "$out/state" \
    >> "$run/train.log" 2>&1 &
pid=$!
trap 'echo "USR1 at $(date -u +%T) -> trainer $pid"; kill -USR1 "$pid"' USR1
while :; do
    wait "$pid"; rc=$?
    if [[ $rc -gt 128 ]] && kill -0 "$pid" 2>/dev/null; then continue; fi  # wait interrupted by the trap
    break
done
echo "$SLURM_JOB_ID $rc" >> "$run/segment-exit-codes.txt"
case $rc in
    0)  scancel "$succ"; echo "QUIC-WC RECOVER PASS" ;;
    75) echo "QUIC-WC RECOVER SEGMENT SAVED, successor $succ continues" ;;
    *)  scancel "$succ"; echo "QUIC-WC RECOVER FAILED rc=$rc (see $run/train.log)" ;;
esac
exit $rc
