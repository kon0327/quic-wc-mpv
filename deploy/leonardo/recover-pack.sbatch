#!/bin/bash -l
#SBATCH --job-name=quic-wc-rec
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=110G
#SBATCH --time=06:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/quic-wc-rec-%j.out
# One segment of a PACK of resumable recovery runs sharing one GPU (recover.py --state-dir per member), chained
# like the quic-b trainer:
#  - the successor is submitted first (afterany on this job);
#  - all unfinished members start in parallel on the GPU (OMP threads = CPUs / members);
#  - USR1 600 s before the limit is forwarded to every member; each saves its state and exits 75;
#  - a member with exit 0 has run.json and is done; another exit marks it FAILED (excluded from later segments);
#  - when no member is left to continue, the successor is cancelled.
# Created by submit-recover.sh; argument: the pack admin directory $Q/runs/<pack>.
set -uo pipefail
pack=${1:?pack dir}
. "$pack/code/deploy/env.sh"
exec 9>"$pack/segment.lock"
flock -n 9 || { echo "QUIC-WC PACK FAILED: another segment holds $pack/segment.lock"; exit 1; }
area=$(cat "$pack/area")
if [[ -e "$pack/STOP" ]]; then echo "QUIC-WC PACK STOPPED ($pack/STOP)"; exit 0; fi
check_image || { echo "QUIC-WC PACK FAILED: image hash"; exit 1; }
todo=()
for m in "$pack"/members/*/; do
    m=${m%/}; n=$(basename "$m")
    if [[ -f "$Q/artifacts/$area/$n/run.json" ]]; then continue; fi
    if [[ -f "$m/FAILED" ]]; then echo "member $n FAILED earlier, skipped"; continue; fi
    todo+=("$n")
done
if [[ ${#todo[@]} -eq 0 ]]; then echo "QUIC-WC PACK DONE (no member left)"; exit 0; fi
echo "$SLURM_JOB_ID $(date -u +%FT%TZ) ${todo[*]}" >> "$pack/job-ids.txt"
opts=(); [[ -f "$pack/sbatch-opts" ]] && read -r -a opts < "$pack/sbatch-opts"
succ=$(sbatch --parsable -A "$ACCOUNT" --chdir="$Q" --dependency=afterany:"$SLURM_JOB_ID" "${opts[@]}" \
    "$pack/code/deploy/recover-pack.sbatch" "$pack")
echo "successor $succ; members: ${todo[*]}"
record_inputs "$pack" "$pack"/members/*/args.txt "$pack/code.sha256"
threads=$(( ${SLURM_CPUS_PER_TASK:-8} / ${#todo[@]} )); (( threads >= 1 )) || threads=1
mkdir -p "$Q/artifacts/$area"
declare -A pid
for n in "${todo[@]}"; do
    mapfile -t ARGS < "$pack/members/$n/args.txt"
    out=artifacts/$area/$n
    OMP_THREADS=$threads wc_exec "$pack/code" "$area" -- python -m quic_wc.pilot.recover train "${ARGS[@]}" \
        --out "$out" --state-dir "$out/state" >> "$pack/members/$n/train.log" 2>&1 9>&- &  # no lock fd in children
    pid[$n]=$!
done
# A trapped USR1 interrupts `wait` (status 128+10) while the child keeps running or has exited unreaped: wait again.
# A second wait on a reaped child gives 127, then the first status was the child's own.
wait_child() {  # result in WRC
    local p=$1 rc rc2 i
    wait "$p"; rc=$?
    for i in 1 2 3; do
        (( rc > 128 )) || break
        wait "$p"; rc2=$?
        (( rc2 == 127 )) && break
        rc=$rc2
    done
    WRC=$rc
}
trap 'echo "USR1 at $(date -u +%T) -> ${pid[*]}"; kill -USR1 "${pid[@]}"' USR1
cont=0; fail=0
for n in "${todo[@]}"; do
    wait_child "${pid[$n]}"; rc=$WRC  # not $(...): a subshell cannot wait for our children
    echo "$SLURM_JOB_ID $n $rc" >> "$pack/segment-exit-codes.txt"
    case $rc in
        0)  echo "member $n PASS" ;;
        75) echo "member $n saved"; cont=1 ;;
        *)  echo "member $n FAILED rc=$rc"; echo "$SLURM_JOB_ID rc=$rc" > "$pack/members/$n/FAILED"; fail=1 ;;
    esac
done
if [[ $cont -eq 0 ]]; then scancel "$succ"; fi
if [[ $fail -ne 0 ]]; then echo "QUIC-WC PACK SEGMENT FAILED MEMBER(S)"; exit 1; fi
[[ $cont -eq 1 ]] && { echo "QUIC-WC PACK SEGMENT SAVED, successor $succ continues"; exit 75; }
echo "QUIC-WC PACK PASS"; exit 0
