#!/bin/bash
# Status of QuIC-WC runs on Leonardo (run from anywhere on a login node): queue, recovery runs, fit arrays.
. "$(dirname "$0")/env.sh"
echo "== queue"; squeue -u "$USER" -o "%.10i %.22j %.8T %.10M %.10l %R" | grep -E "JOBID|quic-wc" || true
for run in "$Q"/runs/*/; do
    run=${run%/}; n=$(basename "$run")
    if [[ -f "$run/args.txt" ]]; then
        last=$(grep -E "step [0-9]+:|chosen|resumed|saved|Error" "$run/train.log" 2>/dev/null | tail -1)
        codes=$(awk '{printf "%s ", $2}' "$run/segment-exit-codes.txt" 2>/dev/null)
        printf '%-45s exits[%s] %s\n' "$n" "$codes" "$last"
    elif [[ -f "$run/exit-codes.txt" ]]; then
        printf '%-45s %s done, %s failed\n' "$n" "$(awk '$NF==0' "$run/exit-codes.txt" | wc -l)" \
            "$(awk '$NF!=0' "$run/exit-codes.txt" | wc -l)"
    fi
done
