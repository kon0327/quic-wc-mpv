# Common settings for QuIC-WC jobs on Leonardo Booster (sourced by the sbatch scripts).
# Layout under $Q: images/quic-wc.sif(.sha256), code/<id>/ (src, configs, external/openvla, deploy), artifacts/ (inputs,
# read-only in jobs; result areas are bound writable), datasets/, runs/<name>/ (job admin: ids, exit codes, hashes), logs/.
Q=${Q:-/leonardo_work/AIFAC_P02_1601/jkonecny/quic-wc}
IMG=$Q/images/quic-wc.sif
MODEL=/leonardo_work/AIFAC_P02_1601/jkonecny/openvla-quic-pilot/models/openvla-7b-finetuned-libero-10
CK=/models/openvla-7b-finetuned-libero-10              # inside the container
DS=/datasets/libero_10/1.0.0/prepared                  # inside the container
ACCOUNT=${SLURM_ACCOUNT:-aifac_p02_1601}

check_image() { (cd "$Q/images" && sha256sum --check --quiet quic-wc.sif.sha256); }

# wc_exec CODE_DIR WRITABLE_AREA -- command...
#   WRITABLE_AREA: path relative to $Q/artifacts (e.g. pilot/2026-11-25-leo-recovery), bound writable at the same
#   relative path, so outputs and plans keep the local relative layout (artifacts/pilot/...); it must exist.
#   The function ends with `exec singularity`: ALWAYS call it in the background (`wc_exec ... & pid=$!`), so that
#   $! is the singularity process itself (signals such as USR1 then reach the containerised trainer) and the
#   calling shell survives.
wc_exec() {
    local code=$1 area=$2; shift 3
    SINGULARITYENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}" \
    SINGULARITYENV_OMP_NUM_THREADS="${OMP_THREADS:-${SLURM_CPUS_PER_TASK:-8}}" \
    SINGULARITYENV_PYTHONPATH=/code/src:/code/external/openvla \
    exec singularity exec --cleanenv --no-home --nv \
        --bind "$Q/artifacts:/work/artifacts:ro" \
        --bind "$Q/artifacts/$area:/work/artifacts/$area" \
        --bind "$MODEL:$CK:ro" --bind "$Q/datasets:/datasets:ro" --bind "$code:/code:ro" \
        --pwd /work "$IMG" "$@"
}

# record_inputs RUN_DIR FILE... : SHA-256 of the image and the given inputs into RUN_DIR/inputs-<job>.sha256
record_inputs() {
    local run=$1; shift
    { cat "$Q/images/quic-wc.sif.sha256"; sha256sum "$@"; } > "$run/inputs-${SLURM_JOB_ID:-local}.sha256"
}
