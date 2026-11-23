#!/bin/bash -l
#SBATCH --job-name=quic-wc-build
#SBATCH --partition=lrd_all_serial
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=03:00:00
#SBATCH --output=logs/quic-wc-build-%j.out
# CPU-only image build with internet access (login shells kill processes after 600 s of CPU time).
set -euo pipefail
ulimit -St unlimited
printf 'Job=%s host=%s CPUs=%s\n' "${SLURM_JOB_ID:-}" "$(hostname)" "${SLURM_CPUS_PER_TASK:-}"
bash "${SLURM_SUBMIT_DIR:?}/deploy/build.sh"
