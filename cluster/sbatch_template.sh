#!/bin/bash
#SBATCH --job-name=popper
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=@CPUS@
#SBATCH --mem=@MEM@G
#SBATCH --time=24:00:00
#SBATCH --output=popper_%j.log
#SBATCH --signal=B:TERM@900
#SBATCH --open-mode=append
#SBATCH --no-requeue

set -euo pipefail

if [ -f done.marker ]; then
    echo "done.marker exists: every run is finished, nothing to do."
    exit 0
fi

if [ -f failed.marker ]; then
    echo "failed.marker exists: the last submission made no progress ($(cat failed.marker)). Fix the cause, delete failed.marker and submit again."
    exit 0
fi

if [ "${POPPER_AUTO_RESUBMIT:-0}" = "1" ]; then
    sbatch --dependency=afterany:$SLURM_JOB_ID "$0" || echo "WARNING: the automatic resubmission was refused; submit again by hand after this job ends." >&2
fi

exec singularity run --nv popper_qwen.sif --max-hours 22
