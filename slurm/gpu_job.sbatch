#!/bin/bash
# Generic single-GPU job (or CPU-only with `submit.sh --cpu`). Submit it through slurm/submit.sh, which adds the partition,
# account, GPU, time and log paths from slurm/site.env. The command to run is passed as
# arguments, e.g.  slurm/submit.sh -- python -m some.module --run-id p0-smoke-vllm
#
# In an array job, SLURM_ARRAY_TASK_ID is the shard index and SLURM_ARRAY_TASK_COUNT
# the number of shards.
#SBATCH --job-name=bob
#SBATCH --nodes=1
#SBATCH --ntasks=1

set -euo pipefail

: "${BOB_REPO_DIR:?BOB_REPO_DIR is not set, submit through slurm/submit.sh}"
: "${BOB_STORAGE:?BOB_STORAGE is not set, submit through slurm/submit.sh}"

# Weights, datasets and outputs live on cluster storage, not in the repo or home quota.
export HF_HOME="${BOB_STORAGE}/hf"
export BOB_RUNS_DIR="${BOB_STORAGE}/runs"
export UV_CACHE_DIR="${BOB_STORAGE}/uv-cache"
# Jobs read weights and datasets from the cache only, so they always get the pinned
# revisions and never wait on the network. Download new ones from a login or CPU node
# first, or submit with HF_HUB_OFFLINE=0.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-${HF_HUB_OFFLINE}}"
mkdir -p "${HF_HOME}" "${BOB_RUNS_DIR}"

if [[ -n "${BOB_SETUP:-}" ]]; then
    eval "${BOB_SETUP}"
fi

cd "${BOB_REPO_DIR}"
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} task=${SLURM_ARRAY_TASK_ID:-none} commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

uv run --extra gpu "$@"
