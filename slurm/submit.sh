#!/bin/bash
# Submit a job with the cluster settings from slurm/site.env (gitignored).
#
# Usage:
#   slurm/submit.sh [sbatch options] -- <command> [args...]
#
# Examples:
#   slurm/submit.sh -- python -c "import torch; print(torch.cuda.get_device_name())"
#   slurm/submit.sh --array=0-3 --time=02:00:00 -- python -m some.module --run-id p0-smoke-hf
#
# Options before `--` go to sbatch and override site.env (e.g. --time, --array, --job-name).
# Everything after `--` runs inside `uv run --extra gpu` on the compute node.

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
site="${here}/site.env"
if [[ ! -f "${site}" ]]; then
    echo "missing ${site}. Copy slurm/site.env.example and fill it in." >&2
    exit 1
fi
# shellcheck source=/dev/null
source "${site}"

sbatch_opts=()
while [[ $# -gt 0 && "$1" != "--" ]]; do
    sbatch_opts+=("$1")
    shift
done
if [[ $# -eq 0 ]]; then
    echo "usage: slurm/submit.sh [sbatch options] -- <command> [args...]" >&2
    exit 2
fi
shift  # drop the --
if [[ $# -eq 0 ]]; then
    echo "no command given after --" >&2
    exit 2
fi

log_dir="${BOB_STORAGE}/logs"
mkdir -p "${log_dir}"

site_opts=(
    "--partition=${BOB_PARTITION}"
    "--account=${BOB_ACCOUNT}"
    "--gres=${BOB_GRES}"
    "--cpus-per-task=${BOB_CPUS}"
    "--mem=${BOB_MEM}"
    "--time=${BOB_TIME}"
    "--output=${log_dir}/%x-%A_%a.out"
    "--error=${log_dir}/%x-%A_%a.err"
    "--export=ALL,BOB_REPO_DIR=${BOB_REPO_DIR},BOB_STORAGE=${BOB_STORAGE},BOB_SETUP=${BOB_SETUP:-}"
)
if [[ -n "${BOB_QOS:-}" ]]; then
    site_opts+=("--qos=${BOB_QOS}")
fi

# Later options win in sbatch, so command-line overrides come after site.env values.
exec sbatch "${site_opts[@]}" "${sbatch_opts[@]}" "${here}/gpu_job.sbatch" "$@"
