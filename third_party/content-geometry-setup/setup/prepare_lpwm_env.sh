#!/usr/bin/env bash
# Create the training environment (.venv-lpwm) from setup/requirements-lpwm.lock and run the import and
# configuration checks. It installs packages only; it never starts training.
#   bash setup/prepare_lpwm_env.sh [output_dir]        (run it from the repository root)
# It also works as a CPU-only SLURM batch job: submit it with sbatch from the repository root and add the flags
# of your site (account, partition, QOS). Inside a SLURM job it first checks that the job runs on this host.
set -euo pipefail

# sbatch copies scripts into its spool directory, so BASH_SOURCE is not the
# project path when this file is submitted directly. Submission must occur from
# the repository root; direct srun calls can also set LPWM_REPO explicitly.
REPO=${LPWM_REPO:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}
REPO=$(cd "${REPO}" && pwd)
if [ ! -f "${REPO}/setup/requirements-lpwm.in" ]; then
  echo "Run from the repository root or set LPWM_REPO to that root" >&2
  exit 1
fi
OUTPUT=${1:-${REPO}/setup_output}
ENV_DIR=${REPO}/.venv-lpwm
JOB_TAG=${SLURM_JOB_ID:-local}
if [ -n "${SLURM_JOB_ID:-}" ]; then
  job_owner=$(squeue -h -j "${SLURM_JOB_ID}" -o '%u')
  job_state=$(squeue -h -j "${SLURM_JOB_ID}" -o '%T')
  if [ "${job_owner}" != "$(id -un)" ] || [ "${job_state}" != "RUNNING" ]; then
    echo "Expected a running Slurm job owned by the current user" >&2
    exit 1
  fi
  job_nodes=$(squeue -h -j "${SLURM_JOB_ID}" -o '%N')
  current_node=$(hostname -s)
  node_matches=0
  while IFS= read -r allocated_node; do
    [ "${allocated_node%%.*}" = "${current_node}" ] && node_matches=1
  done < <(scontrol show hostnames "${job_nodes}")
  if [ "${node_matches}" != "1" ]; then
    echo "The current host is outside the verified Slurm allocation" >&2
    exit 1
  fi
fi

mkdir -p "${OUTPUT}"
exec > >(tee -a "${OUTPUT}/setup.log") 2>&1
trap 'worker_status=$?; printf "{\"job_id\":\"%s\",\"exit_code\":%s}\n" "${JOB_TAG}" "${worker_status}" > "${OUTPUT}/worker_status-${JOB_TAG}.json"; cp "${OUTPUT}/worker_status-${JOB_TAG}.json" "${OUTPUT}/worker_status.json"; exit "${worker_status}"' EXIT
cd "${REPO}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export MPLBACKEND=Agg
export SDL_VIDEODRIVER=dummy
export SDL_AUDIODRIVER=dummy
export WANDB_MODE=disabled
export UV_LINK_MODE=copy
export UV_CONCURRENT_BUILDS=2
export PATH="${HOME}/.local/bin:${PATH}"
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
uv --version
date -u +'%Y-%m-%dT%H:%M:%SZ'
hostname
if [ -n "${SLURM_JOB_ID:-}" ]; then
  scontrol show job "${SLURM_JOB_ID}" > "${OUTPUT}/slurm_job-${JOB_TAG}.txt"
  cp "${OUTPUT}/slurm_job-${JOB_TAG}.txt" "${OUTPUT}/slurm_job.txt"
fi

if [ ! -x "${ENV_DIR}/bin/python" ]; then
  uv venv --python "${LPWM_PYTHON:-3.10}" "${ENV_DIR}"
fi
if [ ! -f setup/requirements-lpwm.lock ] || [ "${REGENERATE_LOCK:-0}" = "1" ]; then
  uv pip compile setup/requirements-lpwm.in \
    --python "${ENV_DIR}/bin/python" \
    --build-constraints setup/build-constraints-lpwm.txt \
    --output-file setup/requirements-lpwm.lock
fi
uv pip sync setup/requirements-lpwm.lock \
  --python "${ENV_DIR}/bin/python" \
  --build-constraints setup/build-constraints-lpwm.txt
package_check_log=${OUTPUT}/pip_check-${JOB_TAG}.log
if uv pip check --python "${ENV_DIR}/bin/python" > "${package_check_log}" 2>&1; then
  cat "${package_check_log}"
else
  cat "${package_check_log}"
  expected_decord_diagnostic=$(printf 'Found 1 incompatibility\nThe package `decord` was built for a different platform')
  if [ "$(tail -n 2 "${package_check_log}")" != "${expected_decord_diagnostic}" ]; then
    exit 1
  fi
  # The published py3-none Linux wheel contains stale cp36 internal metadata.
  # Keep its original version and verify native video decoding below.
  # https://github.com/dmlc/decord/issues/356
  printf 'KNOWN_DECORD_METADATA_EXCEPTION native decode is required below\n'
fi
uv pip freeze --python "${ENV_DIR}/bin/python" > "${OUTPUT}/installed_requirements.txt"
cp setup/requirements-lpwm.in setup/requirements-lpwm.lock setup/build-constraints-lpwm.txt "${OUTPUT}/"
cp setup/prepare_lpwm_env.sh setup/check_lpwm_env.py "${OUTPUT}/"
"${ENV_DIR}/bin/python" setup/check_lpwm_env.py "${OUTPUT}"
printf 'SETUP_COMPLETE environment=%s job_id=%s\n' "${ENV_DIR}" "${JOB_TAG}"
