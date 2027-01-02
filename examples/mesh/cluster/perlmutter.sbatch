#!/bin/bash
# Study jobs on ONE NERSC Perlmutter GPU node (4x A100): the plan file's lines (``name<TAB>cmd``,
# examples/mesh/cluster/submit_pm.sh writes it from study.py) run four at a time, one per GPU,
# each lane taking the next unclaimed line until the plan is done.  Resources (-A, -C, -q, -t,
# --job-name) come from submit_pm.sh on the sbatch command line, the plan from PLAN.  Runs from
# the repository root.  A failed line is logged and the lane goes on.
#
# One-time setup on a Perlmutter login node (jax 0.6.2, Alpine's: rows from both clusters stay
# comparable seed by seed -- FD_FROM reuse, paired analyses; the pmsmoke group checks the env):
#   module load python
#   python3 -m venv $HOME/jax-dsmc-env && source $HOME/jax-dsmc-env/bin/activate
#   pip install --upgrade pip && pip install "jax[cuda12]==0.6.2" numpy scipy matplotlib optax pytest
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --output=examples/mesh/cluster/logs/%x_%j.out
# begin, end, failure, requeue, dead dependency and the time limit
#SBATCH --mail-type=ALL,TIME_LIMIT
#SBATCH --mail-user=aakash.jain@colorado.edu
set -uo pipefail
: "${PLAN:?PLAN (plan file) not set}"
cd "${SLURM_SUBMIT_DIR}"
# CHAIN submits the same plan several times: nothing is left to do once a job has finished it
if [ -e "${PLAN}.done" ]; then echo "[$(date)] ${PLAN} was already finished: nothing to do"; exit 0; fi
if [ -n "${VIRTUAL_ENV:-}" ]; then
  PATH="$(echo "${PATH}" | tr ':' '\n' | grep -vxF "${VIRTUAL_ENV}/bin" | paste -sd: -)"
  unset VIRTUAL_ENV
fi
module load python 2>/dev/null || true
# shellcheck disable=SC1091
JAX_VENV="${JAX_VENV:-${HOME}/jax-dsmc-env}"
[ -f "${JAX_VENV}/bin/activate" ] || { echo "no JAX venv at ${JAX_VENV} (set JAX_VENV)"; exit 1; }
source "${JAX_VENV}/bin/activate"
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cuda PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.94
export XLA_FLAGS="${XLA_FLAGS:-}"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-${PSCRATCH}/jax-dsmc-cache}"
export FITLAB_CACHE="${FITLAB_CACHE:-${PSCRATCH}/JAX-DSMC/fitlab/cache}"
export PYTHONPATH="${SLURM_SUBMIT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS=16
mkdir -p "${JAX_COMPILATION_CACHE_DIR}" "${FITLAB_CACHE}" examples/mesh/cluster/logs
echo "[$(date)] ${SLURM_JOB_NAME} on $(hostname): $(grep -c . "${PLAN}") plan lines"
nvidia-smi -L 2>&1 | sed "s/^/  /" || true
if ! python3 -m examples.mesh.cluster.check_env --quick; then
  echo "[$(date)] no usable GPU on $(hostname): abort"; exit 1
fi
# a line is claimed by creating its directory: atomic on every file system, whereas flock fails on
# some home mounts, which made all four lanes run line 1
CLAIM="${PLAN}.claim${SLURM_JOB_ID}"
mkdir "${CLAIM}" || { echo "cannot create ${CLAIM}: abort"; exit 1; }
LINES_IN_PLAN=$(grep -c . "${PLAN}")

lane() {  # $1 = GPU index: claim lines until none is left
  local gpu=$1 i line name cmd log rc
  for ((i = 1; i <= LINES_IN_PLAN; i++)); do
    mkdir "${CLAIM}/${i}" 2>/dev/null || continue
    line=$(sed -n "${i}p" "${PLAN}")
    name=${line%%$'\t'*}; cmd=${line#*$'\t'}
    log="examples/mesh/cluster/logs/${name}_pm${SLURM_JOB_ID}.out"
    echo "[$(date +%T)] gpu ${gpu} start ${name}"
    # Shared allocations can be assigned a device other than physical GPU 0.
    if (
      if [[ ${SLURM_GPUS_ON_NODE:-4} != 1 ]]; then export CUDA_VISIBLE_DEVICES="${gpu}"; fi
      exec bash -c "${cmd}"
    ) > "${log}" 2>&1 < /dev/null; then
      echo "[$(date +%T)] gpu ${gpu} done ${name}"
    else
      rc=$?  # before $(date), which resets it
      echo "[$(date +%T)] gpu ${gpu} FAILED ${name} (rc ${rc}, ${log})"
      touch "${CLAIM}/failed"
    fi
  done
}

for ((g = 0; g < ${SLURM_GPUS_ON_NODE:-4}; g++)); do lane "${g}" & done
wait
# the job fails if a line did, so that Slurm's state and e-mail say so
if [ -e "${CLAIM}/failed" ]; then echo "[$(date)] plan ended with FAILED lines"; exit 1; fi
touch "${PLAN}.done"
echo "[$(date)] plan done"
