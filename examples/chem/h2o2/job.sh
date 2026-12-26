#!/bin/bash
# H2/O2 verification on one GPU: per case, SPARTA references on the CPU cores, then JAX.
#   bash examples/chem/h2o2/job.sh [OUTDIR]       [CASES="box2500 box3000 tube"] [SEEDS=16]
#   SPA=spa (default: the pm-gpu Kokkos build, run on the host without -k on)
#   REF=gpu   SPARTA Kokkos on the GPU instead (also the fallback if the host run fails)
#   LOCAL=1   laptop: spa_serial, one process, no srun
#   EXTRA     arguments for both codes, e.g. "--outputs 2 --every 20" (tiny run)
# Exit status 1 if a JAX run was invalid or a reference could not be made.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "${ROOT}" || exit 1
OUT="${1:-examples/mesh/cluster/logs/chemfwd}"
SEEDS="${SEEDS:-16}"
read -r -a size <<< "${EXTRA:-}"
mkdir -p "${OUT}"
if [ -n "${LOCAL:-}" ]; then
  host=(--spa /home/aakash/sparta/sparta/build/src/spa_serial --jobs 1)
else
  module load PrgEnv-gnu cudatoolkit craype-accel-nvidia80 cray-mpich 2>/dev/null || true
  SPA="${SPA:-${PSCRATCH:-}/sparta-scaling/builds/sparta-pm-gpu-default/spa}"
  run="srun --overlap -N 1 -n 1 --gpus-per-node=${SLURM_GPUS_ON_NODE:-4}"
  host=(--spa "${SPA}" --jobs "${JOBS:-8}" --launch "${run} -c 2")
  lane="${CUDA_VISIBLE_DEVICES:-0}"
  gpu=(--spa "${SPA}" --jobs 1 --kokkos
    --launch "${run} -c 16 env CUDA_VISIBLE_DEVICES=${lane}")
fi

reference() { # case output
  if [ "${REF:-host}" != gpu ]; then
    python3 -m examples.chem.h2o2.sparta_ref "$1" --seeds "${SEEDS}" "${size[@]}" "${host[@]}" --output "$2" &&
      return 0
    [ -n "${LOCAL:-}" ] && return 1
    echo "host SPARTA failed; using Kokkos on the GPU"
  fi
  python3 -m examples.chem.h2o2.sparta_ref "$1" --seeds "${SEEDS}" "${size[@]}" "${gpu[@]}" --output "$2"
}

failed=0
for case in ${CASES:-box2500 box3000 tube}; do
  ref="${OUT}/h2o2_${case}_sparta.json"
  extra=()
  if reference "${case}" "${ref}"; then extra=(--reference "${ref}"); else failed=1; fi
  if [ "${case}" = tube ]; then
    cmd=(python3 -m examples.chem.h2o2.tube)
  else
    cmd=(python3 -m examples.chem.h2o2.reactor "${case}")
  fi
  "${cmd[@]}" --seeds "${SEEDS}" --batch "${SEEDS}" "${size[@]}" "${extra[@]}" \
    --output "${OUT}/h2o2_${case}.json" || failed=1
done
exit "${failed}"
