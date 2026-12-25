#!/bin/bash
# SPARTA on the tube of profile_gpu.py (steps 0-250, 250-350, 350-500), logs to OUTDIR.
#   [SPA=spa] [SCALES="1 4 16 64"] [SEEDS="101 102 103"] [CASES="yes no"] bash sparta_tube.sh OUTDIR
# Kokkos on the GPU that perlmutter.sbatch gave this line; SERIAL=1 runs spa_serial on one core.
# Build: bench/env/build_sparta.sh of the sparta-match branch, PLATFORM=pm-gpu.
set -uo pipefail
OUT="${1:?output directory}"; mkdir -p "${OUT}"
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
SPA="${SPA:-${PSCRATCH:-}/sparta-scaling/builds/sparta-pm-gpu-default/spa}"
[ -x "${SPA}" ] || { echo "no SPARTA at ${SPA} (set SPA)"; exit 1; }
if [ -n "${SERIAL:-}" ]; then
  launch=(); kokkos=()
else
  module load PrgEnv-gnu cudatoolkit craype-accel-nvidia80 cray-mpich 2>/dev/null || true
  export MPICH_GPU_SUPPORT_ENABLED=1
  # the step sees the whole node (other lines run beside it), then only this line's GPU
  export LANE_GPU="${CUDA_VISIBLE_DEVICES:-0}"
  # shellcheck disable=SC2016
  launch=(srun --overlap -N 1 -n 1 -c 16 --gpus-per-node="${SLURM_GPUS_ON_NODE:-4}"
          bash -c 'CUDA_VISIBLE_DEVICES=${LANE_GPU} exec "$@"' _)
  kokkos=(-k on g 1 -sf kk -pk kokkos react/retry yes)  # without: aborts when reactions outgrow
fi
failed=0
for chem in ${CASES:-yes no}; do
  for k in ${SCALES:-1 4 16 64}; do
    for seed in ${SEEDS:-101 102 103}; do
      log="${OUT}/tube_${chem}_x${k}_s${seed}.log"
      "${launch[@]}" "${SPA}" -in "${ROOT}/examples/chem/bench/in.tube_bench" -log "${log}" \
        -screen "${log%.log}.screen" "${kokkos[@]}" -v seed "${seed}" -v datadir "${ROOT}/examples/chem/data" \
        -v nhi 1e23 -v thi 15000 -v nlo 1e22 -v tlo 300 -v fnum 5e11 -v dt 2e-9 \
        -v lx "$(awk "BEGIN{print 0.01*${k}}")" -v nx $((500 * k)) -v chem "${chem}" < /dev/null
      n=$(grep -c "^Loop time" "${log}")
      [ "${n}" -eq 3 ] || { echo "FAILED ${log}"; tail -4 "${log%.log}.screen"; failed=1; continue; }
      echo "chem ${chem} x${k} seed ${seed}: $(awk '/^Loop time/ {printf "%.3f ms/step (%s steps, %s particles)  ",
        1e3*$4/$9, $9, $12}' "${log}")"
    done
  done
done
exit "${failed}"
