#!/bin/bash
# Submit the packed-storage gate (bench/lowprec_gate.py) on one GPU of a shared node.  From the
# repository root on the cluster (DRY=1: print the plan and the sbatch line, submit nothing):
#   bash bench/jobs/lowprec.sh             # Perlmutter A100, all parts
#   PROFILE=1 bash bench/jobs/lowprec.sh   # Perlmutter A100, what the move costs:
#                       # speed with and without the counters, then Nsight kernel times and the
#                       # compiled program per storage (at most 0.13 node-hours)
#   COUNTERS=1 bash bench/jobs/lowprec.sh  # ways to keep the hit counters in the
#                       # move's kernel, and the attempt counts (at most 0.07 node-hours)
#   OPT=1 bash bench/jobs/lowprec.sh       # today's fp64 code: lagged hit counter, bucket starts and
#                       # collision-loop options on free / collide 33M and sphere 4M; then packed
#                       # storage with the lagged counter on collide (<= 0.07 node-hours)
#   PLATFORM=alp-h200 bash bench/jobs/lowprec.sh           # Alpine (also alp-l40): speed at 4M, 33M,
#                       # 66M and the histograms
# PARTS=AE: other parts.  Results: ${RESULTS_DIR}/lowprec (PROFILE: lowprec/profile).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PLATFORM="${PLATFORM:-pm-gpu}"
[ "${PLATFORM}" != pm-gpu ] || export ACCOUNT="${ACCOUNT:-m1266_g}"
PROFILE="${PROFILE:-0}"
case "${PLATFORM}" in
  pm-gpu) PARTS="${PARTS:-AEFDBC}"; args=""; limit=00:20:00; tmo=1080 ;;
  alp-*)  PARTS="${PARTS:-AE}"; args=" --sizes 4096000 32768000 65536000"; limit=00:30:00; tmo=1620 ;;
  *) echo "PLATFORM must be pm-gpu or alp-*"; exit 1 ;;
esac
name="lowprec-${PLATFORM}"
mkdir -p joblogs "bench/plans/${PLATFORM}"
# the plan lines are expanded inside the job by bench.sbatch, not here
# shellcheck disable=SC2016
{
  launch='$(pf_launch 1 1 bind)'; gate='python3 bench/lowprec_gate.py'; out='${RESULTS_DIR}/lowprec'
  if [ "${PROFILE}" = 1 ]; then
    PARTS=AE; name="lowprec-profile-${PLATFORM}"; limit=00:30:00
    nsys='bash ${PWD}/bench/env/nsys.sh'
    lines=("mkdir -p ${out}/profile; ${nsys} --version"
      "timeout 400 ${launch} ${gate} --out ${out} --parts AE --decks free --sizes 32768000 --variants today f64one f64one-nocount f32 p32v64 p32v64-nocount")
    for dv in free:today free:f64one free:f32 free:p32v64 free:p32v64-nocount collide:today collide:p32v64; do
      d="${dv%%:*}"; v="${dv#*:}"; rep="${out}/profile/${d}_32M_${v}"
      # command buffers off, or Nsight does not see the step loop's kernels (bench/profile_plan.py)
      lines+=("XLA_FLAGS=--xla_gpu_enable_command_buffer= timeout 240 ${launch} ${nsys} profile -t cuda,nvtx --force-overwrite true -o ${rep} ${gate} --out ${out}/profile --parts A --decks ${d} --sizes 32768000 --variants ${v} --hlo"
        "${nsys} stats --force-export=true --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum --format csv --output ${rep} ${rep}.nsys-rep > /dev/null && ls ${rep}_*.csv")
    done
  elif [ "${COUNTERS:-0}" = 1 ]; then
    PARTS=AE; name="lowprec-counters-${PLATFORM}"; limit=00:15:00
    p32v64='p32v64 p32v64-nocount p32v64-pack p32v64-fold p32v64-fold-pack'
    lines=("mkdir -p ${out}/counters"
      "timeout 420 ${launch} ${gate} --out ${out}/counters --parts AE --decks free --sizes 32768000 --hlo --variants today today-lag f64one f64one-nocount f64one-pack f64one-lag ${p32v64} p32v64-lag p32v64-fold-lag p32v32 p32v32-nocount p32v32-fold-pack p32v32-fold-lag"
      "timeout 420 ${launch} ${gate} --out ${out}/counters --parts A --decks collide --sizes 32768000 --variants today today-lag ${p32v64} p32v32 p32v32-fold-pack")
  elif [ "${OPT:-0}" = 1 ]; then
    PARTS=R; name="opt-${PLATFORM}"; limit=00:15:00
    lines=("timeout 500 ${launch} python3 bench/opt_gate.py --out \${RESULTS_DIR}/opt --parts R"
      "timeout 300 ${launch} ${gate} --out ${out}/counters --parts A --decks collide --sizes 32768000 --variants today p32v64-nocount p32v64-lag p32v64-fold-lag p32v32-fold-lag")
  else
    lines=("timeout ${tmo} ${launch} ${gate} --out ${out} --parts ${PARTS}${args}")
  fi
}
PLAN="${PWD}/bench/plans/${PLATFORM}/${name}-${PARTS}-$(date +%m%d%H%M%S).plan"
printf '%s\n' "${lines[@]}" > "${PLAN}"
read -r -a res <<< "$(bash -c 'source bench/env/platforms.sh > /dev/null && pf_resources_shared 1')"
[ "${#res[@]}" -gt 0 ] || { echo "no resources for ${PLATFORM} (see the message above)"; exit 1; }
cmd=(sbatch "${res[@]}" "--time=${limit}" "--job-name=${name}" "--output=${PWD}/joblogs/%x_%j.out"
  "--export=ALL,PLATFORM=${PLATFORM},PLAN=${PLAN}" bench/jobs/bench.sbatch)
printf '+'; printf ' %q' "${cmd[@]}"; echo
if [ "${DRY:-0}" = 1 ]; then cat "${PLAN}"; rm "${PLAN}"; else "${cmd[@]}"; fi
