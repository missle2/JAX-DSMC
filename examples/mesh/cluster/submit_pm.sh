#!/bin/bash
# Submit study groups to NERSC Perlmutter as many small one-node jobs (perlmutter.sbatch: each
# runs its PACK tasks at once, one per A100).
#
#   [ACCOUNT=m1266_g] [HOURS=1] [ONLY='regex'] [PACK=4] \
#     bash examples/mesh/cluster/submit_pm.sh GROUP [GROUP ...]
#
# CHECK=1 prints the plan (names and commands) and the sbatch line without submitting.
# ACCOUNT: m1266_g charges the GPU nodes (these jobs); m1266 is the CPU-node account.
# CONSTRAINT defaults to 40 GB A100 nodes (gpu&hbm40g), QOS to regular.
# CHAIN=n submits every job n times, each to start when the one before has ended: a task that
# resumes goes on past a short limit, and a finished one ends at once.  AFTER=jobid: start after it.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ $# -ge 1 ] || { echo "usage: ACCOUNT=... HOURS=... bash $0 GROUP [GROUP ...]"; exit 2; }
HOURS="${HOURS:-1}"  # per job (MINUTES adds minutes)
mkdir -p examples/mesh/cluster/logs
PLAN="examples/mesh/cluster/logs/pm_$(IFS=-; echo "$*")_$(date +%Y%m%d_%H%M%S)_$$.plan"  # $$: two calls a second
: > "${PLAN}"
for group in "$@"; do
  mapfile -t NAMES < <(python3 -m examples.mesh.cluster.study --group "${group}" --names)
  mapfile -t CMDS < <(python3 -m examples.mesh.cluster.study --group "${group}" --list)
  for i in "${!NAMES[@]}"; do
    if [ -n "${ONLY:-}" ] && ! [[ "${NAMES[$i]}" =~ ${ONLY} ]]; then continue; fi
    printf '%s\t%s\n' "${NAMES[$i]}" "${CMDS[$i]}" >> "${PLAN}"
  done
done
n=$(grep -c . "${PLAN}" || true)
[ "${n}" -gt 0 ] || { echo "no jobs selected"; exit 1; }
# many small jobs (Slurm slots them in ahead of big ones): PACK plan lines per node job, one per
# GPU (size the tasks so the PACK of a job take about as long: ~30 min each); PACK=1 GPUS=1
# QOS=shared runs each task alone on a quarter node
PACK="${PACK:-4}"
GPUS="${GPUS:-4}"
split -l "${PACK}" -d -a 3 "${PLAN}" "${PLAN}."
jobs=("${PLAN}".[0-9][0-9][0-9])
echo "${n} tasks -> ${#jobs[@]} jobs of ${PACK} (${GPUS} GPU(s) each), ${HOURS} h limit -> ${PLAN}.*"
for part in "${jobs[@]}"; do
  first=$(head -1 "${part}" | cut -f1)
  SB=(sbatch -A "${ACCOUNT:-m1266_g}" -C "${CONSTRAINT:-gpu&hbm40g}"
      -q "${QOS:-regular}" -t "$(printf '%02d:%02d:00' "${HOURS%.*}" "${MINUTES:-0}")"
      --gpus-per-node="${GPUS}" --job-name="pm_${first}" --export=ALL,PLAN="${part}"
      examples/mesh/cluster/perlmutter.sbatch)
  if [ -n "${CHECK:-}" ]; then
    echo "$(cut -f1 "${part}" | paste -sd' ' -)"
    echo "  ${SB[*]}  (x${CHAIN:-1}${AFTER:+, after ${AFTER}})"
    continue
  fi
  id="${AFTER:-}"
  for ((c = 0; c < ${CHAIN:-1}; c++)); do
    id=$("${SB[@]:0:1}" --parsable ${id:+--dependency=afterany:${id}} "${SB[@]:1}")
    id="${id%%;*}"
    echo "submitted ${id} (${first})"
  done
done
