#!/bin/bash
# Submit the packed-storage gate (bench/lowprec_gate.py): one A100, shared QOS, 20 min limit
# (at most 0.09 node-hours).  From the repository root on Perlmutter:
#   ACCOUNT=m1234_g bash bench/jobs/lowprec.sh            # DRY=1: print the sbatch line only
#   PARTS=AE ACCOUNT=... bash bench/jobs/lowprec.sh       # only some parts (default AEFDBC)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PLATFORM=pm-gpu
PARTS="${PARTS:-AEFDBC}"
mkdir -p joblogs bench/plans/pm-gpu
PLAN="${PWD}/bench/plans/pm-gpu/lowprec-${PARTS}-$(date +%m%d%H%M%S).plan"
# expanded inside the job by bench.sbatch, not here
# shellcheck disable=SC2016
echo 'timeout 1080 $(pf_launch 1 1 bind) python3 bench/lowprec_gate.py --out "${RESULTS_DIR}/lowprec" --parts '"${PARTS}" > "${PLAN}"
read -r -a res <<< "$(bash -c 'source bench/env/platforms.sh > /dev/null && pf_resources_shared 1')"
cmd=(sbatch "${res[@]}" --time=00:20:00 --job-name=lowprec-pm-gpu "--output=${PWD}/joblogs/%x_%j.out"
  "--export=ALL,PLATFORM=pm-gpu,PLAN=${PLAN}" bench/jobs/bench.sbatch)
printf '+'; printf ' %q' "${cmd[@]}"; echo
[ "${DRY:-0}" = 1 ] || "${cmd[@]}"
