#!/usr/bin/env bash
# Run from repo root. One compiler at a time. Absolute deadline across retries.
set -u
D=scratch/fitgate/local_run
mkdir -p "$D"/{logs,local80,smoke,cache}
exec 9>"$D/lock"
flock -n 9 || exit 1
echo $$ >"$D/pid"
end=$(($(date +%s)+14400))
date -d "@$end" >"$D/deadline"
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MPLCONFIGDIR="/tmp/wallref_mpl"
export JAX_COMPILATION_CACHE_DIR="$PWD/$D/cache"
log(){ echo "$(date -Is) $*" | tee -a "$D/status"; }
report(){
  python scratch/fitgate/reference_report.py --out "$D/local80/matched" >"$D/matched.csv" 2>>"$D/logs/report.log"
  python scratch/fitgate/reference_report.py --out "$D/smoke" --smoke >"$D/smoke.csv" 2>>"$D/logs/report.log"
}
run(){
  local name=$1 device=$2 cap=$3
  shift 3
  local left=$((end-$(date +%s)))
  if ((left<100)); then report; log finished; exit 0; fi
  ((cap>left)) && cap=$left
  log "start $name $device $cap $*"
  JAX_PLATFORMS=$device timeout -k 20s "$cap" python "$@" >>"$D/logs/$name.log" 2>&1
  local rc=$?
  log "exit $name $rc"
  report
  return "$rc"
}
log "started PID $$ until $(cat "$D/deadline")"
# On the initial invocation collect the current experiments before increasing density.
for job in "$@"; do
  while test -r "/proc/$job/cmdline" && grep -aq 'scratch/fitgate/reference_' "/proc/$job/cmdline" && (( $(date +%s)<end-100 )); do
    sleep 10
  done
done
cp /tmp/reference_pilot/reference_*jsonl /tmp/reference_exact/reffd*jsonl "$D/smoke/" 2>/dev/null || true
cp /tmp/{recursive,exact}.log "$D/logs/" 2>/dev/null || true
report
A=scratch/fitgate/reference_gate.py
F=scratch/fitgate/reference_fd.py
G=scratch/fitgate/reference_activity.py
m25=(--local --out "$D" --gate c25_spec_m2 --mixed --modes base flight project damped combined)
run fast0 cpu 2700 "$A" "${m25[@]}" --seeds 0 2
run fd0 cpu 2100 "$F" --local --out "$D" --seeds 0 2
run support cpu 900 "$G" --local
run diffuse cuda 2700 "$A" --local --out "$D" --gate c10_diff --mixed --modes base flight damped --seeds 0 2 ||
  run diffuse_retry cpu 1700 "$A" --local --out "$D" --gate c10_diff --mixed --modes base flight damped --seeds 0 2
run spec cpu 1800 "$A" --local --out "$D" --gate c10_spec --mixed --modes base flight project damped --seeds 0 2
run fast_resume cpu 2000 "$A" "${m25[@]}" --seeds 0 2
run fd_resume cpu 1800 "$F" --local --out "$D" --seeds 0 2
for i in {2..30..2}; do
  run "fast$i" cpu 1800 "$A" "${m25[@]}" --seeds "$i" "$((i+2))"
  run "fd$i" cpu 1800 "$F" --local --out "$D" --seeds "$i" "$((i+2))"
done
log finished
