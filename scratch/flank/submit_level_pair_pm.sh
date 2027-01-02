#!/usr/bin/env bash
# From the synchronized Perlmutter checkout. Dry run unless SUBMIT=1.
set -euo pipefail
cd "$(dirname "$0")/../.."
gpus=${GPUS:-4}
case "$gpus" in
    1) qos=shared ;;
    4) qos=${QOS:-regular} ;;
    *) echo "GPUS must be 1 or 4" >&2; exit 2 ;;
esac
mkdir -p examples/mesh/cluster/logs
plan=$(mktemp examples/mesh/cluster/logs/levelpair.XXXXXXXX)
python3 scratch/flank/level_pair_cases.py "${1:-all}" "${SEEDS:-4}" "${SKIP_SEEDS:-0}" > "$plan.tasks"
while IFS=$'\t' read -r name task; do
    cmd='set -eu; export PYTHONPATH=.:scratch/fitgate:scratch/flank OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cuda,cpu;'
    if [[ $task == scratch/flank/* ]]; then
        cmd+=' export PAIR_LIB=$(mktemp /tmp/pair.XXXXXXXX.so); trap '\''rm -f "$PAIR_LIB"'\'' EXIT; g++ -O3 -std=c++17 -fPIC -shared scratch/flank/pair_kernel.cpp -o "$PAIR_LIB";'
    fi
    bash -n -c "$cmd python3 -u $task"
    printf '%s\t%s python3 -u %s\n' "$name" "$cmd" "$task" >> "$plan"
done < "$plan.tasks"
split -l "$gpus" -d -a 3 "$plan" "$plan."
for part in "$plan".[0-9][0-9][0-9]; do
    label=$(head -1 "$part" | cut -f1)
    command=(sbatch -A "${ACCOUNT:-m1266_g}" -C "${CONSTRAINT:-gpu&hbm80g}" -q "$qos" --gpus-per-node="$gpus" -t "${LIMIT:-04:00:00}" --job-name="$label" --export=ALL,PLAN="$part" examples/mesh/cluster/perlmutter.sbatch)
    if [[ "${SUBMIT:-0}" == 1 ]]; then
        "${command[@]}"
    else
        printf '%q ' "${command[@]}"
        printf '\n'
    fi
done
