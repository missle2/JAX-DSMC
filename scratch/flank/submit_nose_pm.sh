#!/bin/bash
# Paired disk adjoints, one GPU per gate and seed. Dry-run by default.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p examples/mesh/cluster/logs
plan=$(mktemp examples/mesh/cluster/logs/nose.XXXXXXXX)
test -s scratch/flank/nose_pilot.json.gz
for gate in c10_diff_kn10_m2 c10_hot_m2 c25_diff_m2; do
    for seed in 2048 2049 2050 2051; do
        name="nose_${gate}_s${seed}"
        cmd='set -eu; export JAX_PLATFORMS=cuda,cpu PYTHONPATH=.:scratch/fitgate:scratch/flank OPENBLAS_NUM_THREADS=1; export TRANSPORT_LIB=$(mktemp /tmp/nose.XXXXXXXX.so); trap '\''rm -f "$TRANSPORT_LIB"'\'' EXIT; g++ -O3 -std=c++17 -shared -fPIC scratch/flank/return_transport.cpp -o "$TRANSPORT_LIB";'
        printf '%s\t%s python3 scratch/flank/nose_gate.py %s --seeds %d %d\n' "$name" "$cmd" "$gate" "$seed" "$((seed+1))" >> "$plan"
    done
done
split -l 4 -d -a 2 "$plan" "$plan."
for part in "$plan".[0-9][0-9]; do
    gate=$(head -1 "$part" | cut -f1)
    command=(sbatch -A "${ACCOUNT:-m1266_g}" -C "${CONSTRAINT:-gpu&hbm40g}" -q "${QOS:-regular}" -t 01:00:00 --job-name="$gate" --export=ALL,PLAN="$part" examples/mesh/cluster/perlmutter.sbatch)
    if [[ "${SUBMIT:-0}" == 1 ]]; then
        "${command[@]}"
    else
        printf '%q ' "${command[@]}"
        printf '\n'
        while IFS=$'\t' read -r name cmd; do bash -n -c "$cmd"; done < "$part"
    fi
done
