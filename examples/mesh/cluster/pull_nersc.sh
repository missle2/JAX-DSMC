#!/usr/bin/env bash
# Pull the run data from the NERSC Perlmutter checkout into this one: pull_results.sh with
# NERSC's host and paths (password + one-time code, asked once; pull only, newer local files kept).
#
#   bash examples/mesh/cluster/pull_nersc.sh              # results (mesh + paper) and job logs
#   DRY=1 bash examples/mesh/cluster/pull_nersc.sh        # list what would change, copy nothing
#   bash examples/mesh/cluster/pull_nersc.sh examples/mesh/results/fitgate/level   # just this path
#
# Files under git are skipped (SKIP_TRACKED): a fresh clone dates them later than the local
# copies, so --update alone would overwrite local edits.  Overrides: REMOTE_USER, HOST, REMOTE_DIR.
set -euo pipefail
export REMOTE_USER=${REMOTE_USER:-aajain}
export HOST=${HOST:-perlmutter.nersc.gov}
export REMOTE_DIR=${REMOTE_DIR:-/global/homes/a/aajain/JAX-DSMC-main}
export SKIP_TRACKED=${SKIP_TRACKED-1}
[ $# -gt 0 ] || set -- examples/mesh/results examples/paper/results examples/mesh/cluster/logs
exec bash "$(dirname "${BASH_SOURCE[0]}")/pull_results.sh" "$@"
