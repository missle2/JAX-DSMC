#!/usr/bin/env bash
# Pull this branch's job logs and results (chemprof, ...) from its Perlmutter clone: main's
# examples/mesh/cluster/pull_nersc.sh with the chem clone's directory.  Pull only.
#
#   bash examples/chem/bench/pull_nersc.sh            # DRY=1 lists without copying
#
# REMOTE_DIR if the clone is elsewhere.
set -euo pipefail
export REMOTE_DIR=${REMOTE_DIR:-/global/homes/a/aajain/JAX-DSMC-chem}
[ $# -gt 0 ] || set -- examples/mesh/cluster/logs
exec bash "$(dirname "${BASH_SOURCE[0]}")/../../mesh/cluster/pull_nersc.sh" "$@"
