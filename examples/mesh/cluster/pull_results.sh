#!/usr/bin/env bash
# Pull the run data from the CURC checkout into this checkout.  Since 2026-10-21 this is the
# ONLY way run data moves: git carries code, docs, figures and analyses, and everything the
# jobs write (results/optimize*, cluster/logs, scratch/*/cluster) is in .gitignore -- commit
# after a pull without picking up data, and the cluster's `git pull` never meets the files its
# jobs keep writing.
#
#   bash examples/mesh/cluster/pull_results.sh            # results (mesh + paper), logs, figures, scratch/*/cluster
#   DRY=1 bash examples/mesh/cluster/pull_results.sh      # list what would change, copy nothing
#   WARM=1 bash examples/mesh/cluster/pull_results.sh     # also the optimisers' warm-start gas
#   bash examples/mesh/cluster/pull_results.sh examples/mesh/results/optimize   # just these paths
#
# The warm starts (<run>/warm/seed<i>.npz, ~0.2 GB per seed, rewritten every iterate) only
# resume a run on the cluster; they are skipped unless WARM=1.  scratch/<probe>/cluster/ (the
# probes' job outputs) and scratch/fitlab/cache_slim/ (the fit lab's slimmed dumps) are
# pulled with the default paths or by naming "scratch".
#
# Password + Duo authentication, no keys: one ssh connection is opened (you authenticate once)
# and every rsync goes through it; it is closed on exit.  Pull only: nothing on the cluster
# is touched, and nothing here is deleted.  A local file newer than the cluster's copy is kept
# (--update).  Overrides: REMOTE_USER, HOST (e.g. dtn.rc.colorado.edu for big pulls), REMOTE_DIR.
set -euo pipefail

REMOTE_USER=${REMOTE_USER:-aaja8389}
HOST=${HOST:-login.rc.colorado.edu}
REMOTE_DIR=${REMOTE_DIR:-/projects/aaja8389/JAX-DSMC}
LOCAL_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)

if [ $# -gt 0 ]; then
    PATHS=("$@")
else
    PATHS=(examples/mesh/results examples/paper/results examples/mesh/cluster/logs examples/mesh/figures
           scratch)
fi

CTL="${TMPDIR:-/tmp}/jaxdsmc-pull-$$.sock"
SSH=(ssh -o ControlPath="$CTL" -o PubkeyAuthentication=no)
"${SSH[@]}" -o ControlMaster=yes -o ControlPersist=yes -fN "$REMOTE_USER@$HOST"
trap '"${SSH[@]}" -O exit "$REMOTE_USER@$HOST" 2>/dev/null || true' EXIT

RSYNC=(rsync -aP --update --relative --info=stats1,progress2 --exclude .git/
       --exclude __pycache__/ -e "${SSH[*]}")
[ -n "${DRY:-}" ] && RSYNC+=(--dry-run --itemize-changes)
[ -z "${WARM:-}" ] && RSYNC+=(--exclude 'warm/seed*.npz')
# data trimmed locally to save disk (2026-11-28) stays on the cluster and is not pulled back:
# one rsync pattern per line in pull_exclude.txt (anchored at the checkout root: /examples/...)
EXCLUDE_FILE="$LOCAL_DIR/examples/mesh/cluster/pull_exclude.txt"
[ -f "$EXCLUDE_FILE" ] && RSYNC+=(--exclude-from="$EXCLUDE_FILE")
# SKIP_TRACKED=1 (pull_nersc.sh): leave the files git carries alone
if [ -n "${SKIP_TRACKED:-}" ]; then
    TRACKED=$(mktemp)
    trap 'rm -f "$TRACKED"; "${SSH[@]}" -O exit "$REMOTE_USER@$HOST" 2>/dev/null || true' EXIT
    git -C "$LOCAL_DIR" -c core.quotePath=false ls-files | sed 's|^|/|' > "$TRACKED"
    RSYNC+=(--exclude-from="$TRACKED")
fi
# scratch: only the probes' cluster outputs (the scripts come by git)
# and the fit lab's dumps (scratch/fitlab/dump.py writes scratch/fitlab/cache/, 2026-11-04;
# the other scratch/*/cache/ dirs are local figure caches and stay out)
# (2026-11-05: the transfer cases' full dumps are ~70 GB -- their slimmed copies,
# scratch/fitlab/slim.py run on the cluster, come instead; the full cache only with
# FITLAB_FULL=1; since 2026-11-27 the cluster keeps them on /scratch/alpine (env.sh's
# FITLAB_CACHE) and FITLAB_FULL no longer reaches them: rsync that directory directly, e.g.
# rsync -aP aaja8389@dtn.rc.colorado.edu:/scratch/alpine/aaja8389/JAX-DSMC/fitlab/cache/ scratch/fitlab/cache/)
SCRATCH_ONLY=(--include '/scratch/' --include '/scratch/*/' --include '/scratch/*/cluster/***'
              --include '/scratch/fitlab/cache_slim/***' --exclude '*' --prune-empty-dirs)
[ -n "${FITLAB_FULL:-}" ] && SCRATCH_ONLY=(--include '/scratch/fitlab/cache/***' "${SCRATCH_ONLY[@]}")

failed=()
for p in "${PATHS[@]}"; do
    p=${p%/}
    echo "== $p"
    # "/./" marks where --relative starts, so remote $REMOTE_DIR/$p lands at $LOCAL_DIR/$p
    extra=()
    [ "$p" = scratch ] && extra=("${SCRATCH_ONLY[@]}")
    "${RSYNC[@]}" "${extra[@]}" "$REMOTE_USER@$HOST:$REMOTE_DIR/./$p" "$LOCAL_DIR/" || failed+=("$p")
done
if [ ${#failed[@]} -gt 0 ]; then
    echo "FAILED: ${failed[*]}" >&2
    exit 1
fi
