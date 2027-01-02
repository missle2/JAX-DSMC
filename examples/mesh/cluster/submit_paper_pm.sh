#!/bin/bash
# Every run the paper still needs, on Perlmutter (study.py's ``paper*`` groups).
#
#   CHECK=1 bash examples/mesh/cluster/submit_paper_pm.sh          # print the jobs, submit nothing
#   bash examples/mesh/cluster/submit_paper_pm.sh                  # submit all
#   bash examples/mesh/cluster/submit_paper_pm.sh validation 2d    # only these parts
#   bash examples/mesh/cluster/submit_paper_pm.sh hold             # the schedule check alone
#
# Gates fill whole nodes (four tasks at once).  An optimisation takes one GPU of a shared node,
# so none is held idle; its limit is near its expected time and CHAIN lets it resume if it runs
# over.  Nothing needs more than 40 GB, so either kind of A100 will do -- except the settings,
# compared with paperdisk's runs seed by seed: 40 GB cards for both.
set -euo pipefail
cd "$(dirname "$0")/../../.."
S=examples/mesh/cluster/submit_pm.sh
export CONSTRAINT=gpu
one() { PACK=1 GPUS=1 QOS=shared "$@"; }
[ $# -gt 0 ] || set -- validation 2d 3d
for part in "$@"; do
  case "${part}" in
    validation)
      CONSTRAINT='gpu&hbm40g' HOURS=1 MINUTES=20 bash "$S" paperdisk
      CONSTRAINT='gpu&hbm40g' HOURS=1 MINUTES=45 PACK=9 bash "$S" papersettings
      HOURS=1 MINUTES=45 bash "$S" paperdisklong
      HOURS=0 MINUTES=50 bash "$S" papersphere
      ;;
    hold)  # not part of the default: read it before 2d and 3d are submitted again
      HOURS=5 CHAIN=2 one bash "$S" holdcheck
      ;;
    2d)
      HOURS=4 MINUTES=15 CHAIN=2 ONLY='^(band|mma|S1|w)' one bash "$S" paperopt
      HOURS=5 MINUTES=30 CHAIN=3 ONLY='^diff' one bash "$S" paperopt
      HOURS=7 MINUTES=30 CHAIN=2 ONLY='^S2' one bash "$S" paperseeds
      HOURS=14 CHAIN=2 ONLY='^S4' one bash "$S" paperseeds
      HOURS=13 MINUTES=45 CHAIN=3 ONLY='^S8' one bash "$S" paperseeds
      ;;
    3d)
      HOURS=12 CHAIN=4 ONLY='^lift' one bash "$S" paper3d
      HOURS=12 CHAIN=3 ONLY='^drag' one bash "$S" paper3d | tee /tmp/paper3d_drag.$$
      last=$(awk '/^submitted/ {id = $2} END {print id}' /tmp/paper3d_drag.$$)
      rm -f /tmp/paper3d_drag.$$
      [ -n "${last}${CHECK:-}" ] || { echo "no drag job: paperbody not submitted"; exit 1; }
      AFTER="${last:-<last drag job>}" HOURS=1 MINUTES=15 bash "$S" paperbody
      ;;
    *) echo "parts: validation hold 2d 3d"; exit 2 ;;
  esac
done
