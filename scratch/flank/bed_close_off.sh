#!/bin/bash
# clean closure: terms (no difference), switched difference at small h, silhouette from the passing profile
# bed_close.sh CASE DT_FACTOR TERM_S FD_S GRAZE_S SEED ; run from the repo root; at most 6 threads under the shared lock
L="bash ../run_locked.sh cpu"; O=/tmp/own/cl; mkdir -p $O; t=$1_$2o_$6
FLANK=1 NOFD=1 BAND=0.002 $L /tmp/own/bed_flow3o $1 6 $3 0.025 1 $6 $2 > $O/terms_$t.txt 2>/dev/null
FLANK=1 FDONLY=1 $L /tmp/own/bed_flow3o $1 6 $4 0.025 1 $((${6}+20)) $2 > $O/fd_$t.txt 2>/dev/null
$L /tmp/own/bed_grazeo $1 6 $5 -1 1 $((${6}+40)) $2 > $O/graze_$t.txt 2>/dev/null
