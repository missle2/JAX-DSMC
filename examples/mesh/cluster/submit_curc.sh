#!/bin/bash
# Submit the study to CURC Alpine, one right-sized SLURM job per line of a group:
#
#   cd JAX-DSMC-adjoint                    # on a login node
#   module load slurm/alpine
#   sbatch examples/mesh/cluster/check_env.sbatch          # first: environment check
#   bash examples/mesh/cluster/submit_curc.sh sphere       # 8 jobs x 1 GPU (one per seed)
#   bash examples/mesh/cluster/submit_curc.sh mode2        # 32 jobs x 1 GPU
#   bash examples/mesh/cluster/submit_curc.sh opt          # 8 jobs x {1,2,3} GPUs (h200: {1,2,4})
#   GPU_KIND=rtx bash examples/mesh/cluster/submit_curc.sh optc   # coarser circle, fits rtx
#   bash examples/mesh/cluster/submit_curc.sh all
#   GPU_KIND=rtx bash examples/mesh/cluster/submit_curc.sh check   # check_env on that kind
#   GPU_KIND=h200 bash examples/mesh/cluster/submit_curc.sh preflight optckn optc2 squashkn2
#       # one job (PREFLIGHT_HOURS, default 2: rtx compiles slowly) on two GPUs of that kind: preflight.sh of each group on the GPUs
#       # (PREFLIGHT_GPU=1), the optimisers' toys with a two-worker pool
#
# Sizing per GPU = the node divided by its GPUs (CURC "Alpine hardware"): ah200 (4 H200,
# 128 cores, 1.5 TB) -> 32 cores, 128 GB (a quarter of the memory would be 384 GB; the
# jobs need < 20 GB); aa100 / ami100 (3 GPUs, 64 cores, 243 GB) -> 21 cores, 70 GB.
# Wall time: sphere 8 h/seed, mode2 4 h/seed, optimisation 12 h (S <= 2) / 24 h (S >= 4,
# the gpu-normal maximum; optc always 24 h); every job resumes from its artifact, so a job that hits its
# limit is simply resubmitted (`submit_curc.sh <group>` again: finished rows/iterates are
# skipped).  GPU_KIND=a100 (default, CUDA venv) -> aa100 / gpu:a100-40gb; GPU_KIND=h200
# -> ah200 / a 2g.35gb MIG slice of an H200 (GPU_KIND=h200_full: the whole card, gpu:h200,
# 32 cores, 128 GB; GPU_KIND=h200_71: a 3g.71gb slice, 16 cores, 80 GB -- the 3-D runs) (faster, but run check_env there first: on 2026-09-22 the ah200
# jobs all landed on one node whose driver refuses cuInit); GPU_KIND=mi100 -> ami100 /
# gpu:mi100 (needs a jax >= 0.4.36 module, see env.sh).  Nodes listed in bad_nodes.txt
# (written by a job's preflight) and in EXCLUDE_NODES are excluded from every submission.
# GPU_KIND=rtx_48 -> a 2g.48gb slice of an RTX PRO 6000 (artxpro6000, 16 cores, 120 GB).
# GPU_KIND=rtx_full -> one whole RTX PRO 6000 (96 GB; gres read from sinfo, GRES_TYPE/PART
# override): the paper's runs that outgrow a 3g.71gb H200 slice when no whole H200 is free.
# GPU_KIND=rtx -> the RTX PRO 6000 nodes: partition, gres name and per-GPU cores/memory are
# read from `sinfo` (the first partition whose gres mentions "rtx"; RTX_MATCH overrides the
# pattern), so nothing about those nodes is hard-coded.  They are Blackwell (sm_120): run
# `check` on them first.  The group `check` submits check_env.sbatch on the chosen kind.
# The nodes are MIG-partitioned (a 1g.24gb slice = a quarter card) and gpu-normal allows one
# slice per job, so rtx jobs get 1 GPU.  Jobs whose name is already in squeue are skipped.
# ONLY=<regex> submits just the group's jobs whose name matches (e.g. the biasgate group:
#   GPU_KIND=rtx  ONLY='^kn_(seed|fd)' bash examples/mesh/cluster/submit_curc.sh biasgate
#   GPU_KIND=h200 ONLY='hor'           bash examples/mesh/cluster/submit_curc.sh biasgate).
# Before submitting a group, run its local preflight (examples/mesh/cluster/preflight.sh
# <group>): every job kind at toy size, as job.sbatch runs it.
# QOS overrides the QOS of job.sbatch / check_env.sbatch (gpu-normal), e.g. for a new
# allocation's priority QOS.  PART / GRES_TYPE override the partition / gres name
# (GRES_TYPE=a100-80gb, ...); the partition's GPUs per node cap the GPUs of an opt job.
set -euo pipefail
GROUPS_TO_RUN=("$@")
[ ${#GROUPS_TO_RUN[@]} -eq 0 ] && { echo "usage: $0 disklevel|levelnext|wallsetting|wallregime|wallregimefd|wallconfirm|walllevelcheck|wallretryfd|wallshiftfd|walltrace|walllevel|walllevelfd|wallswitch|wallswitchfd|wallorder|wallorderfd|cellrate|cellratefd|walldepart|walldepartfd|wallsigned|wallsignedfd|wallpulsefd|wallscale|wallscalefd|wallfocus|wallfocusfd|wallnext|wallnextfd|wallplane|wallprobe|wallref|wallrate|sphere|mode2|opt|optc|squash|squashkn|biasgate|cellgate|gapgate|thingate|guardgate|shapeprof|speedprof|boxcheck|opt3dcheck|optrules3|adjbias|adjfix|adjm10|stepfd|optrc|ldopt|sph3d|lsfilter|lsfilter3d|ld3dwide|optrules|optrules2|optrules1seed|optax1seed|optcm|optct|optckn|optc2|optab|optm|squashkn2|all|check|preflight <group>..."; exit 1; }
[ "${GROUPS_TO_RUN[0]}" = "all" ] && GROUPS_TO_RUN=(sphere mode2 opt)
[ ${#GROUPS_TO_RUN[@]} -eq 1 ] && [ "${GROUPS_TO_RUN[0]}" = "check" ] && CHECK_ONLY=1
[ "${GROUPS_TO_RUN[0]}" = "preflight" ] && PREFLIGHT_GROUPS=("${GROUPS_TO_RUN[@]:1}")
# bash examples/mesh/cluster/submit_curc.sh wallref wallrate
# Pin the wall validation groups even when a login shell exports GPU_KIND or GRES_TYPE.
# Keep the ordinary group resource selection independent of these overrides.
if [[ "${GROUPS_TO_RUN[0]}" != preflight && " ${GROUPS_TO_RUN[*]} " =~ [[:space:]](disklevel|levelnext|wallsetting|wallregime|wallregimefd|wallconfirm|walllevelcheck|wallretryfd|wallshiftfd|walltrace|walllevel|walllevelfd|wallswitch|wallswitchfd|wallorder|wallorderfd|cellrate|cellratefd|walldepart|walldepartfd|wallsigned|wallsignedfd|wallpulsefd|wallscale|wallscalefd|wallfocus|wallfocusfd|wallnext|wallnextfd|wallplane|wallprobe|wallref|wallrate)[[:space:]] ]]; then
  if (( ${#GROUPS_TO_RUN[@]} > 1 )); then
    for group in "${GROUPS_TO_RUN[@]}"; do bash "$0" "$group"; done
    exit 0
  fi
  unset AFTER GRES_TYPE
  PART=artxpro6000
  if [[ "$1" == disklevel || "$1" == levelnext || "$1" == wallsetting || "$1" == wallregime || "$1" == wallconfirm || "$1" == walllevelcheck || "$1" == walltrace || "$1" == walllevel || "$1" == wallswitch || "$1" == wallorder || "$1" == cellrate || "$1" == walldepart || "$1" == wallsigned || "$1" == wallref || "$1" == wallplane || "$1" == wallnext || "$1" == wallfocus || "$1" == wallscale ]]; then GPU_KIND=rtx_48; else GPU_KIND=rtx_24; fi
fi
QOS_ARG=()
if [ -n "${QOS:-}" ]; then QOS_ARG=(--qos="${QOS}"); fi
GPU_KIND="${GPU_KIND:-a100}"
case "${GPU_KIND}" in
  h200) PART="${PART:-ah200}"; GRES="${GRES_TYPE:-h200_2g.35gb}"; CORES=10; MEM=40; PER_NODE=16 ;;
  # a whole H200 (141 GB), not a 2g.35gb MIG slice: the 3-D sphere ran out of memory on the
  # slice (opt3dcheck, 2026-10-24).  Counts against the same 4-concurrent H200 cap
  h200_full) PART="${PART:-ah200}"; GRES="${GRES_TYPE:-h200}"; CORES=32; MEM=128; PER_NODE=4 ;;
  # a 3g.71gb MIG slice (half a card, 16 cores max per GPU, 2026-10-26): the 3-D sphere_long
  # runs, ~40-50 GB estimated from the 2-D M 10 runs' ~18 GB at ~195 k slots
  h200_71) PART="${PART:-ah200}"; GRES="${GRES_TYPE:-h200_3g.71gb}"; CORES=16; MEM=80; PER_NODE=8 ;;
  a100) PART="${PART:-aa100}"; GRES="${GRES_TYPE:-a100-40gb}"; CORES=21; MEM=70; PER_NODE=3 ;;
  mi100) PART="${PART:-ami100}"; GRES="${GRES_TYPE:-mi100}"; CORES=21; MEM=70; PER_NODE=3 ;;
  rtx)
    # one line per node: "partition cpus memory_MB gres", e.g. "atesting 64 500000 gpu:rtx_pro_6000:4(S:0-1)"
    LINE="$(sinfo -h -N -o "%P %c %m %G" | grep -i "${RTX_MATCH:-rtx}" | head -1 || true)"
    [ -n "${LINE}" ] || { echo "no partition with an rtx gres in sinfo (set PART/GRES_TYPE or RTX_MATCH)"; exit 1; }
    read -r P_SINFO NCPU MEM_MB G_SINFO <<< "${LINE}"
    PART="${PART:-${P_SINFO%\*}}"
    GRES="${GRES_TYPE:-$(echo "${G_SINFO}" | cut -d: -f2)}"
    PER_NODE="$(echo "${G_SINFO}" | cut -d: -f3 | cut -d'(' -f1)"
    CORES=$((NCPU / PER_NODE)); MEM=$((MEM_MB / 1024 * 9 / 10 / PER_NODE))
    echo "rtx: partition ${PART}, gres gpu:${GRES}, ${PER_NODE}/node -> ${CORES} cores, ${MEM} GB per GPU"
    # gpu-normal allows ONE rtx MIG slice per job (sbatch Error 8, 2026-09-23): an opt job's
    # S seeds then run one after another on its slice (optimize.py --workers 1)
    PER_NODE=1 ;;
  rtx_full)
    # a whole RTX PRO 6000 (96 GB), not a 1g.24gb MIG slice (2026-10-29: the paper's Newton
    # FD gates and 3-D runs, when no whole H200 is free).  The gres is the first rtx entry of
    # `sinfo` without a MIG profile ("<k>g.<m>gb") in its name; GRES_TYPE / PART override it
    # (check: sinfo -h -o "%P %G" | grep -i rtx).  CPUs and host memory: a quarter node.
    # "partition cpus memory_MB gres_entry" per whole-card rtx gres entry (a node's %G is a
    # comma list: MIG entries and whole cards may be mixed)
    LINE="$(sinfo -h -N -o "%P %c %m %G" | grep -i "${RTX_MATCH:-rtx}" | awk -v m="${RTX_MATCH:-rtx}" '
      { n = split($4, g, ","); for (i = 1; i <= n; i++)
          if (tolower(g[i]) ~ tolower(m) && g[i] !~ /[0-9]g\.[0-9]+gb/) { print $1, $2, $3, g[i]; exit } }' \
      || true)"
    if [ -z "${LINE}" ] && { [ -z "${GRES_TYPE:-}" ] || [ -z "${PART:-}" ]; }; then
      echo "rtx_full: no whole-card rtx gres in sinfo (every rtx gres a MIG slice?); set GRES_TYPE and PART"
      exit 1
    fi
    if [ -n "${LINE}" ]; then
      read -r P_SINFO NCPU MEM_MB G_SINFO <<< "${LINE}"
    else
      P_SINFO="${PART}"; NCPU=64; MEM_MB=500000; G_SINFO="gpu:${GRES_TYPE}:4"
    fi
    PART="${PART:-${P_SINFO%\*}}"
    GRES="${GRES_TYPE:-$(echo "${G_SINFO}" | cut -d: -f2)}"
    CARDS="$(echo "${G_SINFO}" | cut -d: -f3 | cut -d'(' -f1)"
    CARDS="${CARDS:-4}"
    CORES=$((NCPU / CARDS)); MEM=$((MEM_MB / 1024 * 9 / 10 / CARDS))
    echo "rtx_full: partition ${PART}, gres gpu:${GRES}, ${CARDS} cards/node -> ${CORES} cores, ${MEM} GB per card"
    PER_NODE=1 ;;
  # a 2g.48gb MIG slice of an RTX PRO 6000 (half a card; CURC docs 2026-11-01: partition
  # artxpro6000, 16 cores and ~130 GB host memory per slice, 4 per user): the 2-D jobs past a
  # 1g.24gb slice (the diffuse M 10 circle, ~23 GB + buffers) without a whole card
  rtx_24) PART="${PART:-artxpro6000}"; GRES="${GRES_TYPE:-rtx_pro_6000_1g.24gb}"; CORES=8; MEM=60
    PER_NODE=1 ;;
  rtx_48) PART="${PART:-artxpro6000}"; GRES="${GRES_TYPE:-rtx_pro_6000_2g.48gb}"; CORES=16; MEM=120
    PER_NODE=1 ;;
  *) echo "unknown GPU_KIND ${GPU_KIND} (h200|h200_71|h200_full|a100|rtx|rtx_24|rtx_48|rtx_full|mi100)"; exit 1 ;;
esac
# a venv active in the submitting shell would ride into every job (--export=ALL) and break
# env.sh's `module purge` (2026-10-22, see env.sh): submit without it
if [ -n "${VIRTUAL_ENV:-}" ]; then
  echo "dropping the active venv ${VIRTUAL_ENV} from the jobs' environment"
  PATH="$(echo "${PATH}" | tr ':' '\n' | grep -vxF "${VIRTUAL_ENV}/bin" | paste -sd: -)"
  unset VIRTUAL_ENV VIRTUAL_ENV_PROMPT PYTHONHOME
fi
# study.py needs python >= 3.8 (annotations); the login node's /usr/bin/python3 is 3.6, so
# use the jobs' venv interpreter (PYTHON overrides).
PY="${PYTHON:-${JAX_VENV:-/projects/${USER}/jax-env}/bin/python3}"
[ -x "${PY}" ] || PY=python3
"${PY}" -c 'import sys; sys.exit(sys.version_info < (3, 8))' || { echo "${PY} is $("${PY}" -V); need >= 3.8 (set PYTHON or JAX_VENV)"; exit 1; }
mkdir -p examples/mesh/cluster/logs
if [ -n "${CHECK_ONLY:-}" ]; then
  sbatch "${QOS_ARG[@]}" --partition="${PART}" --gres="gpu:${GRES}:1" \
    --export=ALL,GPU_KIND="${GPU_KIND}" examples/mesh/cluster/check_env.sbatch
  exit 0
fi
if [ -n "${PREFLIGHT_GROUPS+x}" ]; then
  [ ${#PREFLIGHT_GROUPS[@]} -gt 0 ] || { echo "usage: $0 preflight <group>..."; exit 1; }
  n=$((PER_NODE < 2 ? PER_NODE : 2))
  # no commas in CMD: sbatch --export splits on them
  CMD="rc=0; for g in ${PREFLIGHT_GROUPS[*]}; do PREFLIGHT_GPU=1 PREFLIGHT_WORKERS=${n} bash examples/mesh/cluster/preflight.sh \${g} || rc=1; done; exit \${rc}"
  sbatch --job-name="preflight_${GPU_KIND}" "${QOS_ARG[@]}" \
    --partition="${PART}" --gres="gpu:${GRES}:${n}" \
    --cpus-per-task=$((CORES * n)) --mem="$((MEM * n))G" --time="0${PREFLIGHT_HOURS:-2}:00:00" \
    --export=ALL,CMD="${CMD}",GPU_KIND="${GPU_KIND}" \
    examples/mesh/cluster/job.sbatch
  exit 0
fi
# nodes a preflight found unusable, plus anything the caller names
BAD_FILE=examples/mesh/cluster/bad_nodes.txt
EXCLUDE="$(cat "${BAD_FILE}" 2>/dev/null | sort -u | paste -sd, -)"
if [ -n "${EXCLUDE_NODES:-}" ]; then EXCLUDE="${EXCLUDE:+${EXCLUDE},}${EXCLUDE_NODES}"; fi
EXCLUDE_ARG=()
if [ -n "${EXCLUDE}" ]; then EXCLUDE_ARG=(--exclude="${EXCLUDE}"); echo "excluding ${EXCLUDE}"; fi
SUBMITTED=()
DEFERRED=()
for group in "${GROUPS_TO_RUN[@]}"; do
  case "${group}" in
    sphere) HOURS=8 ;;
    disklevel|levelnext|wallsetting|wallregime|wallregimefd|wallconfirm|walllevelcheck|wallretryfd|wallshiftfd|walltrace|walllevel|walllevelfd|wallswitch|wallswitchfd|wallorder|wallorderfd|cellrate|cellratefd|walldepart|walldepartfd|wallsigned|wallsignedfd|wallpulsefd|wallscale|wallscalefd|wallfocus|wallfocusfd|wallnext|wallnextfd|wallplane|wallprobe|wallref|wallrate) HOURS=24 ;;
    mode2) HOURS=4 ;;
    opt|optc) HOURS=24 ;;
    squash|squashkn|squashkn2|optckn|optc2|optab|optm|optrules|optrules2|optrules1seed|optax1seed|optcm|optct|optrules3|adjfix|optrc|ldopt|sph3d|lsfilter|lsfilter3d|ld3dwide|dlh3d|fitgate|diffchk|m2chk|m2split|silfix|termchk|termvol|bumpchk|dlhe|dlhp|fitlab|fitlab2|fitlab3|fitlab4|shiftfd|knntune|speclab|speclab2|knnlong|wallframe|wfmem|diffsw|hitsel|splitfd|splitlin|splitsw|pulse|volh|bumpsw|routefd|velfd|shiftw|swh|volh2|specsil|vslip|slipt|roff|roffsw|machsw|volo|machsw2) HOURS=24 ;;
    bitchk|ellchk|multichk|ellprobe|sparse|orderkn|shiftf|orderdump|loo|orderwall|volmap) HOURS=3 ;;
    biasgate|cellgate|gapgate|thingate|guardgate|shapeprof|speedprof|boxcheck|opt3dcheck|adjbias|adjm10|stepfd) HOURS=12 ;;
    # the paper's groups (2026-10-28): STUDY_MODULE=examples.paper.cluster.study
    paper_fd) HOURS=12 ;;
    paper_*|paperthick|paperopt|paperseeds|paper3d) HOURS=24 ;;
    *) echo "unknown group ${group}"; exit 1 ;;
  esac
  # the finer circle (240 k slots x 300 captured steps) peaks above a 24 GB MIG slice: the
  # captured forward alone is 18.7 GB after rematerialisation and ran out of memory on every
  # rtx opt job (2026-09-23).  The sphere (50 k slots) fits.  optrules2 / optrules1seed
  # (2026-10-20): the optm free-box problems, ~18 GB on the H200 slices per the user's Slurm
  # reports -- allowed on rtx; an out-of-memory job fails in its first iterate and resumes
  # elsewhere (a100 / h200).
  if [ "${GPU_KIND}" = "rtx" ] && [ "${group}" != "sphere" ] && [ "${group}" != "optc" ] \
      && [ "${group}" != "squash" ] && [ "${group}" != "squashkn" ] \
      && [ "${group}" != "biasgate" ] && [ "${group}" != "cellgate" ] \
      && [ "${group}" != "gapgate" ] && [ "${group}" != "thingate" ] \
      && [ "${group}" != "guardgate" ] && [ "${group}" != "shapeprof" ] \
      && [ "${group}" != "speedprof" ] && [ "${group}" != "boxcheck" ] \
      && [ "${group}" != "opt3dcheck" ] && [ "${group}" != "adjbias" ] \
      && [ "${group}" != "adjfix" ] && [ "${group}" != "adjm10" ] && [ "${group}" != "stepfd" ] \
      && [ "${group}" != "optrc" ] && [ "${group}" != "ldopt" ] && [ "${group}" != "lsfilter" ] \
      && [ "${group}" != "optckn" ] && [ "${group}" != "optc2" ] && [ "${group}" != "optab" ] \
      && [ "${group}" != "squashkn2" ] && [ "${group}" != "optrules2" ] \
      && [ "${group}" != "optrules1seed" ] && [ "${group}" != "optax1seed" ] \
      && [ "${group}" != "optcm" ] && [ "${group}" != "optct" ] \
      && [ "${group}" != "optrules3" ] && [ "${group}" != "fitgate" ] && [ "${group}" != "diffchk" ] \
      && [ "${group}" != "m2chk" ] && [ "${group}" != "m2split" ] \
      && [ "${group}" != "silfix" ] && [ "${group}" != "bitchk" ] \
      && [ "${group}" != "ellchk" ] && [ "${group}" != "multichk" ] \
      && [ "${group}" != "ellprobe" ] \
      && [ "${group}" != "termchk" ] && [ "${group}" != "termvol" ] \
      && [ "${group}" != "bumpchk" ] && [ "${group}" != "fitlab" ] \
      && [ "${group}" != "shiftfd" ] && [ "${group}" != "fitlab2" ] \
      && [ "${group}" != "knntune" ] && [ "${group}" != "speclab" ] \
      && [ "${group}" != "speclab2" ] && [ "${group}" != "splitfd" ] && [ "${group}" != "splitlin" ] && [ "${group}" != "splitsw" ] && [ "${group}" != "pulse" ] && [ "${group}" != "volh" ] && [ "${group}" != "bumpsw" ] && [ "${group}" != "routefd" ] && [ "${group}" != "velfd" ] && [ "${group}" != "shiftw" ] && [ "${group}" != "swh" ] && [ "${group}" != "volh2" ] && [ "${group}" != "specsil" ] && [ "${group}" != "vslip" ] && [ "${group}" != "slipt" ] && [ "${group}" != "shiftf" ] && [ "${group}" != "roff" ] && [ "${group}" != "roffsw" ] && [ "${group}" != "machsw" ] && [ "${group}" != "volo" ] && [ "${group}" != "machsw2" ] && [ "${group}" != "sparse" ] && [ "${group}" != "orderkn" ] && [ "${group}" != "orderdump" ] && [ "${group}" != "loo" ] && [ "${group}" != "orderwall" ] && [ "${group}" != "wallframe" ] && [ "${group}" != "volmap" ] && [ "${group}" != "wfmem" ] && [ "${group}" != "hitsel" ] \
      && [[ "${group}" != paper_* ]]; then
    echo "skip ${group}: the finer circle needs > 24 GB, more than an rtx MIG slice (use optc or a100/h200)"
    continue
  fi
  # STUDY_MODULE: another study's group list (examples.paper.cluster.study: the paper's runs)
  STUDY=("${PY}" -m "${STUDY_MODULE:-examples.mesh.cluster.study}" --group "${group}" \
    --gpus-per-node "${PER_NODE}")
  mapfile -t NAMES < <("${STUDY[@]}" --names)
  mapfile -t CMDS < <("${STUDY[@]}" --list)
  mapfile -t GPUS < <("${STUDY[@]}" --gpus | awk '{print $2}')
  [ ${#NAMES[@]} -gt 0 ] && [ ${#NAMES[@]} -eq ${#CMDS[@]} ] || { echo "no jobs listed for ${group}"; exit 1; }
  # a job of the same name already queued or running writes the same artifact: skip it
  QUEUED="$(squeue -h -u "${USER}" -o "%j" 2>/dev/null || true)"
  for i in "${!NAMES[@]}"; do
    # ONLY=<regex>: submit just the matching jobs of the group (slot parts onto free queues)
    if [ -n "${ONLY:-}" ] && ! grep -Eq "${ONLY}" <<< "${NAMES[$i]}"; then continue; fi
    if grep -qx "${group}_${NAMES[$i]}" <<< "${QUEUED}"; then
      echo "skip ${group}_${NAMES[$i]}: already queued"; continue
    fi
    # AFTER=<regex>: post-processing (numpy) that waits for the rest of this submission
    if [ -n "${AFTER:-}" ] && grep -Eq "${AFTER}" <<< "${NAMES[$i]}"; then
      DEFERRED+=("${group}_${NAMES[$i]}"$'\t'"${CMDS[$i]}"); continue
    fi
    n="${GPUS[$i]}"
    hours="${HOURS}"
    if [ "${group}" = "opt" ] && [ "${n}" -le 2 ]; then hours=12; fi
    id=$(sbatch --parsable --job-name="${group}_${NAMES[$i]}" "${EXCLUDE_ARG[@]}" "${QOS_ARG[@]}" \
      --partition="${PART}" --gres="gpu:${GRES}:${n}" \
      --cpus-per-task=$((CORES * n)) --mem="$((MEM * n))G" --time="${hours}:00:00" \
      --export=ALL,CMD="${CMDS[$i]}",GPU_KIND="${GPU_KIND}" \
      examples/mesh/cluster/job.sbatch)
    echo "Submitted batch job ${id} (${group}_${NAMES[$i]})"
    SUBMITTED+=("${id%%;*}")
  done
done
# the AFTER jobs: one CPU node each (CPU_PART, default acpu; CPU_QOS default cpu-normal), once every job above has ended (afterany: a
# failed dump still leaves the others to slim)
# AFTER_IDS=<id:id:...>: also wait on jobs of an earlier submission (resubmitting only the AFTER
# jobs: ONLY=<their regex>)
if [ -n "${AFTER_IDS:-}" ]; then IFS=: read -r -a _ids <<< "${AFTER_IDS}"; SUBMITTED+=("${_ids[@]}"); fi
for entry in "${DEFERRED[@]}"; do
  name=${entry%%$'\t'*}; cmd=${entry#*$'\t'}
  dep=()
  if [ ${#SUBMITTED[@]} -gt 0 ]; then dep=(--dependency="afterany:$(IFS=:; echo "${SUBMITTED[*]}")"); fi
  sbatch --job-name="${name}" "${dep[@]}" --partition="${CPU_PART:-acpu}" --qos="${CPU_QOS:-cpu-normal}" \
    --cpus-per-task=4 --mem=32G --time="${AFTER_HOURS:-4}:00:00" \
    --export=ALL,CMD="${cmd}",GPU_KIND="${GPU_KIND}",CPU_JOB=1 \
    examples/mesh/cluster/job.sbatch
  echo "  ^ ${name} after ${#SUBMITTED[@]} job(s)"
done
