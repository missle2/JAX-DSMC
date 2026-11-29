#!/bin/bash
# Per-kernel HIP resource usage of SPARTA's Kokkos kernels from a VARIANT=resusage build log:
#   bash bench/resusage_summary.sh /projects/$USER/sparta-scaling/builds/sparta-alp-mi100-res.build.log
# Columns: scratch [bytes/lane], VGPRs, AGPRs, VGPR spill, occupancy [waves/SIMD], dynamic stack,
# kernel (SPARTA functor + tag).  The 25 largest-scratch kernels, then every kernel with dynamic stack.
# The remark lines end with the flag name, "... ScratchSize [bytes/lane]: 174000 [-Rpass-analysis=...]":
# that suffix is stripped first (first version took it as the value, 2026-11-28).
log="${1:?build log}"
parse() {
  grep -E "remark: " "${log}" \
    | sed -E 's/ *\[-Rpass-analysis=kernel-resource-usage\] *$//; s/.*remark: *//' \
    | awk -F': *' '
        /^Function Name/   {if (fn != "") out(); fn=$2; sc=vg=ag=sp=oc=""; dyn="no"}
        /^ScratchSize/     {sc=$2}
        /^VGPRs:/          {vg=$2}
        /^AGPRs:/          {ag=$2}
        /^VGPRs Spill/     {sp=$2}
        /^Occupancy/       {oc=$2}
        /^Dynamic Stack/   {dyn=$2}
        function d(v) {return v == "" ? "-" : v}
        function out() {print d(sc) "\t" d(vg) "\t" d(ag) "\t" d(sp) "\t" d(oc) "\t" d(dyn) "\t" fn}
        END {if (fn != "") out()}'
}
name() {  # demangled SPARTA functor + Kokkos tag, else the start of the demangled name
  local d; d="$(echo "$1" | c++filt 2>/dev/null)"
  local f t
  f="$(echo "${d}" | grep -oE 'SPARTA_NS::[A-Za-z0-9_]+' | grep -vE 'SPARTA_NS::(Tag|s_)' | head -1)"
  t="$(echo "${d}" | grep -oE 'Tag[A-Za-z0-9_]+' | head -1)"
  if [ -n "${f}" ]; then echo "${f#SPARTA_NS::} ${t}"; else echo "${d:0:100}"; fi
}
show() {
  while IFS=$'\t' read -r sc vg ag sp oc dyn fn; do
    printf '%9s B  %4s VGPR %4s AGPR  spill %-4s occ %-3s dyn %-4s %s\n' "${sc}" "${vg}" "${ag:--}" "${sp:--}" "${oc}" "${dyn}" "$(name "${fn}")"
  done
}
rows="$(parse | sort -u)"
[ -n "${rows}" ] || { echo "no kernel-resource-usage remarks in ${log}"; exit 1; }
echo "kernels: $(echo "${rows}" | wc -l)"
echo "--- largest scratch"
echo "${rows}" | sort -t$'\t' -k1,1nr | head -n 25 | show
echo "--- dynamic stack (scratch size not known at compile time)"
echo "${rows}" | awk -F'\t' '$6 != "no" && $6 != "-" && $6 != "False" && $6 != "0"' | show
