#!/bin/bash
# Per-kernel HIP resource usage of SPARTA's Kokkos kernels from a VARIANT=resusage build log:
#   bash bench/resusage_summary.sh /projects/$USER/sparta-scaling/builds/sparta-alp-mi100-res.build.log
# Lines: kernel (demangled SPARTA functor + tag), ScratchSize [bytes/lane], VGPRs, Occupancy [waves/SIMD].
log="${1:?build log}"
grep -E "remark: .*(Function Name|ScratchSize|VGPRs:|Occupancy)" "${log}" \
  | sed -E 's/.*remark: //' \
  | awk '/Function Name/{fn=$NF} /ScratchSize/{sc=$NF} /VGPRs:/{vg=$NF} /Occupancy/{print sc"\t"vg"\t"$NF"\t"fn}' \
  | sort -t$'\t' -k1,1nr | uniq | head -n 25 \
  | while IFS=$'\t' read -r sc vg oc fn; do
      printf '%8s B scratch  %4s VGPR  occ %-3s  %s\n' "${sc}" "${vg}" "${oc}" "$(echo "${fn}" | c++filt 2>/dev/null | grep -oE 'SPARTA_NS::[A-Za-z]+Kokkos[^,]*,[^>]*Tag[A-Za-z]+' | head -1 || echo "${fn:0:80}")"
    done
