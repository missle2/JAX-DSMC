#!/usr/bin/env python3
"""Large copies in XLA's optimized HLO, by the computation (loop body) that holds them.

    python3 bench/hlo_copies.py DUMP_DIR [--min-elems 1000000] > copies.txt

Reads every *after_optimizations.txt of an --xla_dump_to directory and lists each `copy` /
`copy-start` whose result has at least --min-elems elements, with the computation it sits in.
A copy inside a while body runs once per iteration -- a carried buffer XLA could not update in
place.  Why: the 4-GPU sphere profile (62200904, 2026-11-28) spent 6.5 s / 0.9 s / 37 s in
device-to-device memcpy at 16M / 32M / 64M particles (kernels 9 / 13 / 25 s, linear), copies of
up to 270 us = whole capacity-sized particle arrays; only some sizes / layouts get them.
"""

from __future__ import annotations

import argparse
import collections
import glob
import math
import os
import re

COMP = re.compile(r"^(?:ENTRY\s+)?%?([\w.\-]+)\s.*\{\s*$")
COPY = re.compile(r"=\s*(\w+)\[([\d,]*)\][^ ]*\s+(copy|copy-start)\(")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dump")
    p.add_argument("--min-elems", type=int, default=1_000_000)
    a = p.parse_args()
    files = sorted(glob.glob(os.path.join(a.dump, "*after_optimizations.txt")))
    print(f"{len(files)} optimized modules in {a.dump}")
    for f in files:
        comp, hits = "?", collections.Counter()
        whiles = {}  # body computation -> while instruction line (to name the loop)
        for line in open(f, errors="replace"):
            m = COMP.match(line)
            if m and not line.startswith(" "):
                comp = m.group(1)
                continue
            if " while(" in line:
                b = re.search(r"body=%?([\w.\-]+)", line)
                if b:
                    whiles[b.group(1)] = line.strip()[:160]
            c = COPY.search(line)
            if c:
                dims = [int(d) for d in c.group(2).split(",") if d]
                n = math.prod(dims) if dims else 1
                if n >= a.min_elems:
                    hits[(comp, f"{c.group(1)}[{c.group(2)}]", c.group(3))] += 1
        if not hits:
            continue
        print(f"\n== {os.path.basename(f)}: {sum(hits.values())} large copies")
        for (cp, shape, op), k in sorted(hits.items(), key=lambda x: (x[0][0], -x[1])):
            loop = "  (while body)" if cp in whiles else ""
            print(f"  {k:3d} x {op:10s} {shape:22s} in {cp}{loop}")


if __name__ == "__main__":
    main()
