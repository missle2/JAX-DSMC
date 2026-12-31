"""Main's disk gate (scratch/fitgate/reference_gate.py) with the shrunk polynomial as the collision fit.

Everything else is ``--modes mapped_flight``: forward, wall map, one-hit reference, slope fits, wall
terms.  No file of main changes: :func:`basis_shrunk.install` replaces ``cell_fit.fit_split`` for this
process.  Every option of reference_gate.py is accepted, plus ``--field main|shrunk``.

    PYTHONPATH=.:scratch/fitgate python3 -m examples.interp.basis_gate --gate c03_diff_m2 \\
        --modes mapped_flight --seeds 0 4 --field shrunk --out DIR
"""

import argparse
import sys

import reference_gate as gate

from examples.interp import basis_shrunk


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--field", choices=("main", "shrunk"), default="shrunk")
    mine, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0], *rest]
    if mine.field == "shrunk":
        gate.gates.BASES["base"] = basis_shrunk.install()
    gate.main()


if __name__ == "__main__":
    main()
