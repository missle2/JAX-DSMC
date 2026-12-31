"""Main's disk gate (scratch/fitgate/reference_gate.py) with the integral-form reference.

Same forward, hit map, polynomial fits, wall terms and controls as ``--modes mapped_flight``; only the
reference subtracted before the fits changes, from the first hit's impulse to
:mod:`reference_hook`.  Run in a checkout of main with ``main_hook.patch`` applied; every option of
reference_gate.py is accepted, plus

    --reference flight|gain|gain-inv|gain-heat|...   (flight: main's own, for a paired control)
    --fit cubicv|quad|lin                            order of the polynomial left for the residual

    PYTHONPATH=.:scratch/fitgate python3 -m examples.interp.reference_gate_gain --gate c03_diff_m2 \\
        --modes mapped_flight --seeds 0 4 --reference gain --out DIR
"""

import argparse
import dataclasses
import functools
import sys

import reference_gate as gate

from examples.interp import reference_gain, reference_hook


def builder(cfg, mode, dt, fnum, settings, per_cell):
    del cfg, mode, dt, fnum
    return reference_hook.Builder(settings, per_cell)


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--reference", default="gain")
    ap.add_argument("--fit", default="cubicv")
    ap.add_argument("--block", type=int, default=4)
    ap.add_argument("--per-cell", type=int, default=48)
    ap.add_argument("--samples", type=int, default=6)
    mine, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0], *rest]
    if mine.reference != "flight":
        settings = dataclasses.replace(
            reference_gain.METHODS[mine.reference], block=mine.block, samples=mine.samples
        )
        gate.build = functools.partial(builder, settings=settings, per_cell=mine.per_cell)
    base = gate.gates.BASES["base"]
    gate.gates.BASES["base"] = base.replace("cubicv", mine.fit)
    gate.main()


if __name__ == "__main__":
    main()
