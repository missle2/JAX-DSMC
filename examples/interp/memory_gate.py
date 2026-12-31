"""Main's disk driver with the reset and the memory in its collision backward (cluster test).

    PYTHONPATH=.:scratch/fitgate python3 -m examples.interp.memory_gate --reset 1 --gamma 0.9 --now mean \\
        --out DIR -- --gate c10_diff_M3_kn02 --modes mapped_flight --signed-study --transfer \\
        --order-probe --seeds 512 514

Everything after ``--`` goes to scratch/fitgate/reference_gate.py unchanged.  The results are
written below DIR/<setting>, so a run never mixes with main's; compare the same seeds with
``--reset 0 --gamma 0`` (main, bit for bit).  The forward and all wall terms are main's.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

from examples.interp import memory_backward as mb

NOW = {"mean": mb.MEAN, "lin": mb.LIN}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reset", type=int, choices=(0, 1), default=1)
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--now", choices=NOW, default="mean")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    rest = a.rest[1:] if a.rest[:1] == ["--"] else a.rest
    name = f"reset{a.reset}_gamma{a.gamma:g}" + (f"_{a.now}" if a.gamma else "")
    setting = mb.Setting(bool(a.reset), a.gamma, NOW[a.now])
    sys.argv = ["reference_gate.py", *rest, "--out", str(a.out / name)]
    sys.path[:0] = ["scratch/fitgate"]
    driver = importlib.import_module("reference_gate")
    with mb.installed(setting):
        driver.main()


if __name__ == "__main__":
    main()
