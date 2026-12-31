"""Run one of main's drivers with other collision increments, without editing main.

    PYTHONPATH=.:scratch/fitgate python3 -m examples.interp.weak_cluster --method near_s2 \\
        scratch/fitgate/reference_gate.py --gate c10_spec --modes mapped_flight --signed-study \\
        --audit-slopes --seeds 512 516 --out examples/mesh/cluster/logs/interp/near_s2

Everything after the driver's path goes to the driver.  The method (:data:`METHODS`) sets the
increments and the numbers of substeps and partners the driver passes to
``ensemble_backward.configure``; the forward, the fit, the hit map, the reference, the slopes and
all gradient terms are the driver's.  ``main`` runs the driver untouched (paired control: same
seeds, same forward keys).  Needs JAX_DSMC's main at or after the hit map (2026-12-04).
"""

import argparse
import functools
import runpy
import sys
from pathlib import Path

from examples.interp import weak_backward
from jax_dsmc import ensemble_backward

M = weak_backward.Method
# name: (method, substeps, partners); None leaves the driver's own numbers
METHODS = {
    "main": (None, None, None),
    # closed form away from surfaces, main's partners within reach of them; main's 4 substeps
    "near": (M(near="sampled", shared=False), 4, 8),
    # the same with pairs shared by both members and symmetric substeps
    "near_s2": (M(near="sampled", steps="strang"), 2, 8),
    "near_s1": (M(near="sampled", steps="strang"), 1, 8),
    # a collided particle takes the fitted value (forgets its own residual)
    "near_s2_reset": (M(near="sampled", steps="strang", reset=True), 2, 8),
    # main's increments everywhere, only the pairs shared
    "shared": (M(pairs="sampled"), 4, 8),
    "main_reset": (M(pairs="sampled", shared=False, reset=True), 4, 8),
}


def _configure(original, substeps, partners, pullback, s=None, k=None, *rest, **options):
    del s, k
    return original(pullback, substeps, partners, *rest, **options)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("driver", type=Path)
    a, rest = p.parse_known_args()
    method, substeps, partners = METHODS[a.method]
    if method is not None:
        ensemble_backward.configure = functools.partial(
            _configure, ensemble_backward.configure, substeps, partners
        )
    sys.argv = [str(a.driver), *rest]
    sys.path.insert(0, str(a.driver.parent))
    print(f"weak_cluster: {a.method}: {method}, substeps {substeps}, partners {partners}")
    with weak_backward.use(method):
        runpy.run_path(str(a.driver), run_name="__main__")


if __name__ == "__main__":
    main()
