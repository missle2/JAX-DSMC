"""Disk pair-rate toy. Use actual volume tables and deterministic angular quadrature."""

from pathlib import Path

import numpy as np
import split_fd as fd
import variant_gate as gates
from examples import ensemble_mesh as em


def surface(grid, control):
    """Exact disk dV from boundary arc lengths, up to angular quadrature error."""
    t = (np.arange(2**20) + 0.5) * 2 * np.pi / 2**20
    x = 5 + 3 * np.column_stack([np.cos(t), np.sin(t)])
    idx = np.floor(
        (x - np.asarray(grid.lo)) / (np.asarray(grid.hi) - np.asarray(grid.lo)) * grid.n
    ).astype(int)
    c = np.ravel_multi_index(idx.T, grid.n)
    w = np.ones_like(t) if control == "radius" else np.cos(2 * t)
    return np.bincount(c, weights=-w * 3 * 2 * np.pi / len(t), minlength=len(grid.volume))


def reweight(exact):
    """Hold each archived collision weight fixed and change only dV/dR."""
    for gate in ("c10_spec", "c10_spec_M3_kn02"):
        change = []
        for path in sorted(Path("examples/mesh/results/fitgate").glob(f"volmap_{gate}_s*.npz")):
            with np.load(path) as z:
                dv = z["dv"]
                np.testing.assert_array_equal(exact[dv == 0], 0.0)
                weights = z["share_on"] / np.where(dv != 0, dv, 1.0)
                change.append(weights @ (exact - dv))
        if change:
            print(
                gate,
                "arc minus smoothed volume response, archived mapped weights",
                len(change),
                np.mean(change),
                np.std(change, ddof=1) / np.sqrt(len(change)),
            )


def main():
    cfg, *_ = gates.gate_config("c25_spec_m2")
    for control in ("radius", "mode2"):
        p = em.nominal(cfg, control)
        grid, mesh = em.build(cfg, control, p, 1)[:2]
        v, r = fd.volume_pattern(cfg, control, p, geometry=(grid, mesh))
        exact = surface(grid, control)
        print(
            control,
            "dV total, L1, relative L1 error, max |dlogV|",
            sum(v * r),
            sum(abs(exact)),
            sum(abs(exact - v * r)) / sum(abs(exact)),
            max(abs(r)),
        )
        if control == "radius":
            reweight(exact)
        for h in (0.1, 0.05, 0.025, 0.0125):
            vs = [np.asarray(fd.volume_at(cfg, control, p + i * h)) for i in [1, -1]]
            # Matched cells for a frozen-volume derivative, accounting for changes of support.
            common = (v > 0) & (vs[0] > 0) & (vs[1] > 0)
            print(
                "step",
                h,
                "cells outside common support carrying derivative",
                sum(~common & (abs(exact) > 1e-6)),
            )
            for name, mask in [("bulk", abs(r) <= 12), ("thin", abs(r) > 12)]:
                # A uniform Poisson gas has E[N(N-1)] proportional to V^2. Hold the
                # population fixed at the nominal volume to price the rate alone.
                a = mask & common
                adj = -v[a] * r[a]
                sec = v[a] ** 2 * (1 / vs[0][a] - 1 / vs[1][a]) / (2 * h)
                print(
                    name,
                    "total |adj|, |secant|, L1 difference, excluded |adj|",
                    *[
                        round(x, 6)
                        for x in (
                            sum(abs(adj)),
                            sum(abs(sec)),
                            sum(abs(adj - sec)),
                            sum(abs((v * r)[mask & ~common])),
                        )
                    ],
                )


if __name__ == "__main__":
    main()
