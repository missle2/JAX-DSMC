"""A field frozen from earlier backwards (slab gas): two passes instead of a running memory.

Pass 1 (``PILOTS`` other gases, remembered fits) stores the normal equations of every step, summed
over the gases.  The pilot field of step k is the fit of the sums within ``half`` steps on BOTH sides,
so it has no first-order lag, and it is independent of the particles of pass 2, which fits only
the residual, at a low order.

    python3 -m examples.interp.memory_pilot PER SEEDS
"""

import sys

import numpy as np

from examples.interp import memory_study as study
from examples.interp import memory_sweep as ms
from examples.interp import memory_toy as toy

PILOTS = 8


class Recorder(ms.Sweep):
    """Keeps each step's sums over all its gases."""

    def build(self, x, v, home, lam, k):
        field = super().build(x, v, home, lam, k)
        if k == int(k):
            g, s = self.place(x, v, home)
            w = (self.crossing(x, v) < 0).astype(float) if k < self.m.steps else np.ones_like(x)
            f = ms.design(self.opt.memory_poly, s, v)
            sums = ms.normal_sums(g, self.n_groups, f, lam, w)
            shape = (2, -1, self.m.cells)
            self.fits[k] = [z.reshape(*shape, *z.shape[1:]).sum(1) for z in sums]
        return field


def pilot_fields(recorder, half, seeds):
    """``{k: Fit}`` for ``seeds`` gases from the sums within ``half`` steps of k."""
    out, last, cells = {}, recorder.m.steps, recorder.m.cells
    for k in recorder.fits:
        near = [recorder.fits[q] for q in range(max(k - half, 1), min(k + half, last) + 1)]
        sums = [sum(z[i] for z in near) for i in range(3)]
        sums = [np.repeat(z[:, None], seeds, 1).reshape(2 * seeds * cells, *z.shape[2:])
                for z in sums]  # fmt: skip
        out[k] = ms.solve(recorder.opt.memory_poly, sums, recorder.opt.adapt, 9)
    out[0] = out[1]
    return out | {k + 0.5: v for k, v in out.items() if k == int(k)}


def main():
    per, seeds = int(sys.argv[1]), int(sys.argv[2])
    m, exact = toy.Model(), toy.exact(toy.Model())
    base = study.CASES["ema.9+couple"]._replace(couple=0.0, top=0, gamma=0.9)
    first = ms.forward(m, per, PILOTS, key=101)
    test = ms.forward(m, per, seeds, key=7)
    for poly in ("cubicv", "cubic"):
        rec = Recorder(m, per, PILOTS, first, base._replace(memory_poly=poly), exact)
        rec.run(every=99)
        for half in (0, 5, 15):
            pilot = pilot_fields(rec, half, seeds)
            for top in (0, 1):
                opt = base._replace(gamma=0.0, top=top)
                s = ms.Sweep(m, per, seeds, test, opt, exact, pilot=pilot)
                out = s.run(every=99)
                err = " ".join(f"{k}:{a:.2f}/{b:.2f}" for k, (a, b, _) in sorted(s.err.items()))
                study.line(f"{poly} +-{half} top{top}", out, exact["grad"], err)


if __name__ == "__main__":
    main()
