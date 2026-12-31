"""Scarce species in the slab gas: a trace of tagged particles among the others.

A particle of the slab gas is tagged with probability ``share``; only tagged hits pay.  In the
trace limit the others have value zero and the tagged value obeys the linear equation with the loss
and gain of the tagged particle alone, solved on the grid by :class:`ExactTagged`.  The sweep fits
the tagged particles only (``share * per`` per cell) and draws partners from the whole cell.

``history=True``: a tagged particle keeps the value of its realised future (formulation H).
The collision-rate derivative is estimated three times:
    nu       virtual collisions, every value from the field
    nu_real  realised collisions, value after minus the field at the state before
    nu_out   the same, the particle's own contributions (all remembered steps) left out of the field

    python3 -m examples.interp.memory_tagged PER SHARE SEEDS name ...
"""

from __future__ import annotations

import functools
import os
import sys

import numpy as np

from examples.interp import memory_sweep as ms
from examples.interp import memory_toy as toy

O = ms.Options
CASES = {
    "F": O(),
    "F+reset": O(keep=0.0),
    "F mean": O(keep=0.0, top=0),
    "F lin": O(keep=0.0, top=1),
    "ema.8": O(keep=0.0, gamma=0.8, top=-1),
    "ema.9": O(keep=0.0, gamma=0.9, top=-1),
    "ema.95": O(keep=0.0, gamma=0.95, top=-1),
    "ema.98": O(keep=0.0, gamma=0.98, top=-1),
    "ema.9+mean": O(keep=0.0, gamma=0.9, top=0),
    "ema.95+mean": O(keep=0.0, gamma=0.95, top=0),
    "ema.98+mean": O(keep=0.0, gamma=0.98, top=0),
    "ema.95+mean K32": O(keep=0.0, gamma=0.95, top=0, partners=32),
    "ema.95+mean+w": O(keep=0.0, gamma=0.95, top=0, wall_draws=0),
    "ema.95 past": O(keep=0.0, gamma=0.95, top=-1, include=False),
    "H ema0": O(gamma=1e-9, top=-1),
    "H ema.8": O(gamma=0.8, top=-1),
    "H ema.95": O(gamma=0.95, top=-1),
    "H ema.98": O(gamma=0.98, top=-1),
}


class ExactTagged(toy.Exact):
    def generator(self, lam, f, kern):
        k, rho = kern
        lc = lam.reshape(self.m.cells, self.g.sub, -1)
        own = np.einsum("cab,csb->csa", 0.5 * k, lc)
        # solve() halves the sum over the pair's two members; here only one of them counts
        return (own - rho[:, None, None] * lc).reshape(lam.shape)

    def solve(self):
        super().solve()
        self.grad["nu"] *= 2.0
        return self


def exact(model, grid=toy.GRID):
    path = os.path.join(toy.CACHE, "tagged_" + "_".join(str(z) for z in (*model, *grid)) + ".npz")
    if not os.path.exists(path):
        e = ExactTagged(model, grid).solve()
        np.savez(path, lam=e.lam.astype(np.float32), names=list(e.grad),
                 values=list(e.grad.values()))  # fmt: skip
    d = np.load(path)
    return {"lam": d["lam"],
            "grad": dict(zip(d["names"].tolist(), d["values"].tolist(), strict=True))}  # fmt: skip


class Tagged(ms.Sweep):
    def __init__(self, m, per, seeds, hist, opt, exact, share, key=1):
        super().__init__(m, per, seeds, hist, opt, exact, key)
        count = round(share * self.n)
        rng = np.random.default_rng(99)
        pick = np.argsort(rng.random((seeds, self.n)), axis=1)[:, :count]
        self.tag = np.sort((pick + self.n * np.arange(seeds)[:, None]).ravel())
        self.count = count
        self.history = opt.keep == 1.0 and opt.gamma > 0
        self.own = None  # each tagged particle's own part of the memory, by group: (slot, group)

    def build_tagged(self, x, v, home, lam, k):
        """The field of the tagged nodes alone; also advances each particle's own sums."""
        o = self.opt
        self.block = self.seed[self.tag] * self.m.cells
        g, s = self.place(x, v, home)
        w = (self.crossing(x, v) < 0).astype(float) if k < self.m.steps else np.ones_like(x)
        poly = o.memory_poly if o.gamma > 0 else o.poly
        f = ms.design(poly, s, v)
        now = ms.normal_sums(g, self.n_groups, f, lam, w)
        if o.gamma > 0:
            old = self.memory
            new = now if old is None else [o.gamma * a + b for a, b in zip(old, now, strict=True)]
            use = new if o.include or old is None else old
            self.memory = new
            self.remember(g, f, lam, w)
        else:
            use = now
        fit = ms.solve(poly, self.fill([z.copy() for z in use], g), o.adapt,
                       o.memory_top if o.gamma > 0 else o.top)  # fmt: skip
        if o.gamma > 0 and o.top >= 0:
            rest = lam - ms.evaluate(fit, g, s, v, o.guard)
            low = ms.normal_sums(g, self.n_groups, ms.design(o.poly, s, v), rest, w)
            return ms.Field(ms.solve(o.poly, low, o.adapt, o.top), fit, o.guard)
        return ms.Field(fit, None, o.guard)

    def fill(self, sums, g):
        """Empty groups: the other side of a wall cell, then the mean of the seed's cells."""
        sums = ms.share_empty(sums, self.wall)
        a, b, count = sums
        half = self.n_groups // 2
        for c in range(1, self.m.cells):  # nearest filled neighbour, left then right
            for shift in (c, -c):
                idx = np.flatnonzero(count[:half] <= 0)
                src = idx + shift
                ok = (src >= 0) & (src < half)
                ok &= src.clip(0, half - 1) // self.m.cells == idx // self.m.cells
                ok &= count[src.clip(0, half - 1)] > 0
                for z in (a, b, count):
                    z[idx[ok]] = z[src[ok]]
            if (count[:half] > 0).all():
                break
        return ms.share_empty(sums, self.wall)

    def remember(self, g, f, lam, w):
        p = f.shape[1]
        if self.own is None:
            self.own = [np.full(self.tag.size, -1), np.zeros((self.tag.size, p, p)),
                        np.zeros((self.tag.size, p)), np.zeros(self.tag.size)]  # fmt: skip
        group, a, b, c = self.own
        stay = np.where(group == g, self.opt.gamma, 0.0)  # its nodes in other cells do not matter
        self.own = [g, stay[:, None, None] * a + w[:, None, None] * f[:, :, None] * f[:, None],
                    stay[:, None] * b + (w * lam)[:, None] * f, stay * c + w]  # fmt: skip

    def without_own(self, idx, x, v, home):
        """Field at (x, v) without the particles' own nodes in that cell and side."""
        self.block = self.seed[self.tag[idx]] * self.m.cells
        g, s = self.place(x, v, home)
        group, a, b, c = (z[idx] for z in self.own)
        same = (group == g).astype(float)
        sums = [z[g].copy() for z in self.filled]
        sums[0] -= same[:, None, None] * a
        sums[1] -= same[:, None] * b
        sums[2] = np.maximum(sums[2] - same * c, 0.0)
        fit = ms.solve(self.opt.memory_poly, sums, self.opt.adapt, self.opt.memory_top)
        return ms.evaluate(fit, np.arange(idx.size), s, v, self.opt.guard), sums[2] > 0.5

    def step(self, k, lam):
        m, o, rec, t = self.m, self.opt, self.records[k], self.tag
        home_all = np.minimum((rec.x * m.cells).astype(int), m.cells - 1)
        x, v, home, y = rec.x[t], rec.v_post[t], home_all[t], lam[t]
        field = self.build_tagged(x, v, home, y, k + 1)
        if o.gamma > 0:
            self.filled = self.fill([z.copy() for z in self.memory], None)
        cell = self.seed * m.cells + home_all
        order, start, count, rank = ms.cell_lists(cell, self.seeds * m.cells)
        n_c, delta = count[cell[t]], np.zeros_like(y)
        here = self.value(field, x, v, home, t, k + 1)
        for _ in range(o.partners):
            u = np.floor(self.rng.random(t.size) * np.maximum(n_c - 1, 1)).astype(int)
            j = order[start[cell[t]] + (rank[t] + 1 + u) % n_c]
            th = 2 * np.pi * self.rng.random(t.size)
            after = v * np.cos(th) - rec.v_post[j] * np.sin(th)
            delta += self.value(field, x, after, home, t, k + 1) - here
        delta *= m.nu * m.dt * (n_c - 1) / (self.per * o.partners)
        self.track_tagged(k, x, v, y, here)
        self.grad["nu"][t] += delta
        moved = np.flatnonzero(rec.v[t] != v)
        before = self.value(field, x[moved], rec.v[t][moved], home[moved], t[moved], k + 1)
        self.realised(k, rec, moved, y, before, x, home)
        if not self.history:
            y = y + delta
            y[moved] = before + o.keep * (y[moved] - delta[moved] - here[moved])
        lam = np.zeros_like(lam)
        lam[t] = y
        out = self.wall_step(k, rec, lam, home_all)
        keep = np.zeros_like(out)
        keep[t] = out[t]
        return keep

    def realised(self, k, rec, moved, y, before, x, home):
        """nu from the realised events; states about to hit take the field's mapped value."""
        t = self.tag
        self.grad["nu_real"][t[moved]] += y[moved] - before
        if self.opt.gamma <= 0:
            return
        value, ok = self.without_own(moved, x[moved], rec.v[t][moved], home[moved])
        free = self.crossing(x[moved], rec.v[t][moved]) < 0
        ghost = np.where(free & ok, value, before)
        self.lost += np.sum(~ok)
        self.grad["nu_out"][t[moved]] += y[moved] - ghost

    def track_tagged(self, k, x, v, lam, at_node):
        if k % self.every:
            return
        t = self.truth("lam", k + 1, x, v)
        self.err[k] = np.std(lam - t), np.std(at_node - t), np.std(t)

    def run(self, every=25, nodes=None):
        self.every, self.err, self.lost = every, {}, 0
        self.nodes = toy.velocity_grid(toy.Grid()) if nodes is None else nodes
        lam = np.zeros(self.seeds * self.n)
        names = ("nu", "nu_real", "nu_out", "t_left", "t_left_v")
        self.grad = {k: np.zeros_like(lam) for k in names}
        for k in range(self.m.steps - 1, -1, -1):
            lam = self.step(k, lam)
        return self.reduce_tagged(lam)

    def wall_step(self, k, rec, lam, home):
        score = self.grad["t_left"].copy()
        out = super().wall_step(k, rec, lam, home)
        change = self.grad["t_left"] - score
        self.grad["t_left"] = score
        self.grad["t_left"][self.tag] += change[self.tag]
        return out

    def reduce_tagged(self, lam):
        t, shape = self.tag, (self.seeds, self.count)
        out = {k: v[t].reshape(shape).mean(1) * 1.0 for k, v in self.grad.items()}
        for k in ("nu", "nu_real", "nu_out", "t_left"):
            out[k] = self.grad[k][t].reshape(shape).sum(1) / self.count
        y = lam[t].reshape(shape)
        for name, s in toy.initial_scores(self.x0[t], self.v0[t]).items():
            out[name] = np.mean(s.reshape(shape) * (y - y.mean(1, keepdims=True)), axis=1)
        return out


def table_line(name, out, ref):
    text = []
    for g in ("nu", "nu_real", "nu_out", "t_left", "dens", "heat", "skew"):
        a, e = out[g], ref["nu"] if g.startswith("nu") else ref[g]
        text.append(f"{a.mean() - e:+.3f}({a.std(ddof=1) / a.size**0.5:.3f}) {a.std(ddof=1):.2f}")
    print(f"{name:14s} " + " | ".join(text), end=" ", flush=True)


def main():
    per, share, seeds = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
    m = toy.Model()
    ref = exact(m)
    hist = ms.forward(m, per, seeds, key=11)
    print({k: round(v, 4) for k, v in ref["grad"].items()}, flush=True)
    make = functools.partial(Tagged, m, per, seeds, hist, exact=ref, share=share)
    for name in sys.argv[4:] or list(CASES):
        s = make(opt=CASES[name])
        table_line(name, s.run(every=99), ref["grad"])
        print(" ".join(f"{k}:{a:.2f}/{b:.2f}/{c:.2f}" for k, (a, b, c) in sorted(s.err.items())))


if __name__ == "__main__":
    main()
