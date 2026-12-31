"""An exactly solvable slab gas for testing value fields that use time (interp-memory).

One position x in [0, 1], one velocity.  Pairs of a cell rotate (v, w) by a uniform angle at the
constant rate ``nu`` (a Kac gas), both walls are diffuse (temperatures ``t_left``, ``t_right``).
Reward: the impulse |v_in| + v_out of the hits on the left wall in the last ``window`` steps.
A step is move (with hits), then collide.

:class:`Exact` solves the same discrete-time model on a phase-space grid (no particles): the
steady density f, the value lambda_k(x, v) at every step, and the derivatives of J with respect to
ln nu, ln t_left (both switched on at the start of the capture) and four changes of the initial
state.  The particle backward of memory_sweep.py is compared with these.

    python3 -m examples.interp.memory_toy          # solve, cache in /tmp, check against FD
"""

from __future__ import annotations

import os
from typing import NamedTuple

import numpy as np
import scipy.sparse as sp

CACHE = "/tmp/chem/adj/interp-memory"


class Model(NamedTuple):
    cells: int = 20
    nu: float = 5.0
    dt: float = 0.02
    steps: int = 300
    window: int = 240
    t_left: float = 1.0
    t_right: float = 2.5


class Grid(NamedTuple):
    sub: int = 6
    h: float = 0.1
    vmax: float = 8.0
    angles: int = 48


GRID = Grid()


def velocity_grid(g):
    m = round(g.vmax / g.h)
    return (np.arange(2 * m) - m + 0.5) * g.h


def side_weights(u, v, h):
    """Quadratic interpolation from the velocity nodes on u's own side of v = 0."""
    m = len(v) // 2
    i = np.clip(np.round((u - v[0]) / h).astype(int), 0, 2 * m - 1)
    i = np.where(u > 0, np.clip(i, m + 1, 2 * m - 2), np.clip(i, 1, m - 2))
    s = np.clip((u - v[i]) / h, -1.5, 1.5)
    w = np.stack((0.5 * s * (s - 1), 1 - s * s, 0.5 * s * (s + 1)), axis=-1)
    return np.stack((i - 1, i, i + 1), axis=-1), w


def scatter_tensor(g):
    """G[a, b, c]: twice the mean over the angle of the interpolation weight of node c at
    v' = v_a cos - v_b sin, i.e. sum_c G lambda_c = E[lambda(v') + lambda(w')]."""
    v = velocity_grid(g)
    n = len(v)
    out = np.zeros((n * n, n))
    va, vb = (x.ravel() for x in np.meshgrid(v, v, indexing="ij"))
    row = np.arange(n * n)
    for th in 2 * np.pi * (np.arange(g.angles) + 0.5) / g.angles:
        idx, w = side_weights(va * np.cos(th) - vb * np.sin(th), v, g.h)
        for k in range(3):
            out[row, idx[:, k]] += w[:, k] * 2.0 / g.angles
    return out.reshape(n, n, n)


def emission(v, temp):
    p = np.where(v != 0, np.abs(v) * np.exp(-(v**2) / (2 * temp)), 0.0)
    return p


def position_weights(x, nx):
    """Cubic Lagrange weights on the cell-centred position nodes, inside the slab."""
    # constant over the outer half interval: extrapolating there is unstable
    s = np.clip(x * nx - 0.5, 0.0, nx - 1.0)
    i = np.clip(np.floor(s).astype(int), 1, nx - 3)
    t = s - i
    w = np.stack(
        (-t * (t - 1) * (t - 2) / 6, (t + 1) * (t - 1) * (t - 2) / 2,
         -(t + 1) * t * (t - 2) / 2, (t + 1) * t * (t - 1) / 6), axis=-1)  # fmt: skip
    return i[..., None] + np.arange(-1, 3), w


def hit_rows(rows, x, v, side, temp, nodes, m, nx):
    """COO entries of the re-emission after hits on wall ``side`` (0 left, 1 right)."""
    sel = np.flatnonzero(nodes * (1 - 2 * side) > 0)
    out = nodes[sel]
    p = emission(out, temp)
    p = p / p.sum()
    tau = (side - x) / v
    x_new = side + (m.dt - tau)[:, None] * out[None]
    idx, w = position_weights(x_new, nx)
    r = np.broadcast_to(rows[:, None, None], idx.shape)
    col = idx * len(nodes) + sel[None, :, None]
    reward = np.abs(v) + (p * np.abs(out)).sum()
    return r.ravel(), col.ravel(), (w * p[None, :, None]).ravel(), reward


def move_operator(m, g):
    """``(P, r)``: value before the move = P value after it + (window weight) r."""
    nodes, nx = velocity_grid(g), m.cells * g.sub
    xs = (np.arange(nx) + 0.5) / nx
    x, v = (a.ravel() for a in np.meshgrid(xs, nodes, indexing="ij"))
    row = np.arange(x.size)
    end = x + v * m.dt
    free = (end > 0) & (end < 1)
    idx, w = position_weights(end[free], nx)
    parts = [(np.repeat(row[free], 4), (idx * len(nodes) + row[free][:, None] % len(nodes)).ravel(),
              w.ravel())]  # fmt: skip
    reward = np.zeros(x.size)
    for side, temp in ((0, m.t_left), (1, m.t_right)):
        s = (end <= 0) if side == 0 else (end >= 1)
        r, c, val, rew = hit_rows(row[s], x[s], v[s], side, temp, nodes, m, nx)
        parts.append((r, c, val))
        if side == 0:
            reward[s] = rew
    r, c, val = (np.concatenate(z) for z in zip(*parts, strict=True))
    return sp.csr_matrix((val, (r, c)), shape=(x.size, x.size)), reward


class Exact:
    """Grid solution; arrays are (nx, nv), f integrates to 1 as a plain sum."""

    def __init__(self, model, grid=GRID, relax=900):
        self.m, self.g = model, grid
        self.v = velocity_grid(grid)
        self.nx = model.cells * grid.sub
        self.x = (np.arange(self.nx) + 0.5) / self.nx
        self.tensor = scatter_tensor(grid)
        self.move, self.reward = move_operator(model, grid)
        self.f = self.steady(relax)

    def cell_mean(self, a):
        return a.reshape(self.m.cells, self.g.sub, -1).mean(1)

    def kernels(self, f):
        """Per cell: the partner-averaged post-collision operator (cells, nv, nv) and density."""
        partner = self.cell_mean(f) * self.nx  # density relative to the mean, per velocity node
        n = len(self.v)
        k = partner @ self.tensor.transpose(1, 0, 2).reshape(n, -1)
        return k.reshape(self.m.cells, n, n), partner.sum(1)

    def collide(self, f, nu, kern):
        k, rho = kern
        gain = np.einsum("csa,cab->csb", f.reshape(self.m.cells, self.g.sub, -1), 0.5 * k)
        loss = np.repeat(rho, self.g.sub)[:, None] * f
        return f + nu * self.m.dt * (gain.reshape(f.shape) - loss)

    def steady(self, relax):
        temp = np.linspace(self.m.t_left, self.m.t_right, self.nx)[:, None]
        f = np.exp(-(self.v**2) / (2 * temp)) / temp**1.5
        f = f / f.sum()
        for it in range(relax):
            f = (self.move.T @ f.ravel()).reshape(f.shape)
            if it % 4 == 0:
                kern = self.kernels(f)
            f = self.collide(f, self.m.nu, kern)
        return f

    def generator(self, lam, f, kern):
        """L* lambda (per unit nu dt) with partners averaged over the cell, as the particles do."""
        k, rho = kern
        c, s, n = self.m.cells, self.g.sub, len(self.v)
        lc, fc = lam.reshape(c, s, n), f.reshape(c, s, n) * self.nx
        own = np.einsum("cab,csb->csa", 0.5 * k, lc)
        pair = np.einsum("csb,csd->cbd", fc, lc) / s
        other = 0.5 * pair.reshape(c, -1) @ self.tensor.reshape(n, -1).T
        gone = np.einsum("csb,csb->c", fc, lc) / s
        return (own + (other - gone[:, None])[:, None] - rho[:, None, None] * lc).reshape(lam.shape)

    def solve(self):
        """Adds ``lam`` (steps + 1, nx, nv; lam[k] before the move of step k), ``post`` (after the
        move, before the collisions of step k) and the derivatives ``grad``."""
        m, f = self.m, self.f
        after = (self.move.T @ f.ravel()).reshape(f.shape)
        kern = self.kernels(after)
        lam = np.zeros((m.steps + 1, *f.shape))
        post = np.zeros((m.steps, *f.shape))
        d_nu = 0.0
        for k in range(m.steps - 1, -1, -1):
            inc = m.nu * m.dt * self.generator(lam[k + 1], after, kern)
            d_nu += 0.5 * np.sum(after * inc)
            post[k] = lam[k + 1] + inc
            w = float(k >= m.steps - m.window)
            lam[k] = (self.move @ post[k].ravel() + w * self.reward).reshape(f.shape)
        self.lam, self.post = lam, post
        self.grad = {"nu": d_nu, "t_left": self.wall_derivative()}
        for name, s in initial_scores(self.x[:, None], self.v[None]).items():
            # the number of particles is held fixed: only the deviation of s from its mean counts
            self.grad[name] = float(np.sum(f * (s - np.sum(f * s)) * lam[0]))
        return self

    def wall_derivative(self):
        """dJ / d ln t_left: the score of the emitted velocities times what follows them."""
        m, v = self.m, self.v
        out = v[v > 0]
        p = emission(out, m.t_left)
        p = p / p.sum()
        score = out**2 / (2 * m.t_left)
        score = score - (p * score).sum()
        total = 0.0
        end = self.x[:, None] + v[None] * m.dt
        ix, iv = np.nonzero(end <= 0)
        tau = -self.x[ix] / v[iv]
        idx, w = position_weights((m.dt - tau)[:, None] * out[None], self.nx)
        col = np.flatnonzero(v > 0)[None, :, None]
        for k in range(m.steps):
            cont = (self.post[k][idx, col] * w).sum(-1)
            cont = cont + float(k >= m.steps - m.window) * out
            total += np.sum(self.f[ix, iv][:, None] * cont * (p * score)[None])
        return total


def initial_scores(x, v):
    """Relative changes of the initial density: d f / d theta = f s."""
    return {
        "dens": np.cos(np.pi * x) * np.ones_like(v),
        "drift": np.sin(np.pi * x) * v,
        "heat": (v**2 - 1.0) * np.ones_like(x),
        "skew": np.cos(np.pi * x) * (v**3 - 3 * v),
    }


def exact(model, grid=GRID):
    """Cached :class:`Exact` fields as a dict (f, lam, post in single precision)."""
    name = "_".join(str(z) for z in (*model, *grid))
    path = os.path.join(CACHE, f"exact_{name}.npz")
    if not os.path.exists(path):
        e = Exact(model, grid).solve()
        np.savez(path, f=e.f, lam=e.lam.astype(np.float32), post=e.post.astype(np.float32),
                 names=list(e.grad), values=list(e.grad.values()))  # fmt: skip
    d = np.load(path)
    grad = dict(zip(d["names"].tolist(), d["values"].tolist(), strict=True))
    return {"f": d["f"], "lam": d["lam"], "post": d["post"], "grad": grad}


def forward_objective(e, model, f0):
    """J of the grid model from the initial density f0 under ``model`` (for FD checks)."""
    move, reward = move_operator(model, e.g)
    f, total = f0, 0.0
    for k in range(model.steps):
        if k >= model.steps - model.window:
            total += float(f.ravel() @ reward)
        f = (move.T @ f.ravel()).reshape(f.shape)
        f = e.collide(f, model.nu, e.kernels(f))
    return total


def main():
    m = Model(steps=60, window=20)
    e = Exact(m, Grid(sub=4), relax=500).solve()
    print("exact:", {k: round(float(v), 6) for k, v in e.grad.items()}, flush=True)
    for name, field in (("nu", "nu"), ("t_left", "t_left")):
        base = getattr(m, field)
        d = [forward_objective(e, m._replace(**{field: base * np.exp(s)}), e.f)
             for s in (0.05, -0.05)]  # fmt: skip
        print("fd", name, (d[0] - d[1]) / 0.1, flush=True)
    for name, score in initial_scores(e.x[:, None], e.v[None]).items():
        s = score - np.sum(e.f * score)
        d = [forward_objective(e, m, e.f * (1 + h * s)) for h in (0.02, -0.02)]
        print("fd", name, (d[0] - d[1]) / 0.04, flush=True)


if __name__ == "__main__":
    main()
