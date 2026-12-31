"""Particle backward of the slab gas (memory_toy.py) with interchangeable value fields.

The baseline is main's scheme in one dimension: values carried on particles, one guarded
polynomial fit per cell and step (quadratic in x, cubic in v, order capped by the node count and by
the leverage at the query, split at v = 0 in the wall cells), virtual collision partners, and the
wall map (a query that hits during the next move takes the reward plus the re-emitted value; such
nodes leave the fit).  Everything the study changes is a field of :class:`Options`.

Many seeds run side by side: the cells of all seeds form one list of ``seeds * cells`` cells.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import scipy.sparse as sp

from examples.interp import memory_toy as toy

# monomials (power of x, power of v), ordered by degree; the first is main's basis
POLYS = {
    "cubicv": ((0, 0), (1, 0), (0, 1), (2, 0), (0, 2), (0, 3)),
    "cubic": ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)),
    "quartv": ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (2, 1), (1, 2), (0, 3), (0, 4)),
}


class Options(NamedTuple):
    poly: str = "cubicv"
    top: int = 9  # highest order of the instantaneous fit
    partners: int = 8
    adapt: float = 1.5
    guard: float = 32.0
    keep: float = 1.0  # share of the particle's residual kept when a collision changes its state
    own_loss: bool = False  # the loss term of the virtual collisions uses the carried value
    relax: float = 0.0  # share of the residual dropped by every particle at every step
    wall_draws: int = 0  # 0: the realised re-emission; else virtual re-emissions per hit
    wall_keep: float = 0.0  # share of the residual kept at a wall hit (wall_draws > 0)
    gamma: float = 0.0  # memory: forgetting factor per step (0: no memory)
    memory_poly: str = "cubicv"
    memory_top: int = 9
    include: bool = True  # the current nodes enter the memory before it is used
    predict: bool = False  # advance the memory by the fitted collision increment
    couple: float = 0.0  # weight (nodes) of a penalty on the jumps between neighbouring cells
    pool: int = 1  # neighbouring seeds that share one field


class Record(NamedTuple):
    """One step, particles in slot order (B * N): state after the move, partner lists, hits."""

    x: np.ndarray
    v: np.ndarray
    v_post: np.ndarray
    hit: np.ndarray  # -1 none, 0 left, 1 right
    v_in: np.ndarray
    tau: np.ndarray


def rayleigh(rng, temp, size):
    return np.sqrt(-2.0 * temp * np.log(rng.random(size)))


def move(rng, m, x, v):
    end = x + v * m.dt
    hit = np.where(end <= 0, 0, np.where(end >= 1, 1, -1))
    wall = np.maximum(hit, 0)
    tau = np.where(hit >= 0, (wall - x) / v, 0.0)
    temp = np.where(hit == 0, m.t_left, m.t_right)
    out = rayleigh(rng, temp, x.size) * (1 - 2 * wall)
    x_new = np.where(hit >= 0, wall + out * (m.dt - tau), end)
    return np.clip(x_new, 1e-12, 1 - 1e-12), np.where(hit >= 0, out, v), hit, tau


def cells_of(m, x, seed):
    return seed * m.cells + np.minimum((x * m.cells).astype(int), m.cells - 1)


def cell_lists(cell, n_cells, rng=None):
    """Slots sorted by cell (random order inside a cell with ``rng``), start, count, rank."""
    key = cell if rng is None else cell + rng.random(cell.size)
    order = np.argsort(key, kind="stable")
    count = np.bincount(cell, minlength=n_cells)
    start = np.cumsum(count) - count
    rank = np.empty(cell.size, int)
    rank[order] = np.arange(cell.size) - np.repeat(start, count)
    return order, start, count, rank


def collide(rng, m, per, v, cell, n_cells):
    order, start, count, _ = cell_lists(cell, n_cells, rng)
    mean = 0.5 * count * (count - 1) * m.nu * m.dt / per
    pairs = np.minimum(np.floor(mean + rng.random(n_cells)).astype(int), count // 2)
    c = np.repeat(np.arange(n_cells), pairs)
    k = np.arange(c.size) - np.repeat(np.cumsum(pairs) - pairs, pairs)
    i, j = order[start[c] + 2 * k], order[start[c] + 2 * k + 1]
    th = 2 * np.pi * rng.random(c.size)
    out = v.copy()
    out[i], out[j] = v[i] * np.cos(th) - v[j] * np.sin(th), v[i] * np.sin(th) + v[j] * np.cos(th)
    return out


def forward(m, per, seeds, key, warmup=200):
    """``(x0, v0, records)`` of ``seeds`` independent gases with ``per`` particles per cell."""
    rng = np.random.default_rng(key)
    n = per * m.cells
    seed = np.repeat(np.arange(seeds), n)
    x = rng.random(seeds * n)
    v = rng.normal(size=x.size) * np.sqrt(m.t_left + (m.t_right - m.t_left) * x)
    records, start = [], None
    for k in range(warmup + m.steps):
        if k == warmup:
            start = (x, v)
        x, v_new, hit, tau = move(rng, m, x, v)
        v_post = collide(rng, m, per, v_new, cells_of(m, x, seed), seeds * m.cells)
        if k >= warmup:
            records.append(Record(x, v_new, v_post, hit, v, tau))
        v = v_post
    return *start, records


# ---------------------------------------------------------------- fits


class Fit(NamedTuple):
    poly: str
    whiten: np.ndarray  # (G, p, p)
    levels: np.ndarray  # (G, orders, p)
    top: np.ndarray  # (G,)


def design(poly, x, v):
    px = np.stack((np.ones_like(x), x, x * x, x**3))
    pv = np.stack((np.ones_like(v), v, v * v, v**3, v**4))
    return np.stack([px[a] * pv[b] for a, b in POLYS[poly]], axis=1)


def sizes(poly):
    deg = [a + b for a, b in POLYS[poly]]
    return [sum(d <= g for d in deg) for g in range(max(deg) + 1)]


def normal_sums(group, n_groups, f, y, w):
    """``(A, b, count)``: sums over the nodes of each group of w f f^T, w f y, w."""
    s = sp.csr_matrix((w, (group, np.arange(group.size))), shape=(n_groups, group.size))
    p = f.shape[1]
    a = (s @ (f[:, :, None] * f[:, None, :]).reshape(-1, p * p)).reshape(n_groups, p, p)
    return a, s @ (f * y[:, None]), np.asarray(s.sum(1)).ravel()


def solve(poly, sums, adapt, top):
    a, b, count = sums
    p = a.shape[1]
    scale = np.trace(a, axis1=1, axis2=2) / p
    ridge = np.eye(p) * 1e-8
    a = a + ridge * scale[:, None, None] + np.eye(p) * (count <= 0)[:, None, None]
    whiten = np.linalg.inv(np.linalg.cholesky(a + 1e-12 * np.eye(p)))
    u = np.einsum("gij,gj->gi", whiten, b)
    cum = sizes(poly)
    levels = np.zeros((a.shape[0], len(cum), p))
    for g, s in enumerate(cum):
        levels[:, g, :s] = np.einsum("gji,gj->gi", whiten[:, :s, :s], u[:, :s])
    best = np.sum(np.asarray(cum)[None] * adapt <= count[:, None], axis=1) - 1
    return Fit(poly, whiten, levels, np.clip(best, 0, top))


def evaluate(fit, group, x, v, guard):
    f = design(fit.poly, x, v)
    z = np.cumsum(np.einsum("qij,qj->qi", fit.whiten[group], f) ** 2, axis=1)
    h = z[:, np.asarray(sizes(fit.poly)) - 1]
    lev = np.arange(h.shape[1])
    ok = ((h <= guard) & (lev[None] <= fit.top[group][:, None])) | (lev[None] == 0)
    level = np.max(np.where(ok, lev[None], 0), axis=1)
    return np.sum(f * fit.levels[group, level], axis=1)


def coupled(poly, sums, cells, weight):
    """One polynomial per cell and side, all cells of a gas solved together with the penalty
    ``weight`` times the mean squared jump at the faces (velocities of a unit Gaussian; next to a
    wall cell each of its two sides is tied to the neighbour over its own velocities)."""
    a, b, count = sums
    p, half = a.shape[1], count.size // 2
    v, wv = np.polynomial.hermite_e.hermegauss(16)
    wv = weight * wv / wv.sum()
    left, right = (design(poly, np.full(16, s), v) for s in (0.5, -0.5))
    rows = [(c, c + 1, np.ones(16)) for c in range(1, cells - 2)]  # interior faces
    for up in (0, 1):  # up: the v > 0 half, held by the second set of groups in the wall cells
        side = np.where((v > 0) == bool(up), 1.0, 0.0)
        rows += [(cells * up, 1, side), (cells - 2, cells * up + cells - 1, side)]
    joint = np.zeros((2 * cells, p, 2 * cells, p))
    for i, j, side in rows:
        d = np.concatenate((left, -right), 1)
        block = np.einsum("qi,q,qj->ij", d, wv * side, d)
        for m, x in ((i, 0), (j, p)):
            for n, y in ((i, 0), (j, p)):
                joint[m, :, n] += block[x : x + p, y : y + p]
    gases = half // cells
    index = (np.arange(gases)[:, None, None] * cells + np.arange(2)[:, None] * half
             + np.arange(cells)).reshape(gases, -1)  # fmt: skip
    full = np.broadcast_to(joint, (gases, *joint.shape)).copy()
    k = np.arange(2 * cells)
    full[:, k, :, k] += a[index].transpose(1, 0, 2, 3)
    size = 2 * cells * p
    full = full.reshape(gases, size, size) + 1e-6 * np.eye(size)
    beta = np.linalg.solve(full, b[index].reshape(gases, size, 1)).reshape(gases, 2 * cells, p)
    levels = np.zeros((count.size, len(sizes(poly)), p))
    levels[index] = beta[:, :, None]
    top = np.full(count.size, levels.shape[1] - 1)
    return Fit(poly, np.zeros_like(a), levels, top)  # no leverage test: the penalty bounds it


class Field(NamedTuple):
    """Memory polynomial plus the instantaneous fit of the residual (either may be None)."""

    now: Fit
    memory: Fit | None
    guard: float

    def __call__(self, group, x, v):
        out = evaluate(self.now, group, x, v, self.guard)
        return out if self.memory is None else out + evaluate(self.memory, group, x, v, self.guard)


def share_empty(sums, n_wall):
    """A wall side without nodes takes the sums of the other side (main: the unsplit fit)."""
    a, b, count = sums
    g = count.size // 2
    for s in range(2):
        here, there = slice(s * g, (s + 1) * g), slice((1 - s) * g, (2 - s) * g)
        empty = (count[here] <= 0) & n_wall
        for z in (a, b, count):
            z[here][empty] = z[there][empty]
    return a, b, count


# ---------------------------------------------------------------- the reverse sweep


class Sweep:
    """The backward of one set of histories under ``opt``; ``run()`` returns the per-seed
    gradients and the errors of the carried values and of the field against the exact value."""

    def __init__(self, m, per, seeds, hist, opt, exact=None, key=1, pilot=None):
        self.m, self.per, self.seeds, self.opt, self.exact = m, per, seeds, opt, exact
        self.x0, self.v0, self.records = hist
        self.n = per * m.cells
        self.seed = np.repeat(np.arange(seeds), self.n)
        self.rng = np.random.default_rng(key)
        self.pilot = pilot
        g = (seeds + opt.pool - 1) // opt.pool * m.cells
        self.n_groups = 2 * g  # second half: the v > 0 side of the wall cells
        local = np.arange(g) % m.cells
        self.wall = (local == 0) | (local == m.cells - 1)
        self.memory = None
        self.fits = {}

    # groups and scaled coordinates ------------------------------------------------
    def place(self, x, v, home=None):
        """Fit group and scaled offset; ``home``: the cell that owns the query."""
        c = np.minimum((x * self.m.cells).astype(int), self.m.cells - 1) if home is None else home
        side = ((c == 0) | (c == self.m.cells - 1)) & (v > 0)
        g = self.block + c + side * (self.n_groups // 2)
        return g, x * self.m.cells - c - 0.5

    def crossing(self, x, v):
        end = x + v * self.m.dt
        return np.where(end <= 0, 0, np.where(end >= 1, 1, -1))

    def value(self, field, x, v, home, slots, k):
        """Field value under the wall map; ``k``: the step whose move follows."""
        if k >= self.m.steps:
            return np.zeros_like(x)
        m = self.m
        self.block = self.seed[slots] // self.opt.pool * m.cells
        hit = self.crossing(x, v)
        r = np.flatnonzero(hit >= 0)
        xq, vq = x.copy(), v.copy()
        wall = hit[r]
        tau = (wall - x[r]) / v[r]
        out = rayleigh(self.rng, np.where(wall == 0, m.t_left, m.t_right), r.size) * (1 - 2 * wall)
        xq[r], vq[r] = wall - out * tau, out
        g, o = self.place(xq, vq, home)
        val = field(g, o, vq)
        w = float(k >= m.steps - m.window)
        val[r] += w * (wall == 0) * (np.abs(v[r]) + np.abs(out))
        return val

    # fields -----------------------------------------------------------------------
    def build(self, x, v, home, lam, k):
        """The field of the nodes (x, v, lam) at the state before the move of step k."""
        o = self.opt
        self.block = self.seed // o.pool * self.m.cells
        g, s = self.place(x, v, home)
        w = (self.crossing(x, v) < 0).astype(float)
        w = w if k < self.m.steps else np.ones_like(w)
        mem = self.pilot[k] if self.pilot is not None else None
        if o.gamma > 0:
            now = normal_sums(g, self.n_groups, design(o.memory_poly, s, v), lam, w)
            old = self.memory
            new = now if old is None else [o.gamma * a + b for a, b in zip(old, now, strict=True)]
            use = new if o.include or old is None else old
            use = share_empty([z.copy() for z in use], self.wall)
            mem = solve(o.memory_poly, use, o.adapt, o.memory_top)
            if k == int(k):  # the wall step's extra fit does not advance the memory
                self.memory = new
        y = lam if mem is None else lam - evaluate(mem, g, s, v, o.guard)
        sums = share_empty(
            normal_sums(g, self.n_groups, design(o.poly, s, v), y, w), self.wall
        )  # fmt: skip
        if o.couple:
            return Field(coupled(o.poly, sums, self.m.cells, o.couple), mem, o.guard)
        return Field(solve(o.poly, sums, o.adapt, o.top), mem, o.guard)

    def advance_memory(self, x, v, home, delta):
        """Prediction: the memory's right-hand side moves by A beta(increment)."""
        self.block = self.seed // self.opt.pool * self.m.cells
        g, s = self.place(x, v, home)
        poly = self.opt.memory_poly
        now = normal_sums(g, self.n_groups, design(poly, s, v), delta, np.ones_like(x))
        fit = solve(poly, share_empty(list(now), self.wall), self.opt.adapt, 2)
        beta = fit.levels[np.arange(self.n_groups), fit.top]
        a, b, count = self.memory
        self.memory = [a, b + np.einsum("gij,gj->gi", a, beta), count]

    # one step -----------------------------------------------------------------------
    def collisions(self, rec, lam, home, field, k):
        m, o = self.m, self.opt
        cell = self.seed * m.cells + home
        order, start, count, rank = cell_lists(cell, self.seeds * m.cells)
        slots = np.arange(cell.size)
        n_c = count[cell]
        at_node = self.value(field, rec.x, rec.v_post, home, slots, k + 1)
        delta = np.zeros_like(lam)
        for _ in range(o.partners):
            u = np.floor(self.rng.random(cell.size) * np.maximum(n_c - 1, 1)).astype(int)
            j = order[start[cell] + (rank + 1 + u) % n_c]
            th = 2 * np.pi * self.rng.random(cell.size)
            vi, vj = rec.v_post, rec.v_post[j]
            a, b = vi * np.cos(th) - vj * np.sin(th), vi * np.sin(th) + vj * np.cos(th)
            four = self.value(field, rec.x, a, home, slots, k + 1)
            four += self.value(field, rec.x[j], b, home, slots, k + 1)
            delta += four - at_node - at_node[j]
        return at_node, delta * m.nu * m.dt * (n_c - 1) / (self.per * o.partners)

    def step(self, k, lam):
        m, o, rec = self.m, self.opt, self.records[k]
        home = np.minimum((rec.x * m.cells).astype(int), m.cells - 1)
        field = self.build(rec.x, rec.v_post, home, lam, k + 1)
        at_node, delta = self.collisions(rec, lam, home, field, k)
        self.track(k, rec, lam, at_node)
        if o.own_loss:
            cell = self.seed * m.cells + home
            rate = m.nu * m.dt * (np.bincount(cell)[cell] - 1) / self.per
            delta = delta - rate * (lam - at_node)
        if o.relax:
            lam = lam + o.relax * (at_node - lam)
        lam = lam + delta
        self.grad["nu"] += 0.5 * delta
        slots = np.arange(lam.size)
        moved = np.flatnonzero(rec.v != rec.v_post)
        before = self.value(field, rec.x[moved], rec.v[moved], home[moved], slots[moved], k + 1)
        drop = (1.0 - o.keep) * (lam[moved] - delta[moved] - at_node[moved])
        lam[moved] += before - at_node[moved] - drop
        if o.gamma > 0 and o.predict:
            self.advance_memory(rec.x, rec.v_post, home, delta)
        return self.wall_step(k, rec, lam, home)

    def wall_step(self, k, rec, lam, home):
        m, o = self.m, self.opt
        w = float(k >= m.steps - m.window)
        hit = np.flatnonzero(rec.hit >= 0)
        left = (rec.hit == 0).astype(float)
        score = rec.v**2 / (2 * m.t_left) - 1.0
        self.grad["t_left"] += left * score * (lam + w * rec.v)
        out = lam + w * left * (np.abs(rec.v_in) + np.abs(rec.v))
        if o.wall_draws and hit.size:
            field = self.build(rec.x, rec.v, home, lam, k + 0.5)
            out[hit] = self.wall_average(k, rec, lam, home, field, hit, w)
        return out

    def wall_average(self, k, rec, lam, home, field, hit, w):
        m, o = self.m, self.opt
        wall, total, tl = rec.hit[hit], 0.0, 0.0
        temp = np.where(wall == 0, m.t_left, m.t_right)
        self.block = self.seed[hit] // o.pool * m.cells
        for _ in range(o.wall_draws):
            v = rayleigh(self.rng, temp, hit.size) * (1 - 2 * wall)
            g, s = self.place(wall + v * (m.dt - rec.tau[hit]), v, wall * (m.cells - 1))
            val = field(g, s, v) + w * (wall == 0) * np.abs(v)
            total = total + val / o.wall_draws
            tl = tl + (wall == 0) * (v**2 / (2 * m.t_left) - 1.0) * val / o.wall_draws
        self.grad["t_left_v"][hit] += tl
        g, s = self.place(rec.x[hit], rec.v[hit], wall * (m.cells - 1))
        residual = lam[hit] - field(g, s, rec.v[hit])
        return total + w * (wall == 0) * np.abs(rec.v_in[hit]) + o.wall_keep * residual

    # diagnostics ---------------------------------------------------------------------
    def truth(self, name, k, x, v):
        table = self.exact[name][k]
        i, wx = toy.position_weights(x, table.shape[0])
        nodes = self.nodes
        j, wv = toy.side_weights(np.clip(v, nodes[0], nodes[-1]), nodes, nodes[1] - nodes[0])
        return np.einsum("qa,qb,qab->q", wx, wv, table[i[:, :, None], j[:, None, :]])

    def track(self, k, rec, lam, at_node):
        if self.exact is None or k % self.every:
            return
        t = self.truth("lam", k + 1, rec.x, rec.v_post)
        self.err[k] = (np.sqrt(np.mean((lam - t) ** 2)), np.sqrt(np.mean((at_node - t) ** 2)),
                       np.std(t))  # fmt: skip

    def run(self, every=25, nodes=None):
        self.every, self.err = every, {}
        self.nodes = toy.velocity_grid(toy.Grid()) if nodes is None else nodes
        lam = np.zeros(self.seeds * self.n)
        self.grad = {k: np.zeros_like(lam) for k in ("nu", "t_left", "t_left_v")}
        for k in range(self.m.steps - 1, -1, -1):
            lam = self.step(k, lam)
        return self.reduce(lam)

    def reduce(self, lam):
        out = {k: v.reshape(self.seeds, -1).sum(1) / self.n for k, v in self.grad.items()}
        lam = lam.reshape(self.seeds, -1)
        base = lam - lam.mean(1, keepdims=True)
        for name, s in toy.initial_scores(self.x0, self.v0).items():
            out[name] = np.mean(s.reshape(self.seeds, -1) * base, axis=1)
        self.lam0 = lam
        return out


def oracle(m, per, seeds, hist, exact, nodes):
    """The same estimators with the exact value at the same states: the noise of the forward."""
    s = Sweep(m, per, seeds, hist, Options(), exact)
    s.nodes = nodes
    out = {k: np.zeros(seeds * s.n) for k in ("nu", "t_left", "t_left_v")}
    for k in range(m.steps):
        r = s.records[k]
        w = float(k >= m.steps - m.window)
        left = np.flatnonzero(r.hit == 0)
        val = s.truth("post", k, r.x[left], r.v[left]) + w * r.v[left]
        out["t_left"][left] += (r.v[left] ** 2 / (2 * m.t_left) - 1.0) * val
        inc = s.truth("post", k, r.x, r.v_post) - s.truth("lam", k + 1, r.x, r.v_post)
        out["nu"] += 0.5 * inc
    s.grad = out
    return s.reduce(s.truth("lam", 0, s.x0, s.v0))
