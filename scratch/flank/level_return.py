"""Geometry-independent two-particle reference for stationary Maxwell walls."""

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from return_surface import dot, frames
from pair_window import matrices, projection, interp


def tangent_nodes(dim):
    if dim == 2:
        return np.array([[0.0], [1.0], [-1.0]])
    return np.array([[0.0, 0.0], [1.0, 0.0], [-0.5, np.sqrt(0.75)], [-0.5, -np.sqrt(0.75)]])


class LevelReturn:
    def __init__(
        self,
        surface,
        cell,
        dt,
        bulk,
        thermal,
        wall,
        acc,
        *,
        order=9,
        points=48,
        depth=6,
        quadrature=6,
    ):
        if not 0 <= acc <= 1 or (acc and wall <= 0):
            raise ValueError("Expected a stationary Maxwell wall with positive thermal speed")
        if min(cell, dt, thermal, depth) <= 0 or min(order, points, quadrature) < 2:
            raise ValueError("Invalid velocity, quadrature, time or spatial resolution")
        self.surface = surface
        self.dim = D = surface.dim
        self.h = cell
        self.dt = dt
        self.acc = acc
        self.wall = wall if acc else 0.0
        self.bulk = bulk
        self.scale = np.hypot(bulk, 2 * max(thermal, self.wall))
        self.d = cell * depth * np.linspace(0, 1, points) ** 1.7
        self.grid = (bulk + 5 * max(thermal, self.wall)) * np.linspace(0, 1, order) ** 1.7
        self.tv = tangent_nodes(D)
        self.vn = np.repeat(np.r_[self.grid, -self.grid], D + 1)
        self.local = np.column_stack([self.vn, self.scale * np.tile(self.tv, (2 * order, 1))])
        self.nodes = surface.x[:, None] + self.d[None, :, None] * surface.n[:, None]
        self.vel = self.local @ surface.frame
        self.shape = (len(surface.x), points, len(self.vn))
        self.size = np.prod(self.shape)
        self.avg = projection(self.d, cell, True)
        self.build(quadrature)

    def stencil(self, x, v, energy):
        """Reconstruct at fixed sign of the normal speed, preserving 1, v and energy."""
        s = self.surface
        D = self.dim
        y, n, d = s.foot(x)
        u = dot(v, n)
        dist, ids = s.patches.query(y, min(len(s.x), 5 if D == 2 else 7))
        n0 = s.n[ids]
        # Cardinal moving least squares in the tangent chart. Avoid mixing
        # opposite sheets and fade the outermost neighbor out continuously.
        rr = dist / np.maximum(dist[:, -1:], 1.0e-14)
        raw = (1 - rr) ** 2 / (rr**2 + 1.0e-12) * np.maximum(0, dot(n[:, None], n0)) ** 2
        raw[raw.sum(1) == 0, 0] = 1
        # A signed tangent-plane reconstruction in 3D is unstable under
        # repeated propagation. Use positive cardinal weights there.
        weights = raw / raw.sum(1)[:, None]
        if D == 2:
            z = np.einsum("nkd,nad->nka", s.x[ids] - y[:, None], frames(n)[:, 1:]) / s.pitch
            z = np.concatenate([z, z * z], axis=2)
            mean = np.sum(raw[:, :, None] * z, 1) / raw.sum(1)[:, None]
            centered = z - mean[:, None]
            cov = (centered.transpose(0, 2, 1) * raw[:, None]) @ centered
            coef = np.linalg.solve(cov + 1.0e-7 * np.eye(2), mean[..., None])
            weights -= raw * (centered @ coef)[..., 0]
        # Transport tangential components by the minimal rotation n -> n0.
        tangent = v - u[:, None] * n
        rot = tangent[:, None] - (
            (dot(tangent[:, None], n0) / np.maximum(1 + dot(n[:, None], n0), 1.0e-12))[:, :, None]
            * (n[:, None] + n0)
        )
        # Correct the momentum defect of the angular interpolation using a
        # same-sign normal slope at fixed energy. No opposite trace leaks in.
        defect = v - np.sum(weights[:, :, None] * (rot + u[:, None, None] * n0), 1)
        local = np.einsum("nkd,nkad->nka", rot + defect[:, None], s.frame[ids])
        i, b = interp(self.d, np.maximum(d, 0))
        j, f = interp(self.grid, abs(u))
        weights = weights * (d <= self.d[-1])[:, None]
        base = (ids * len(self.d) + i[:, None]) * len(self.vn) + (u < 0)[:, None] * len(
            self.grid
        ) * (D + 1)
        lin = local[:, :, 1:] @ self.tv[1:].T / self.scale

        def coeff(k, m, t):
            residual = (energy * m - self.grid[k] ** 2 * m) / self.scale**2
            return np.concatenate(
                [
                    (m - residual)[:, None, None] + np.zeros_like(t[:, :, :1]),
                    (residual[:, None, None] + (D - 1) * t) / D,
                ],
                axis=2,
            )

        # Two interpolation nodes followed by a correction for the
        # residual normal component at fixed kinetic energy.
        for k, a in ((j, 1 - f), (j + 1, f)):
            q = coeff(k, a, lin * a[:, None, None])
            for l, r in ((0, 1 - b), (1, b)):
                yield (
                    base[:, :, None]
                    + l * len(self.vn)
                    + k[:, None, None] * (D + 1)
                    + np.arange(D + 1),
                    q * (weights * r[:, None])[:, :, None],
                )
        delta = local[:, :, 0] * np.where(u < 0, -1, 1)[:, None] / self.grid[-1]
        for k, sign in ((0, -1), (len(self.grid) - 1, 1)):
            m = (energy - self.grid[k] ** 2) / self.scale**2
            q = np.column_stack([1 - m, np.tile(m[:, None] / D, (1, D))])
            for l, r in ((0, 1 - b), (1, b)):
                yield (
                    base[:, :, None] + l * len(self.vn) + k * (D + 1) + np.arange(D + 1),
                    q[:, None, :] * (sign * delta * weights * r[:, None])[:, :, None],
                )

    def sample(self, value, x, v):
        fields = value.reshape(-1, self.size)
        result = np.zeros((len(x), len(fields)))
        for a in range(0, len(x), 4096):
            sl = slice(a, a + 4096)
            for idx, w in self.stencil(x[sl], v[sl, : self.dim], dot(v[sl], v[sl])):
                result[sl] += np.einsum("mnij,nij->nm", fields[:, idx], w)
        return result

    def build(self, quadrature):
        D = self.dim
        s = self.surface
        x = np.repeat(self.nodes, len(self.vn), axis=1).reshape(-1, D)
        v = np.broadcast_to(self.vel[:, None], (*self.shape, D)).reshape(-1, D)
        # Clip the tube where a normal enters a different part of the solid.
        valid = np.logical_and.accumulate(
            s.phi(self.nodes.reshape(-1, D)).reshape(self.shape[:2]) >= -1e-8 * s.h, axis=1
        )
        self.valid = np.repeat(valid, len(self.vn)).reshape(self.shape)
        self.impulse = np.zeros(self.size)
        self.stream = csr_matrix((self.size, self.size))
        nodes, weights = np.polynomial.laguerre.laggauss(quadrature)
        speeds = np.sqrt(2 * nodes)
        mean = np.sqrt(np.pi / 2)
        centered = speeds - weights @ speeds
        speeds = self.wall * (mean + centered * np.sqrt((2 - mean**2) / (weights @ (centered**2))))

        def deposit(rows, x, v, e, p):
            for start in range(0, len(rows), 4096):
                sl = slice(start, start + 4096)
                data = []
                for idx, w in self.stencil(x[sl], v[sl], e[sl]):
                    w = w * p[sl, None, None]
                    keep = abs(w) > 1e-14
                    data.append(
                        (np.broadcast_to(rows[sl, None, None], w.shape)[keep], idx[keep], w[keep])
                    )
                ii, jj, ww = map(np.concatenate, zip(*data))
                self.stream += coo_matrix((ww, (ii, jj)), shape=self.stream.shape).tocsr()

        def propagate(rows, x, v, e, tau, p, bounce):
            if len(rows) == 0:
                return
            t = s.crossing(x, v, tau)
            hit = t < tau
            q = ~hit
            deposit(rows[q], x[q] + tau[q, None] * v[q], v[q], e[q], p[q])
            if not hit.any():
                return
            if bounce >= 4:
                raise RuntimeError("Unresolved repeated return within a single move")
            idx = rows[hit]
            y = x[hit] + t[hit, None] * v[hit]
            n = s.gradient(y)
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            vn = dot(v[hit], n)
            a = self.acc
            np.add.at(
                self.impulse,
                idx,
                p[hit]
                * ((1 - a) * 2 * vn * n[:, 0] + a * (v[hit, 0] - mean * self.wall * n[:, 0])),
            )
            left = tau[hit] - t[hit]
            if a < 1:
                propagate(
                    idx, y, v[hit] - 2 * vn[:, None] * n, e[hit], left, p[hit] * (1 - a), bounce + 1
                )
            if a:
                tangents = frames(n)[:, 1:]
                for speed, w in zip(speeds, weights):
                    for tangent in np.moveaxis(tangents, 1, 0):
                        for sign in [-1, 1]:
                            out = speed * n + sign * np.sqrt(D - 1) * self.wall * tangent
                            propagate(
                                idx,
                                y,
                                out,
                                np.full(len(idx), speed**2 + 2 * self.wall**2),
                                left,
                                p[hit] * w / (2 * (D - 1)),
                                bounce + 1,
                            )

        rows = np.flatnonzero(self.valid)
        propagate(
            rows,
            x[rows],
            v[rows],
            dot(v[rows], v[rows]),
            np.full(len(rows), self.dt),
            np.ones(len(rows)),
            0,
        )
        self.impulse = self.impulse.reshape(self.shape)

    def solve(self, gas, steps, window, keep, group=10):
        v = np.zeros(self.shape)
        hist = {}
        for t in reversed(range(steps)):
            if t < steps - 1:
                if t == steps - 2 or (t + 1) % group == 0:
                    a, b = matrices(self.grid, self.scale, gas[t // group], self.dim)
                    tag = np.eye(len(self.vn)) + a / 4
                    both = tag + b / 4
                    A = np.linalg.matrix_power(tag, 4).transpose(0, 2, 1)
                    B = np.linalg.matrix_power(both, 4).transpose(0, 2, 1) - A
                f = (self.stream @ v.ravel()).reshape(self.shape)
                if t + 1 >= steps - window:
                    f += self.impulse
                v = f @ A + (self.avg @ f) @ B
                v[~self.valid] = 0
            if t in keep:
                if not np.isfinite(v).all():
                    raise FloatingPointError("Divergent reference")
                hist[t] = v.copy()
        return hist


class Gas:
    """Uniform shell sectors. Determine their volumes independently of the particles."""

    def __init__(self, model):
        self.m = model
        s = model.surface
        self.width = 0.6 * model.h
        dx = self.width / 4
        lo = s.cloud.min(0) - self.width
        count = np.ceil((s.cloud.max(0) + self.width - lo) / dx).astype(int)
        self.volume = np.zeros(len(s.x))
        for start in range(0, np.prod(count), 100000):
            idx = np.arange(start, min(start + 100000, np.prod(count)))
            x = lo + dx * (np.array(np.unravel_index(idx, count)).T + 0.5)
            good = s.phi(x) >= 0
            _, j = self.select(x[good])
            self.volume += np.bincount(j, minlength=len(s.x)) * dx**s.dim
        k = min(len(s.x), 3 if s.dim == 2 else 6)
        _, ids = s.patches.query(s.x, k)
        self.mix = np.zeros((len(s.x), len(s.x)))
        self.mix[np.arange(len(s.x))[:, None], ids] = 1
        self.mix *= s.n @ s.n.T > 0
        if np.any(self.mix @ self.volume <= 0):
            raise ValueError("Empty shell patch")

    def select(self, x):
        s = self.m.surface
        # Closest knot-edge sample and its tangent plane for shell membership.
        dist, j = s.tree.query(x, distance_upper_bound=self.width + 2 * s.h)
        q = np.flatnonzero(np.isfinite(dist))
        ids = j[q]
        d = dot(x[q] - s.cloud[ids], s.normals[ids])
        q = q[d < self.width]
        return q, s.patches.query(x[q])[1]

    def block(self, x, v, fnum, steps):
        m = self.m
        q, j = self.select(x)
        v = v[q]
        code = 8 * j + 4 * (v[:, 0] > 0.5 * m.bulk) + 2 * (v[:, 1] > 0) + (v[:, 2] > 0)

        def sums(values):
            return self.mix @ np.bincount(code, values, minlength=len(self.volume) * 8).reshape(
                -1, 8
            )

        count = sums(None)
        means = np.stack([sums(col) / np.maximum(1, count) for col in v.T], axis=2)
        means[:, :, : m.dim] = means[:, :, : m.dim] @ m.surface.frame.transpose(0, 2, 1)
        rate = count * (fnum / steps * m.dt * 2.67877573e-17) / (self.mix @ self.volume)[:, None]
        return np.dstack((means, rate))
