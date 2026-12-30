"""Host-side geometry adapter for the forward cubic B-spline LevelSet."""

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter
from scipy.spatial import cKDTree


def dot(a, b):
    return np.sum(a * b, axis=-1)


def frames(n):
    if n.shape[1] == 2:
        return np.stack((n, np.column_stack((-n[:, 1], n[:, 0]))), axis=1)
    tangent = np.cross(np.eye(3)[np.argmin(abs(n), axis=1)], n)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    return np.stack((n, tangent, np.cross(n, tangent)), axis=1)


class Surface:
    """Sample the zero set, retaining the original spline for every flight."""

    def __init__(self, body, patches):
        self.coef = np.asarray(body.coef, dtype=float)
        self.dim = self.coef.ndim
        self.lo = np.asarray(body.lo)
        self.h = float(body.h)
        if self.dim not in (2, 3) or patches < 4:
            raise ValueError("Expected a 2D or 3D spline and at least four patches")
        # Enumerate intersections on knot-grid edges, then refine on the spline.
        from scipy.ndimage import convolve1d

        phi = self.coef
        for i in range(self.dim):
            phi = convolve1d(phi, [1 / 6, 2 / 3, 1 / 6], axis=i, mode="nearest")
        roots = []
        for i in range(self.dim):
            m = np.diff((phi < 0).astype(int), axis=i) != 0
            a = np.argwhere(m)
            b = a + np.eye(self.dim, dtype=int)[i]
            left = phi[tuple(a.T)]
            f = left / (left - phi[tuple(b.T)])
            roots.append(self.lo + self.h * (a + (b - a) * f[:, None]))
        roots = np.concatenate(roots)
        if len(roots) < patches:
            raise ValueError("Too few resolved zero crossings for this patch count")
        self.cloud, self.normals = self.project(roots, 4)
        self.tree = cKDTree(self.cloud)
        # Farthest point sampling covers disconnected components without
        # imposing a center, angle convention, symmetry or topology.
        dist = np.full(len(roots), np.inf)
        chosen = []
        for _ in range(patches):
            k = dist.argmax()
            if dist[k] < 1e-16 * self.h**2:
                raise ValueError("Too few distinct surface points")
            chosen.append(k)
            diff = self.cloud - self.cloud[k]
            dist = np.minimum(dist, dot(diff, diff))
        self.x = self.cloud[chosen]
        self.n = self.normals[chosen]
        self.frame = frames(self.n)
        self.patches = cKDTree(self.x)
        self.pitch = np.median(self.patches.query(self.x, 2)[0][:, 1])

    @classmethod
    def from_samples(cls, values, lo, h, patches):
        from types import SimpleNamespace

        return cls(SimpleNamespace(coef=spline_filter(values, mode="nearest"), lo=lo, h=h), patches)

    def phi(self, x):
        return map_coordinates(
            self.coef, ((x - self.lo) / self.h).T, order=3, mode="nearest", prefilter=False
        )

    def gradient(self, x):
        eps = self.h * 1.0e-4
        return np.stack(
            [(self.phi(x + e) - self.phi(x - e)) / (2 * eps) for e in np.eye(self.dim) * eps],
            axis=-1,
        )

    def project(self, x, count=3):
        y = x.copy()
        for _ in range(count):
            grad = self.gradient(y)
            sq = dot(grad, grad)
            if np.any(sq < 1e-25):
                raise ValueError("Singular level set at a surface candidate")
            y -= grad * (self.phi(y) / sq)[:, None]
        grad = self.gradient(y)
        return y, grad / np.linalg.norm(grad, axis=1, keepdims=True)

    def foot(self, x):
        # Initialize near the closest branch even outside the narrow band.
        # Solve the closest-point equations y + d n(y) = x, phi(y) = 0.
        _, idx = self.tree.query(x)
        y = self.cloud[idx].copy()
        n = self.normals[idx]
        for _ in range(3):
            off = x - y
            distance = dot(off, n)
            tangent = off - n * distance[:, None]
            # Directional curvature gives a scalar Newton preconditioner.
            length = np.linalg.norm(tangent, axis=1)
            direction = tangent / np.maximum(length, 1e-14)[:, None]
            e = self.h * 0.01 * direction
            k = (self.phi(y + e) + self.phi(y - e) - 2 * self.phi(y)) / (0.01 * self.h) ** 2
            k /= np.linalg.norm(self.gradient(y), axis=1)
            factor = np.maximum(1 + distance * k, 0.35)
            delta = tangent / np.maximum(factor, length / self.h)[:, None]
            y, n = self.project(y + delta, 1)
        return y, n, dot(x - y, n)

    def crossing(self, x, v, tau):
        """First entering root, including immediate inward motion at the wall."""
        v = v[:, : self.dim]
        tau = np.broadcast_to(tau, (len(x),))
        time = np.full(len(x), np.inf)
        if not len(x):
            return time
        phi = self.phi(x)
        tol = 1.0e-8 * self.h
        wall = np.flatnonzero(abs(phi) <= tol)
        g = self.gradient(x[wall])
        time[wall[dot(g, v[wall]) < -1.0e-10 * np.linalg.norm(v[wall], axis=1)]] = 0
        m = max(8, int(np.ceil(2 * np.max(np.linalg.norm(v, axis=1) * tau) / self.h)))
        for i in range(1, m + 1):
            q = np.flatnonzero(np.isinf(time) & (phi >= -tol))
            if not len(q):
                break
            b = tau[q] * i / m
            inside = self.phi(x[q] + v[q] * b[:, None]) < -tol
            q = q[inside]
            if not len(q):
                continue
            b = b[inside]
            a = tau[q] * (i - 1) / m
            for _ in range(30):
                mid = (a + b) * 0.5
                positive = self.phi(x[q] + v[q] * mid[:, None]) > 0
                a = np.where(positive, mid, a)
                b = np.where(positive, b, mid)
            time[q] = (a + b) * 0.5
        return time
