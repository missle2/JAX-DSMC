"""Circular characteristics in the local normal/tangent velocity basis."""

import numpy as np
from scipy.sparse import coo_matrix
from pair_window import Plane, interp, velocity


class Disk(Plane):
    def __init__(self, grid, scale, d, dt, thermal, acc, angles, cell_width=0.5, *, harmonic=True):
        super().__init__(grid, scale, d, dt, thermal, acc, angles, cell_width)
        self.harmonic = harmonic
        radius = 3.0
        count = len(angles)
        nv = len(self.vn)
        size = len(d) * nv
        r = np.repeat(radius + d, nv)
        u, t = np.tile(self.vn, len(d)), np.tile(self.vt, len(d))
        # First positive intersection via the stable root of the quadratic.
        disc = (radius * u) ** 2 - (r * r - radius**2) * t * t
        time = np.full(size, np.inf)
        inward = (u < 0) & (disc > 0)
        time[inward] = (
            (r[inward] - radius)
            * (r[inward] + radius)
            / (-r[inward] * u[inward] + np.sqrt(disc[inward]))
        )
        hit = time < dt
        self.crossing = hit
        entries = {}

        def drift(rows, start, angle, normal, tangent, energy, tau, prob):
            x = start + normal * tau
            y = tangent * tau
            length = np.hypot(x, y)
            turn = np.arctan2(y, x)
            offset = (angle + turn) * count / (2 * np.pi)
            weights = self.angle_weights(offset)
            vn = (normal * x + tangent * y) / length
            vt = tangent * start / length
            i, b = interp(d, length - radius)
            live = length <= radius + d[-1]
            for j, w in velocity(grid, scale, vn, vt, energy):
                for k, a in [(i, 1 - b), (i + 1, b)]:
                    for l, c in weights:
                        weight = w * a * c * prob
                        use = live & (weight != 0)
                        for shift in np.unique(l[use]):
                            keep = use & (l == shift)
                            entries.setdefault(shift, []).append(
                                (rows[keep], (k * nv + j)[keep], weight[keep])
                            )

        q = np.flatnonzero(~hit)
        drift(q, r[q], 0.0, u[q], t[q], u[q] ** 2 + t[q] ** 2, dt, 1.0)
        q = np.flatnonzero(hit)
        angle = np.arctan2(t[q] * time[q], r[q] + u[q] * time[q])
        normal = -np.sqrt(disc[q]) / radius
        tangent = r[q] * t[q] / radius
        remaining = dt - time[q]
        theta = angles[:, None] + angle
        self.impulse = np.zeros((count, size))
        self.impulse[:, q] = ((2 - acc) * normal - acc * np.sqrt(np.pi / 2) * thermal) * np.cos(
            theta
        ) - acc * tangent * np.sin(theta)
        if acc < 1:
            drift(q, radius, angle, -normal, tangent, u[q] ** 2 + t[q] ** 2, remaining, 1 - acc)
        if acc:
            nodes, weights = np.polynomial.laguerre.laggauss(12)
            speeds = np.sqrt(2 * nodes)
            if harmonic:
                # Match the analytic Rayleigh mean used by the impulse and
                # preserve the exact second moment of the diffuse wall law.
                mean = np.sqrt(np.pi / 2)
                centered = speeds - weights @ speeds
                speeds = mean + centered * np.sqrt((2 - mean**2) / (weights @ (centered**2)))
            for speed, w in zip(thermal * speeds, weights):
                for sign in (-1, 1):
                    drift(
                        q,
                        radius,
                        angle,
                        speed,
                        sign * thermal,
                        speed**2 + 2 * thermal**2,
                        remaining,
                        acc * w / 2,
                    )
        self.ops = {}
        for shift, items in entries.items():
            row, col, weight = map(np.concatenate, zip(*items))
            self.ops[shift] = coo_matrix((weight, (row, col)), shape=(size, size)).tocsr()

    def angle_weights(self, offset):
        count = len(self.angles)
        p = np.floor(offset).astype(int)
        frac = offset - p
        weights = [(p, 1 - frac), (p + 1, frac)]
        if self.harmonic:
            # Reproduce constant, sin and cos exactly. Global momentum
            # must survive rotation into the local velocity frame.
            center = np.floor(offset).astype(int)
            pitch = 2 * np.pi / count
            # Blend adjacent three-point stencils to avoid jumps when the
            # interpolation center changes. Combine their shared weights.
            delta = (offset - center) * pitch
            even = (np.sin(delta / 2) / np.sin(pitch / 2)) ** 2
            odd = np.sin(delta) / np.sin(pitch)
            left = (even - odd) / 2
            right = (even + odd) / 2
            back = delta - pitch
            e2 = (np.sin(back / 2) / np.sin(pitch / 2)) ** 2
            o2 = np.sin(back) / np.sin(pitch)
            weights = [
                (center - 1, (1 - frac) * left),
                (center, (1 - frac) * (1 - even) + frac * (e2 - o2) / 2),
                (center + 1, (1 - frac) * right + frac * (1 - e2)),
                (center + 2, frac * (e2 + o2) / 2),
            ]
        return weights

    def move(self, value, active):
        fields = value.reshape(-1, *self.impulse.shape)
        flat = fields.reshape(-1, fields.shape[-1]).T.copy()
        out = np.zeros_like(fields)
        for shift, op in self.ops.items():
            result = (op @ flat).T.reshape(fields.shape)
            out += np.roll(result, -shift, axis=1) if shift else result
        if active:
            out += self.impulse
        return out.reshape(value.shape)
