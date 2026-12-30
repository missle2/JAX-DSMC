"""Planar two-particle return reference driven only by forward gas samples."""

import ctypes
import json
import os
import sys
from pathlib import Path
import numpy as np
from return_replay import patch
from return_window import evaluate


def matrices(grid, scale, gas, dimension=2):
    gas = np.ascontiguousarray(gas, float)
    grid = np.ascontiguousarray(grid, float)
    if gas.ndim != 3 or gas.shape[-1] != 4 or grid.ndim != 1 or len(grid) < 2:
        raise ValueError("Expected (planes, bins, 4) gas and a 1D speed grid")
    if grid[0] != 0 or not (np.diff(grid) > 0).all() or scale <= 0:
        raise ValueError("Expected an increasing speed grid from zero and positive scale")
    lib = ctypes.CDLL(os.environ.get("PAIR_LIB", "/tmp/pair_kernel.so"))
    op = {2: "collision", 3: "collision3d"}[dimension]
    op = getattr(lib, op)
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    op.argtypes = [ctypes.c_int] * 3 + [ctypes.c_double] * 3 + [ptr] * 4
    op.restype = None
    size = 2 * (dimension + 1) * len(grid)
    tag = np.zeros((len(gas), size, size))
    other = np.zeros_like(tag)
    op(*gas.shape[:2], len(grid), scale, 0.81, 1.4, grid, gas, tag, other)
    return tag, other


def interp(grid, x):
    i = (np.searchsorted(grid, x, side="right") - 1).clip(0, len(grid) - 2)
    return i, (x - grid[i]) / (grid[i + 1] - grid[i])


def velocity(grid, scale, u, t, e):
    j, b = interp(grid, abs(u))
    for k, w in [(j, 1 - b), (j + 1, b)]:
        m = (e - grid[k] ** 2) / scale**2
        for a, c in enumerate([1 - m, 0.5 * (m + t / scale), 0.5 * (m - t / scale)]):
            yield 3 * (k + len(grid) * np.signbit(u)) + a, c * w


class Plane:
    def __init__(self, grid, scale, d, dt, thermal, acc, angles, cell_width=0.5):
        self.cell_width = cell_width
        self.grid, self.scale, self.d, self.dt = grid, scale, d, dt
        self.angles = angles
        self.vn = np.repeat(np.r_[grid, -grid], 3)
        self.vt = np.tile([0.0, scale, -scale], 2 * len(grid))
        end = d[:, None] + dt * self.vn
        hit = end < 0
        self.hit = np.nonzero(hit)
        self.l, self.w = interp(d, np.abs(end))
        self.w[end > d[-1]] = 0
        self.l[end > d[-1]] = len(d) - 2
        self.free = (end <= d[-1]) & (~hit)
        self.acc = acc
        self.reflect = (np.arange(len(self.vn)) + len(self.vn) // 2) % len(self.vn)
        self.nx = np.cos(angles)[:, None]
        self.tx = -np.sin(angles)[:, None]
        normal = self.vn[self.hit[1]]
        tangent = self.vt[self.hit[1]]
        self.reward = (2 - acc) * normal * self.nx + acc * (
            tangent * self.tx - np.sqrt(np.pi / 2) * thermal * self.nx
        )
        # Rows integrate a diffuse emission with the remaining fraction of the move.
        self.wall = np.zeros((len(normal), end.size))
        if acc:
            nodes, weights = np.polynomial.laguerre.laggauss(12)
            for q, prob in zip(nodes, weights):
                speed = thermal * np.sqrt(2 * q)
                dist = speed * end[hit] / normal
                i, b = interp(d, dist)
                for j, w in velocity(grid, scale, speed, 0, speed**2 + 2 * thermal**2):
                    for k, a in [(i, 1 - b), (i + 1, b)]:
                        self.wall[np.arange(len(i)), k * len(self.vn) + j] += prob * w * a
        self.hi = self.l[self.hit]
        self.hb = self.w[self.hit]
        self.hj = self.reflect[self.hit[1]]
        self.vi = np.arange(len(self.vn))

    def move(self, value, active):
        i, b = self.l, self.w
        free = (value[..., i, self.vi] * (1 - b) + value[..., i + 1, self.vi] * b) * self.free
        a = self.acc
        hit = self.reward * active
        if a < 1:
            hit = hit + (1 - a) * (
                value[..., self.hi, self.hj] * (1 - self.hb)
                + value[..., self.hi + 1, self.hj] * self.hb
            )
        if a:
            hit = hit + a * (value.reshape(-1, self.wall.shape[1]) @ self.wall.T).reshape(
                *value.shape[:-2], -1
            )
        free[..., self.hit[0], self.hit[1]] = hit
        return free

    def angle_weights(self, z):
        p = np.floor(z).astype(int)
        return [(p, 1 - (z - p)), (p + 1, z - p)]

    def sample(self, values, x, v):
        r = np.linalg.norm(x - 5, axis=1)
        n = (x - 5) / r[:, None]
        u = (v[:, :2] * n).sum(1)
        t = v[:, 1] * n[:, 0] - v[:, 0] * n[:, 1]
        i, b = interp(self.d, np.maximum(0, r - 3))
        s = len(self.angles)
        z = np.arctan2(n[:, 1], n[:, 0]) * s / (2 * np.pi) - 0.5
        weights = self.angle_weights(z)
        out = np.zeros((len(values), len(x)))
        for j, w in velocity(self.grid, self.scale, u, t, (v * v).sum(1)):
            for l, a in weights:
                out += w * a * (values[:, l % s, i, j] * (1 - b) + values[:, l % s, i + 1, j] * b)
        return out.T


def profile(
    meta,
    st,
    x,
    v,
    *,
    sectors=16,
    order=9,
    depth=6,
    points=48,
    group=10,
    curved=False,
    harmonic=True,
):
    if order < 2 or sectors < 1 or points < 2 or depth <= 0 or group < 1:
        raise ValueError("Invalid planar grid or time block")
    cfg = meta["config"]
    dt = meta["dt"]
    h = meta["scale"][0]
    acc = cfg["acc"]
    sig = meta["scale"][2]
    tw = np.sqrt(1.380649e-23 * cfg["t_wall"] / 6.63e-26) if acc else 0.0
    speed = sig * np.sqrt(5 / 3) * cfg["mach"]
    fnum = 888452430108572 * 0.5 / cfg["knudsen"]
    factor = fnum * 6.63e-26 / (dt * cfg["window"])
    angles = (np.arange(sectors) + 0.5) * 2 * np.pi / sectors
    maxspeed = speed + 5 * max(sig, tw)
    grid = maxspeed * np.linspace(0, 1, order) ** 1.7
    scale = np.hypot(speed, 2 * max(sig, tw))
    d = h * depth * np.linspace(0, 1, points) ** 1.7
    if curved:
        from pair_disk import Disk

        plane = Disk(grid, scale, d, dt, tw, acc, angles, h, harmonic=harmonic)
    else:
        plane = Plane(grid, scale, d, dt, tw, acc, angles, h)
    # Frozen wall patches. The collision-time density is averaged in short blocks.
    gas = []
    for start in range(0, len(meta["steps"]), group):
        end = min(start + group, len(meta["steps"]))
        a, b = np.searchsorted(st, [start, end])
        g = patch(x[a:b], v[a:b], fnum / (end - start), dt, speed, sectors)
        c = np.cos(angles)[:, None]
        s = np.sin(angles)[:, None]
        g[:, :, 0], g[:, :, 1] = g[:, :, 0] * c + g[:, :, 1] * s, -g[:, :, 0] * s + g[:, :, 1] * c
        # Mirror the expected drag symmetry.
        g = 0.5 * (g + g[::-1][:, [2, 3, 0, 1, 6, 7, 4, 5]] * np.array([1, -1, 1, 1]))
        gas.append(g)
    return plane, gas, factor


def projection(d, h, uniform=False):
    bins = np.floor(d / h).astype(int)
    if uniform:
        # Midpoint partitions of each slab, including its two end pieces.
        bins[-1] = int(np.ceil(np.nextafter(d[-1] / h, -np.inf))) - 1
    avg = (bins[:, None] == bins).astype(float)
    if uniform:
        for k in np.unique(bins):
            mask = bins == k
            nodes = d[mask]
            edges = np.r_[k * h, 0.5 * (nodes[1:] + nodes[:-1]), min((k + 1) * h, d[-1])]
            avg[:, mask] *= np.diff(edges)
    return avg / avg.sum(1, keepdims=True)


def solve(plane, gas, steps, window, keep, group=10, uniform=False):
    """Return pre-collision fields keyed by remaining moves, excluding this move."""
    # Three diagnostics: repeated tagged collisions, both at the tagged
    # distance, both with partner distance averaged over the normal cell.
    v = np.zeros((3, len(plane.angles), len(plane.d), len(plane.vn)))
    hist = {}
    avg = projection(plane.d, plane.cell_width, uniform)
    for s in reversed(range(steps)):
        if s == steps - 1 or (s + 1) % group == 0:
            a, b = matrices(plane.grid, plane.scale, gas[s // group])
            ident = np.eye(len(plane.vn))
            tag = ident + a / 4
            both = tag + b / 4
            mat = np.stack(
                [np.linalg.matrix_power(k, 4).swapaxes(-1, -2) for k in (tag, both, tag)]
            )
        if s < steps - 1:
            v = plane.move(v, s + 1 >= steps - window)
            # The slab projection P commutes with both velocity matrices.
            # On range(P) use both branches and on ker(P) use just the tag.
            correction = (avg @ v[2]) @ (mat[1] - mat[0])
            v = v @ mat
            v[2] += correction
        if s in keep:
            hist[steps - 1 - s] = v.copy()
    return hist


def replay(path, seed, stride, uniform=False, **kwargs):
    m = json.loads(path.with_suffix(".json").read_text())
    with np.load(path) as z:
        st, x, v = (z["node_" + k] for k in ("step", "x", "v"))
    plane, gas, factor = profile(m, st, x, v, **kwargs)
    del st, x, v
    steps = np.arange((seed * 7 + stride // 2) % stride, len(m["steps"]), stride)
    hist = solve(
        plane,
        gas,
        len(m["steps"]),
        m["config"]["window"],
        set(steps),
        kwargs.get("group", 10),
        uniform,
    )
    assert all(np.isfinite(v).all() for v in hist.values())

    def query(x, v, last):
        return factor * plane.sample(hist[last], x, v)

    return evaluate(path, stride, seed, query)


def run(gate, stride, limit, **kwargs):
    root = Path("scratch/fitlab/cache_slim" if "spec" in gate else "/mnt/c/fitlab_incoming")
    paths = sorted(root.glob(gate + "_s*.npz"))
    if not paths:
        raise FileNotFoundError(f"No dumps for {gate} under {root}")
    if kwargs and not os.getenv("PAIR_TAG"):
        raise ValueError("Set a distinct PAIR_TAG when changing the mesh")
    for seed, p in enumerate(paths[:limit]):
        dest = Path(f"/tmp/pairplane{os.getenv('PAIR_TAG', '')}_{gate}_{stride}_{seed}.npz")
        if not dest.exists() or os.getenv("PAIR_REFRESH") == "1":
            steps, g, y = replay(p, seed, stride, **kwargs)
            np.savez(
                dest, steps=steps, slope=g, values=y, options=json.dumps(kwargs, sort_keys=True)
            )
        with np.load(dest) as z:
            if "options" in z and json.loads(str(z["options"])) != kwargs:
                raise ValueError("Cached mesh differs. Change PAIR_TAG or set PAIR_REFRESH=1")
            a = z["slope"].sum(0)
            print(
                gate,
                seed,
                z["values"].mean(0).round(3),
                (a[:, 1:] - a[:, :1]).T.round(5),
                flush=True,
            )


if __name__ == "__main__":
    for gate in sys.argv[3:]:
        run(gate, int(sys.argv[1]), int(sys.argv[2]), **json.loads(os.getenv("PAIR_OPTIONS", "{}")))
