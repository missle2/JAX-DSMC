"""Full-window measured two-particle transport, with and without strip exit values."""

import argparse
import ctypes
import json
import os
from pathlib import Path
import numpy as np
from return_markov import train
from return_window import evaluate


class Transport:
    def __init__(
        self, beta, dt, thermal, inner=0.40, outer=0.58, bin_width=10, steps=300, *, cell_width=0.5
    ):
        self.beta = np.ascontiguousarray(beta, dtype=float)
        if (
            not np.isfinite(cell_width)
            or cell_width <= 0
            or dt <= 0
            or thermal <= 0
            or bin_width <= 0
            or steps <= 0
            or self.beta.shape != ((steps + bin_width - 1) // bin_width, 308, 2)
            or not 0 <= inner < outer <= 0.58
        ):
            raise ValueError("Invalid history dimensions or strip")
        self.dt, self.thermal, self.inner, self.outer = dt, thermal, inner, outer
        self.cell_width = cell_width
        self.steps, self.bin = steps, bin_width
        self.op = ctypes.CDLL(
            os.environ.get("TRANSPORT_LIB", "/tmp/return_transport_v2.so")
        ).propagate_cells
        ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        self.op.argtypes = [ctypes.c_int] * 4 + [ctypes.c_double] * 5 + [ptr] * 4
        self.op.restype = None

    def __call__(self, x, v, last):
        if not 0 <= last < self.steps or x.shape != (len(v), 2) or v.shape != (len(x), 3):
            raise ValueError("Bad transport queries")
        result = np.empty((len(x), 3))
        self.op(
            len(x),
            self.steps - 1 - last,
            self.steps,
            self.bin,
            self.dt,
            self.thermal,
            self.cell_width,
            self.inner,
            self.outer,
            self.beta,
            np.ascontiguousarray(x, float),
            np.ascontiguousarray(v, float),
            result,
        )
        return result


def mirror_average(beta):
    """Project both fits onto drag symmetry under (y-5,vy) -> (5-y,-vy)."""
    angle = np.arange(11) >= 6  # sine modes
    velocity = np.isin(np.arange(7), [2, 5])  # vt and vn*vt
    keep = angle[:, None, None] == velocity[None, None, :]
    return beta * np.broadcast_to(keep, (11, 4, 7)).reshape(1, 308, 1)


def replay(gate, stride, inner, outer, refit, mirror=False):
    prefix = "retmirror" if mirror else "retfullv2"
    paths = sorted(Path("/mnt/c/fitlab_incoming").glob(gate + "_s*.npz"))
    if len(paths) < 2 or 300 % stride:
        raise ValueError("Need at least two histories and a stride dividing 300")
    m = json.loads(paths[0].with_suffix(".json").read_text())
    thermal = np.sqrt(1.380649e-23 * m["config"]["t_wall"] / 6.63e-26)
    print(gate, flush=True)
    results = []
    for fold in [0, 1]:
        cache = Path(f"/tmp/return_beta_{gate}_{fold}.npy")
        if refit or not cache.exists():
            np.save(cache, train(paths[1 - fold :: 2], thermal))
        beta = np.load(cache)
        model = Transport(
            mirror_average(beta) if mirror else beta,
            m["dt"],
            thermal,
            inner,
            outer,
            cell_width=m["scale"][0],
        )
        for seed in range(fold, len(paths), 2):
            s, g, y = evaluate(paths[seed], stride, seed, model)
            np.savez(
                f"/tmp/{prefix}{inner:g}_{outer:g}_{gate}_{stride}_{seed}.npz",
                steps=s,
                slope=g,
                values=y,
            )
            d = g.sum(0)
            results.append(d[:, 1:] - d[:, :1])
            print(seed, results[-1][:, 2].round(5), y.mean(0).round(2), flush=True)
    print(np.mean(results, 0), np.std(results, 0, ddof=1) / len(results) ** 0.5, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stride", type=int)
    p.add_argument("gates", nargs="+")
    p.add_argument("--inner", type=float, default=0.4)
    p.add_argument("--outer", type=float, default=0.58)
    p.add_argument("--refit", action="store_true")
    p.add_argument("--mirror", action="store_true")
    a = p.parse_args()
    for gate in a.gates:
        replay(gate, a.stride, a.inner, a.outer, a.refit, a.mirror)
