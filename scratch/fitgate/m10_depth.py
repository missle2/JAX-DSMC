"""Three successive VSS brackets. Compare zero, one and two fitted continuations."""

import argparse
from pathlib import Path
import jax
import jax.numpy as j
import numpy as np
from jax_dsmc import cell_fit
from m10_tree import BASIS, DT, bracket, flight, frame, mapped, outer_queries, reduce, run


def tree(x, v, valid, scale, hv, dv, outer, inner, middle, basis=BASIS):
    n, _ = frame(x)
    normal, complex_ = cell_fit.cell_normals(n, valid, 0.9)
    keep = valid & ~mapped(x, v)[2]
    C = len(x)

    def fit(y):
        return cell_fit.fit_split(x, v, keep, y, n, normal, complex_, scale, basis)

    def evaluate(field, qx, qv):
        ids = j.repeat(j.arange(C), qx.shape[1])
        return cell_fit.evaluate(
            field,
            ids,
            qx.reshape(-1, 2),
            qv.reshape(-1, 3),
            scale,
            basis,
            q_normal=frame(qx)[0].reshape(-1, 3),
        ).reshape(C, qx.shape[1], -1)

    def flatten(xx, vv):
        mx, mv, _ = mapped(xx, vv)
        return mx.reshape(C, -1, 2), mv.reshape(C, -1, 3)

    def last(x0, v0):
        xx, vv, q = bracket(x0 + DT * v0[..., :2], v0, *inner)
        return reduce(flight(xx, vv)[..., None], q)

    last_fit = fit(last(x, v))

    def second(x0, v0, also_fit):
        xx, vv, q = bracket(x0 + DT * v0[..., :2], v0, *middle)
        qx, qv = flatten(xx, vv)
        values = last(qx, qv)
        if also_fit:
            values = j.concatenate([values, evaluate(last_fit, qx, qv)], -1)
        return reduce(values.reshape(*q.shape, 4, -1), q)

    both = fit(second(x, v, True))
    xx, vv, q = outer_queries(x, hv, dv, outer)
    qx, qv = flatten(xx, vv)
    out = j.concatenate(
        [last(qx, qv), evaluate(last_fit, qx, qv), second(qx, qv, False), evaluate(both, qx, qv)],
        -1,
    )
    return reduce(out.reshape(*q.shape, 4, 5), q), keep.sum(1)


compiled = jax.jit(tree, static_argnames=("basis",))


def report(data):
    for name, val in [
        ("level", data[:, :, 0]),
        ("large", (data[:, :, 1] - data[:, :, 2]) / 0.025),
        ("small", (data[:, :, 3] - data[:, :, 4]) / 0.0125),
    ]:
        z = val.mean(1)
        y = np.column_stack([z, z[:, 3] - z[:, 2], z[:, 4] - z[:, 3], z[:, 4] - z[:, 2]])
        print(
            name,
            "2-exact 2-fit 3-exact 3-final-fit 3-both final-error propagated-error total-error",
        )
        print("mean", y.mean(0), "se", y.std(0, ddof=1) / len(y) ** 0.5, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--count", type=int, default=512)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("/tmp/m10depth.npy"))
    args = p.parse_args()
    results = []
    for seed in range(args.seeds):
        results.append(
            run(seed, args.count, args.batch, 8, 6, BASIS, 0, operator=compiled, middle=6)
        )
        np.save(args.out, np.array(results))
        if seed:
            report(np.array(results))
