"""Paired wf_band and full-window corrected disk adjoints on independent seeds."""

import argparse
import gzip
import json
from pathlib import Path
from unittest.mock import patch
import jax
import numpy as np
from jax_dsmc import shape
from return_transport import Transport, mirror_average

GATES = ("c10_diff_kn10_m2", "c10_hot_m2", "c25_diff_m2")
PILOT = Path(__file__).with_name("nose_pilot.json.gz")


def choose_source(gate):
    """Select resolution from the mean source changes within a cell at 1,4,8 steps."""
    samples = np.load(f"/tmp/nose_flights_{gate}.npy")
    means = samples[:, ::2, 4:].mean(0)
    # Relative to the same measured RMS for both candidates. Unit-independent.
    rms = np.sqrt(np.mean(means[:, 0] ** 2))
    loss = np.mean((means[:, 1:] - means[:, :1]) ** 2, axis=0)
    if rms > 0:
        loss /= rms**2
    print(gate, "normalized within-cell RMSE (original, restricted)", np.sqrt(loss))
    return ("return", "nose")[int(np.argmin(loss))]


def pack():
    data = {}
    for gate in GATES:
        source = choose_source(gate)
        folds = [np.load(f"/tmp/{source}_beta_{gate}_{j}.npy") for j in (0, 1)]
        data[gate] = dict(source=source, beta=mirror_average(np.mean(folds, axis=0)).tolist())
    PILOT.write_bytes(
        gzip.compress(json.dumps(data, separators=(",", ":"), allow_nan=False).encode(), mtime=0)
    )


def pilot(gate, cfg):
    assert cfg["steps"] == 300 and cfg["window"] == 200 and cfg["acc"] == 1
    if cfg["grid_scale"] != 1:
        raise ValueError("Refit the archived pilot on the new collision grid first")
    item = json.loads(gzip.decompress(PILOT.read_bytes()))[gate]
    beta = np.array(item["beta"])
    if item["source"] == "nose":
        assert np.all(beta[:, np.arange(308) // 7 % 4 == 3, 1] == 0)
    return Transport(beta, cfg["dt"], np.sqrt(1.380649e-23 * cfg["t_wall"] / 6.63e-26))


def reference(model, step, x, v, alive, queries):
    # Evaluate only the wall stencil. A hit is within one flight of radius 3.
    x, v, alive, queries = map(np.asarray, (x, v, alive, queries))
    last = 299 - int(step)
    keep = alive & (np.sum((x - 5) * v[:, :2], axis=1) > 0)
    q = queries[(queries >= 0) & (queries < len(x))]
    q = q[alive[q]]
    value = np.zeros(len(x))
    grad = np.zeros_like(x, dtype=float)
    if len(q) and last:
        radius = np.linalg.norm(x[q] - 5, axis=1).max() + np.sqrt(2)
        keep &= np.linalg.norm(x - 5, axis=1) <= radius
        value[keep] = model(x[keep], v[keep], last)[:, 2]
        for axis, h in enumerate(1e-5 * np.eye(2)):
            grad[q, axis] = (
                model(x[q] + h, v[q], last)[:, 2] - model(x[q] - h, v[q], last)[:, 2]
            ) / 2e-5
    return value, grad


def corrected(model, evaluate=reference):
    def fit(ahead, x, v, alive, lam, *args, queries, **settings):
        def callback(*inputs):
            return evaluate(model, *inputs)

        val, grad = jax.pure_callback(
            callback,
            (
                jax.ShapeDtypeStruct(lam.shape, np.float64),
                jax.ShapeDtypeStruct(x.shape, np.float64),
            ),
            ahead.step,
            x,
            v,
            alive,
            queries,
        )
        gx, gv, lost = shape.frame_gradients(x, v, alive, lam, *args, queries=queries, **settings)
        ref, _, lost_ref = shape.frame_gradients(
            x, v, alive, val, *args, queries=queries, **settings
        )
        return gx - ref + grad, gv, jax.numpy.maximum(lost, lost_ref)

    return fit


def check_callback(model):
    """Exercise the real host callback on the default compute backend before DSMC."""
    x = np.array([[1.99, 5.]])
    v = np.array([[-500., 0., 0.]])
    inputs = (np.int32(298), x, v, np.array([True]), np.array([0], dtype=np.int32))
    expected = reference(model, *inputs)

    @jax.jit
    def probe(*args):
        return jax.pure_callback(
            lambda *values: reference(model, *values),
            tuple(jax.ShapeDtypeStruct(a.shape, a.dtype) for a in expected),
            *args,
        )

    for actual, target in zip(probe(*inputs), expected):
        np.testing.assert_allclose(actual, target, rtol=1e-12, atol=1e-14)
    print("Transport callback passed on", jax.default_backend(), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("gate", choices=GATES, nargs="?")
    p.add_argument("--pack", action="store_true")
    p.add_argument("--seeds", type=int, nargs=2)
    p.add_argument("--out", type=Path, default=Path("examples/mesh/results/fitgate/nose_window"))
    args = p.parse_args()
    if args.pack:
        pack()
        return
    if not args.gate or not args.seeds or not 8 <= args.seeds[0] < args.seeds[1]:
        p.error("Specify a gate and --seeds START STOP outside pilot seeds 0..7")
    import disk_gate

    args.fnum, args.smoke, args.pooled = 2.0, False, False
    model = pilot(args.gate, disk_gate.gates.reference_config(args.gate)[0])
    check_callback(model)
    # Reuse the separate flight fit slot only in this isolated runner. Keep
    # the realised silhouette, trace_arrival and velocity fit unchanged.
    variant = (*shape.WALL_VARIANTS["wf_band"][:8], True, True)
    with (
        patch.dict(shape.WALL_VARIANTS, {"wf_return": variant}),
        patch.object(shape, "flight_frame_gradients", corrected(model)),
    ):
        disk_gate.run(args, names=("wf_band", "wf_return"))
    for seed in range(*args.seeds):
        path = args.out / "f2" / f"{args.gate}_{seed}.json"
        row = json.loads(path.read_text())
        for control in row["controls"].values():
            base, new = (control["terms"][k] for k in ("wf_band", "wf_return"))
            for term in disk_gate.PARTS:
                if term != "pathwise_x":
                    np.testing.assert_allclose(
                        new[term], base[term], rtol=1e-9, atol=1e-13, err_msg=term
                    )


if __name__ == "__main__":
    main()
