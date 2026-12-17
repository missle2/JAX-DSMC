"""Out-of-sample and single-scatter tests on full cut cells of saved specular snapshots."""

import argparse
import json
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from circle_reference import build
from jax_dsmc import ensemble_device as dev, ensemble_backward as host
from jax_dsmc.collide import vss
from jax_dsmc.species_data import ARGON as gas

jax.config.update("jax_enable_x64", True)
MODES = ("base", "project", "flight", "damped", "combined")
CASES = ("c25_spec_m2", "c10_spec", "c10_spec_M3_kn02", "c03_spec_m2")
BASIS = host.CELL_BASIS
TEMP = 238.49840532777446
SCALE = jnp.array([0.5, 0.5, TEMP, TEMP, TEMP])
SP = vss.species_params(
    jnp.array([gas.mass]), *[jnp.array([[a]]) for a in (gas.diam, gas.omega, gas.tref, gas.alpha)]
)


@jax.jit
def evaluate(x, v, y, live, train, partner, angles, refs):
    nc, w = live.shape
    c = jnp.repeat(jnp.arange(nc), w)
    ids = jnp.arange(nc * w).reshape(nc, w)
    rank = jnp.tile(jnp.arange(w), nc)
    n = x - 5.0
    n = jnp.pad(n / jnp.linalg.norm(n, axis=-1, keepdims=True), ((0, 0), (0, 0), (0, 1)))
    split = dev._split_context(n.reshape(-1, 3), ids, live, BASIS)
    pos = x.reshape(-1, 2)
    vel = v.reshape(-1, 3)
    j = partner.ravel()
    u, b = vss.scatter(vel, vel[j], 0, 0, SP, *angles.T)
    # One virtual collision followed by collision-free flight. The known
    # pair reward difference is dE[J]/dp for a Bernoulli scatter probability p.
    truth = refs[2].flight
    exact = truth(pos, vel)[:, 0]
    d = truth(pos, u)[:, 0] + truth(pos[j], b)[:, 0] - exact - exact[j]

    def predict(ref):
        # Two scalar datasets in the columns. Give both the drag reference,
        # not the timing derivative, for this diagnostic.
        target = jnp.stack([y, exact.reshape(nc, w)], -1)
        if ref is not None:
            if ref.flight is not None:
                direct = ref.flight(x, v)[..., :1]
            else:
                direct = 0.0
            residual = target - direct
            proj = ref._replace(flight=None) if ref.project is not None else None
        else:
            residual = target
            proj = None
        field = dev._field((x, v, train, residual), SCALE, BASIS, None, split, reference=proj)

        def query(qx, qv):
            f = dev._query(field, c, qx, qv, n.reshape(-1, 3), SCALE, 0, BASIS, 256, (ids, rank))
            if ref is not None and ref.flight is not None:
                f += ref.flight(qx, qv)[..., :1]
            return f

        node = query(pos, vel)
        four = query(pos, u) + query(pos[j], b) - node - node[j]
        return jnp.stack([node[:, 0] - y.ravel(), four[:, 1] - d, four[:, 0]], axis=-1)

    return jnp.stack([predict(r) for r in refs], axis=1), d


def run(path, case, seed):
    cfg = json.loads(Path(f"scratch/fitlab/cache_slim/{case}_s{seed}.json").read_text())["config"]
    fnum = (
        0.001
        * cfg["fnum_scale"]
        / (
            np.sqrt(2)
            * np.pi
            * gas.diam**2
            * (273.15 / gas.tref) ** (0.5 - gas.omega)
            * cfg["knudsen"]
            * 6
        )
    )
    refs = [build(cfg, m, cfg["dt"], fnum) for m in MODES]
    with np.load(path / f"{case}_s{seed}.npz") as data:
        time, x, v, y = [data[key] for key in ("k", "x", "v", "y")]
    ij = np.floor(2 * x)
    keep = (np.linalg.norm(abs(ij + 0.5) + 0.5, axis=1) <= 6.6) & (
        np.linalg.norm(np.maximum(abs(ij + 0.5) - 0.5, 0.0), axis=1) < 6
    )
    rng = np.random.default_rng(238 + seed)
    errs = []
    pairs = []
    true = []
    inbound = []
    off = []
    for k in np.unique(time):
        mask = keep & (time == k)
        _, cell = np.unique(ij[mask], axis=0, return_inverse=True)
        counts = np.bincount(cell, minlength=32)
        assert len(counts) == 32 and counts.max() <= 128
        live = np.arange(128)[None, :] < counts[:, None]
        idx = np.zeros(live.shape, int)
        idx[live] = np.flatnonzero(mask)[np.argsort(cell, kind="stable")]
        train = live & (rng.random(live.shape) > 0.2)
        train[:, 0] = live[:, 0]
        held = live & ~train & (train.sum(1)[:, None] >= 2)
        partner = (
            np.arange(128)[None, :]
            + rng.integers(1, np.maximum(counts[:, None], 2), size=live.shape)
        ) % np.maximum(counts[:, None], 1) + 128 * np.arange(32)[:, None]
        pred, d = evaluate(
            x[idx] + 5,
            v[idx] * TEMP,
            y[idx],
            live,
            train,
            partner,
            rng.random((live.size, 2)),
            jax.tree.map(lambda a: a[int(k)], refs),
        )
        ok = (live & (train.sum(1)[:, None] >= 2)).ravel()
        errs.append(np.asarray(pred)[held.ravel(), :, 0])
        vin = v[idx[held]]
        xn = x[idx[held]]
        inbound.append((vin[:, :2] * xn).sum(1) < 0)
        off.append(abs(np.linalg.norm(vin, axis=1) - cfg["mach"] * np.sqrt(5 / 3)) > 3.0)
        pairs.append(np.asarray(pred)[ok, :, 1:])
        true.append(np.asarray(d)[ok])
    err = np.concatenate(errs)
    inc = np.concatenate(inbound)
    far = np.concatenate(off)
    pair = np.concatenate(pairs)

    def rms(t):
        return np.sqrt(np.mean(t * t, axis=0))

    return dict(
        case=case,
        seed=seed,
        n=len(err),
        off=int(far.sum()),
        rmse=rms(err),
        incoming=rms(err[inc]),
        scattered=rms(err[far]),
        p99=np.quantile(abs(err), 0.99, axis=0),
        ballistic=rms(pair[:, :, 0]) / rms(np.concatenate(true)),
        tail=np.quantile(abs(pair[:, :, 1]), 0.999, axis=0),
        peak=abs(pair[:, :, 1]).max(0),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    for case in CASES:
        for seed in range(8):
            row = run(args.directory, case, seed)
            print(json.dumps(row, default=lambda x: x.tolist(), allow_nan=False), flush=True)
