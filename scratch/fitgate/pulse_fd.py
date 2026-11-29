"""Wall pulses inside the capture (2026-11-28): WHEN does c10_spec's radius excess arise?

splitsw: with the state at the capture's start held fixed, the radius FD reads 0.534 +- 0.006
(L 300) / 0.514 +- 0.005 (L 1000) against the adjoint's 0.575-0.581 / 0.553-0.565 -- the
excess is inside the captured dynamics, and splitlin cleared the volume channel.  Here the
body is moved ONLY during the captured steps [a, b) (absolute step indices), at R +- h,
the collision volumes frozen at the nominal body's (``frozen``: V0, and V(R +- h) in the cells
empty at V0, which a smaller body opens) -- so the FD is the wall terms of the hits in [a, b)
alone:

    FD(a, b) = sum over hits in [a, b) of (tally + pathwise_x + pathwise_v + order + timing)

read against the adjoint's per-hit terms by hit step from the slimmed c10_spec dumps
(``--report``: hit_gx . hit_dx + hit_gv . hit_dv per hit, the tally per window hit
-m scale dv_out,x calibrated on the dump's pathwise_tally).  Particles the larger body covers
at a switch are pushed out along the normal (O(h) of them moved O(h)).  Pulses: the window
(2900-3100) and its halves, the 100 pre-window captured steps (2800-2900: no tally, the gas
response alone), and the whole capture (additivity).  Rows to ``pulse_<gate>_s<a>-<b>.jsonl``.

    PYTHONPATH=. python3 scratch/fitgate/pulse_fd.py --gate c10_spec --seeds 0 8
    python3 scratch/fitgate/pulse_fd.py --gate c10_spec --report
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "scratch/fitgate")
import variant_gate as V  # noqa: E402
import volume_gate as VG  # noqa: E402

from examples import ensemble_mesh as EM  # noqa: E402
from jax_dsmc.mesh import levelset as levelset_mod  # noqa: E402

jax.config.update("jax_enable_x64", True)
# (name, first step, end step) relative to the capture's start (c10_spec: 2800 of 3100)
PULSES = (
    ("window", 100, 300),
    ("window1", 100, 200),
    ("window2", 200, 300),
    ("pre", 0, 100),
    ("capture", 0, 300),
)


def objects(cfg, parameter, value, volume=None):
    """``(common, static, capacity)`` of the forward at ``value``, its collision volumes
    replaced by ``volume`` when given."""
    grid, mesh, sp, params, static, faces, res, wall, capacity = EM.build(
        cfg, parameter, value, cfg["steps"]
    )
    if volume is not None:
        if volume.shape != grid.volume.shape:
            raise ValueError("collision-cell layout changed with the control")
        grid = dataclasses.replace(grid, volume=volume)
    seen = EM._a_max_seen.get((static.N, tuple(grid.n)), 0)
    static = dataclasses.replace(static, A_max=max(static.A_max, seen))
    return [[grid, sp, params, None, faces, wall, res, mesh], static, capacity]


def pushed(state, body):
    """The particles inside ``body`` pushed out along the normal (two Newton steps on the
    level set); any still inside removed."""
    x = state.x
    for _ in range(2):
        phi, g = levelset_mod.value_and_grad(body, x)
        step = jnp.where(phi < 0.0, (1e-9 - phi) / jnp.sum(g * g, axis=-1), 0.0)
        x = x + step[:, None] * g
    inside = levelset_mod.inside(body, x)
    return dataclasses.replace(state, x=x, alive=state.alive & ~inside)


def segment(carry, obj, key, step0, steps):
    """``steps`` steps from absolute step ``step0``: ``(state, cstate)`` and the per-step
    momentum tallies on the body, ``f64[steps, D]``."""
    common, static, capacity = obj
    common = (*common[:3], key, *common[4:])
    state = pushed(carry[0], common[7].body)
    run = dataclasses.replace(static, n_steps=steps)
    (state, cstate), aux, run = EM._run_grown(state, carry[1], common, run, capacity, step0, False)
    EM._check(aux[1])
    obj[1] = dataclasses.replace(obj[1], A_max=run.A_max)
    dim = run.D
    return (state, cstate), np.asarray(aux[-1].momentum[:, 2 * dim :, 0].sum(axis=1))


def initial(cfg, parameter, p0, key, upto):
    """The nominal forward's ``(state, cstate)`` at absolute step ``upto``."""
    pre = {**cfg, "warmup": upto - 1, "steps": 1}
    return EM.forward(pre, parameter, p0, key, False)[-1]["final"]


def run_seed(cfg, parameter, p0, h, key, vols):
    start = cfg["warmup"]
    end = start + cfg["steps"]
    first = end - cfg["window"]
    nominal = objects(cfg, parameter, p0)
    moved = {s: objects(cfg, parameter, p0 + s * h, vols[s]) for s in (1, -1)}
    scale = float(nominal[0][2].fnum[0]) / (cfg["window"] * float(nominal[0][2].dt))
    # the nominal states at every pulse start, and the nominal tallies by step
    carry = initial(cfg, parameter, p0, key, start)
    states, base = {}, np.zeros(cfg["steps"])
    marks = sorted({a for _n, a, _b in PULSES} | {b for _n, _a, b in PULSES})
    for lo, hi in zip(marks[:-1], marks[1:], strict=True):
        states[lo] = carry
        carry, t = segment(carry, nominal, key, start + lo, hi - lo)
        base[lo:hi] = t
    row = {"objective": float(base[first - start :].sum() * scale)}
    for name, a, b in PULSES:
        js = {}
        for s in (1, -1):
            c, t_on = segment(states[a], moved[s], key, start + a, b - a)
            tally = np.concatenate((base[:a], t_on))
            if b < cfg["steps"]:
                _c, t_off = segment(c, nominal, key, start + b, cfg["steps"] - b)
                tally = np.concatenate((tally, t_off))
            js[s] = float(tally[first - start :].sum() * scale)
        row[f"fd_{name}"] = (js[1] - js[-1]) / (2 * h)
        row[f"j_{name}"] = [js[1], js[-1]]
    return row


def frozen_volumes(cfg, parameter, p0, h):
    v0 = jnp.asarray(EM.build(cfg, parameter, p0, 1)[0].volume)
    out = {}
    for s in (1, -1):
        vs = jnp.asarray(EM.build(cfg, parameter, p0 + s * h, 1)[0].volume)
        out[s] = jnp.where(v0 > 0.0, v0, vs)
    return out


def report(gate):
    sys.path.insert(0, "scratch/fitlab")
    import lab  # noqa: PLC0415

    rows = [json.loads(line) for p in sorted(VG.OUT_DIR.glob(f"pulse_{gate}_s*.jsonl"))
            for line in p.read_text().splitlines()]  # fmt: skip
    case = {"c10_spec": "spec", "c10_spec_m2": "spec"}[gate]
    control = "radius" if gate == "c10_spec" else "mode2"
    pred = {name: [] for name, _a, _b in PULSES}
    for _seed, path in lab.seed_files(lab.CASES[case]):
        meta = json.loads(path.with_suffix(".json").read_text())
        z = lab.load(path, ("hit_step", "hit_dx", "hit_dv", "hit_gx", "hit_gv"))
        prod = meta["variants"].index(lab.BASE_VARIANT)
        i = meta["controls"].index(control)
        n, window = len(meta["steps"]), meta["config"]["window"]
        step = z["hit_step"].astype(np.int64)
        g = (np.sum(z["hit_gx"][prod] * z["hit_dx"][i], axis=1)
             + np.sum(z["hit_gv"][prod] * z["hit_dv"][i], axis=1))  # fmt: skip
        # the tally per window hit, -m scale dv_out,x: calibrated on pathwise_tally
        in_window = step >= n - window
        raw = -z["hit_dv"][i][:, 0] * in_window
        tally_total = meta["production"][control]["terms"][lab.BASE_VARIANT]["pathwise_tally"]
        t = raw * tally_total / raw.sum()
        for name, a, b in PULSES:
            sel = (step >= a) & (step < b)
            pred[name].append(float(np.sum(g[sel] + t[sel])))
    print(f"{gate} {control}: {len(rows)} FD seeds, {len(pred['window'])} adjoint seeds "
          f"(wall terms tally + pathwise x + v of the hits in the pulse; order/timing ~0.003)")  # fmt: skip
    for name, a, b in PULSES:
        fd = np.array([r[f"fd_{name}"] for r in rows])
        ad = np.array(pred[name])
        se = np.hypot(fd.std(ddof=1) / len(fd) ** 0.5, ad.std(ddof=1) / len(ad) ** 0.5)
        print(f"  {name:8s} steps [{a:3d},{b:3d}): FD {fd.mean():+.4f} +- "
              f"{fd.std(ddof=1) / len(fd) ** 0.5:.4f}  adjoint {ad.mean():+.4f}  "
              f"excess {ad.mean() - fd.mean():+.4f} ({(ad.mean() - fd.mean()) / se:+.1f} se)")  # fmt: skip


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gate", required=True)
    ap.add_argument("--seeds", type=int, nargs=2, help="first, end (exclusive)")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report:
        return report(args.gate)
    cfg, parameter, fd_steps, seed_start, _rows = V.gate_config(args.gate)
    h = fd_steps[0]
    p0 = float(EM.nominal(cfg, parameter))
    vols = frozen_volumes(cfg, parameter, p0, h)
    out = VG.OUT_DIR / f"pulse_{args.gate}_s{args.seeds[0]}-{args.seeds[1]}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(line)["seed"] for line in out.read_text().splitlines()}
    for seed in range(*args.seeds):
        if seed in done:
            continue
        t0 = time.time()
        row = {"gate": args.gate, "parameter": parameter, "seed": seed, "h": h}
        row |= run_seed(cfg, parameter, p0, h, jax.random.key(seed_start + seed), vols)
        row["seconds"] = time.time() - t0
        print(json.dumps(row), flush=True)
        with out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
