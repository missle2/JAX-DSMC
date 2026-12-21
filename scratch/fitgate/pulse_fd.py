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

Result (32 / 16 seeds): the pulses that start at the capture's start and end at its end
close (capture: radius FD 0.644 +- 0.006 vs 0.654, cos 2 theta -0.831 vs -0.834); the rest
carry an edge term +-X(t) per mid-capture switch (the shell of gas the body frees or leaves
empty, X ~ 0 before the window, ~0.18 / 0.11 inside it), consistent across all five pulses.
But splitsw - capture (paired) puts the volume channel at -0.110 +- 0.009 against the
adjoint's -0.077, one-sided (+h -0.005, -h +0.017): the frozen V0 in cut cells with h r ~ 1-4
is far from linear, so the h = 0.1 split is not a derivative.

``--volume`` (volh): that split as h -> 0.  From the same capture-start state, the body at
R +- h with the forward's volumes V(R +- h) against the frozen ones -- the same wall, so the
paired difference d(+-h) perturbs only the cut cells' collision rates and stays low-noise --
at h 0.1, 0.05, 0.025, and at 0.1 with only the big cells (V0 >= F / 2) real.  The volume
channel (d+ - d-) / 2h against the adjoint's sum_c wv_c (V+ - V-) / (2 h V0) on the same
cells.  Rows to ``volh_<gate>_s<a>-<b>.jsonl``.  ``--fine`` (volh2, 2026-11-29): h 0.05 / 0.025
(and the big cells at 0.05) only, on 512 more seeds -- with the shift route measured (over
0.022), the velocity route closed and the switched FD flat in h (0.534 / 0.536 / 0.529 at h
0.1 / 0.05 / 0.025), the radius's last ~0.025 is the volume channel (true ~ -0.10) or the
hit-slip; volh's -0.081 +- 0.014 cannot tell.  Rows to ``volh2_<gate>_s<a>-<b>.jsonl``; the
report pools both.

volh result (32 / 16 seeds): the radius volume channel -0.110 +- 0.009 (h 0.1), -0.081 +- 0.014
(0.05), -0.065 +- 0.034 (0.025) against -0.077 -- the h 0.1 excess is the small cells' curvature
(d- 3x linear), the adjoint's volume term is right; the frozen wall-only FD falls with h (0.644,
0.625, 0.593) towards ~0.61, below the adjoint's wall terms 0.654: the excess is the wall's.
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


def segment(carry, obj, key, step0, steps, *, remap=None):
    """``steps`` steps from absolute step ``step0``: ``(state, cstate)`` and the per-step
    momentum tallies on the body, ``f64[steps, D]``."""
    common, static, capacity = obj
    common = (*common[:3], key, *common[4:])
    state = (pushed if remap is None else remap)(carry[0], common[7].body)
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


# (h, cells with the forward's volumes; the rest frozen)
VOL_RUNS = ((0.1, "all"), (0.05, "all"), (0.025, "all"), (0.1, "big"))
# volh2 (--fine): the volume channel at h 0.05 / 0.025 on 512 more seeds, the big cells at 0.05
FINE_RUNS = ((0.05, "all"), (0.025, "all"), (0.05, "big"))
ALL_RUNS = (*VOL_RUNS, (0.05, "big"))


def capture_objective(state0, obj, key, cfg, scale):
    """The windowed objective of the whole capture from ``state0`` (its start)."""
    _c, t = segment(state0, obj, key, cfg["warmup"], cfg["steps"])
    return float(t[cfg["steps"] - cfg["window"] :].sum() * scale)


def volume_sets(cfg, parameter, p0, runs=VOL_RUNS):
    """``{(h, kind, s): volume}``: ``kind`` "frozen", "all" or "big"."""
    v0 = jnp.asarray(EM.build(cfg, parameter, p0, 1)[0].volume)
    big = v0 >= 0.5 * v0.max()
    out = {}
    for h in sorted({h for h, _k in runs}):
        for s in (1, -1):
            vs = jnp.asarray(EM.build(cfg, parameter, p0 + s * h, 1)[0].volume)
            frozen = jnp.where(v0 > 0.0, v0, vs)
            out[h, "frozen", s] = frozen
            out[h, "all", s] = vs
            out[h, "big", s] = jnp.where(big, vs, frozen)
    return out


def run_volume_seed(cfg, parameter, p0, key, vols, runs=VOL_RUNS):
    nominal = objects(cfg, parameter, p0)
    scale = float(nominal[0][2].fnum[0]) / (cfg["window"] * float(nominal[0][2].dt))
    state0 = initial(cfg, parameter, p0, key, cfg["warmup"])
    row = {"objective": capture_objective(state0, nominal, key, cfg, scale)}
    js = {}
    for h, kind in (*((h, "frozen") for h in sorted({h for h, _k in runs})), *runs):
        for s in (1, -1):
            obj = objects(cfg, parameter, p0 + s * h, vols[h, kind, s])
            js[h, kind, s] = capture_objective(state0, obj, key, cfg, scale)
        row[f"j_{kind}_{h}"] = [js[h, kind, 1], js[h, kind, -1]]
        row[f"fd_{kind}_{h}"] = (js[h, kind, 1] - js[h, kind, -1]) / (2 * h)
    for h, kind in runs:
        d = [js[h, kind, s] - js[h, "frozen", s] for s in (1, -1)]
        row[f"d_{kind}_{h}"] = d
        row[f"vch_{kind}_{h}"] = (d[0] - d[1]) / (2 * h)
    return row


def report_volume(gate):
    paths = sorted(VG.OUT_DIR.glob(f"volh_{gate}_s*.jsonl"))
    paths += sorted(VG.OUT_DIR.glob(f"volh2_{gate}_s*.jsonl"))
    rows = [json.loads(line) for p in paths for line in p.read_text().splitlines()]
    cfg, parameter, _f, _s, _r = V.gate_config(gate)
    p0 = float(EM.nominal(cfg, parameter))
    vols = volume_sets(cfg, parameter, p0, ALL_RUNS)
    v0 = np.asarray(EM.build(cfg, parameter, p0, 1)[0].volume)
    wv = np.mean([np.load(p)["wv"] for p in
                  VG.OUT_DIR.glob("ratemap_c10_spec_near1-near2_s*.npz")], axis=0)  # fmt: skip
    safe = np.where(v0 > 0.0, v0, 1.0)
    print(f"{gate} {parameter}: {len(rows)} seeds; volume channel (d+ - d-) / 2h vs adjoint")
    for h, kind in ALL_RUNS:
        sub = [r for r in rows if f"vch_{kind}_{h}" in r]
        if len(sub) < 2:
            continue
        dv = (np.asarray(vols[h, kind, 1]) - np.asarray(vols[h, kind, -1])) / (2 * h)
        ad = float(np.sum(np.where(v0 > 0.0, wv * dv / safe, 0.0)))
        x = np.array([r[f"vch_{kind}_{h}"] for r in sub])
        d = np.array([r[f"d_{kind}_{h}"] for r in sub])
        se = x.std(ddof=1) / len(x) ** 0.5
        print(f"  h {h:5.3f} {kind:4s} ({len(x)} seeds): FD {x.mean():+.4f} +- {se:.4f}  adjoint {ad:+.4f}  "
              f"(d+ {d[:, 0].mean():+.5f}, d- {d[:, 1].mean():+.5f}; linear "
              f"{h * ad:+.5f} / {-h * ad:+.5f})")  # fmt: skip
    for h in sorted({h for h, _k in ALL_RUNS}):
        for kind in ("frozen", "all"):
            x = np.array([r[f"fd_{kind}_{h}"] for r in rows if f"fd_{kind}_{h}" in r])
            print(f"  total FD h {h:5.3f} {kind:6s}: {x.mean():+.4f} +- "
                  f"{x.std(ddof=1) / len(x) ** 0.5:.4f}")  # fmt: skip


# volo (2026-11-30): the volume route alone, cleanly -- the body nominal, the collision volumes
# the forward's own V(R +- h) (cells empty at R stay empty; cells a larger body empties, the
# tangent slivers with no collisions, keep V(R): no particles in a zero volume), from the
# capture's start (the adjoint's horizon).  tangent_audit put the per-step tangent of a wall move
# exactly at the routes', so T = sum of the route derivatives and one measured route is off by
# ~0.03 with the adjoint; splitlin's volume (-0.070 +- 0.010, 32 seeds) was the unswitched forward
# and the linearised 1 / V on the adjoint's own pattern, volh's the frozen-wall hybrid.
VOLO_H = (0.05, 0.025)


def volonly_sets(cfg, parameter, p0):
    """``{(h, s): volume}``: V(R + s h) on the cells open at R (a zero kept at V(R))."""
    v0 = jnp.asarray(EM.build(cfg, parameter, p0, 1)[0].volume)
    out = {}
    for h in VOLO_H:
        for s in (1, -1):
            vs = jnp.asarray(EM.build(cfg, parameter, p0 + s * h, 1)[0].volume)
            out[h, s] = jnp.where(v0 > 0.0, jnp.where(vs > 0.0, vs, v0), 0.0)
    return out


def run_volonly_seed(cfg, parameter, p0, key, vols):
    nominal = objects(cfg, parameter, p0)
    scale = float(nominal[0][2].fnum[0]) / (cfg["window"] * float(nominal[0][2].dt))
    state0 = initial(cfg, parameter, p0, key, cfg["warmup"])
    row = {}
    for h in VOLO_H:
        js = [capture_objective(state0, objects(cfg, parameter, p0, vols[h, s]), key, cfg, scale)
              for s in (1, -1)]  # fmt: skip
        row[f"j_volo_{h}"] = js
        row[f"fd_volo_{h}"] = (js[0] - js[1]) / (2 * h)
    return row


def report_volonly(gate):
    rows = [json.loads(line) for p in sorted(VG.OUT_DIR.glob(f"volo_{gate}_s*.jsonl"))
            for line in p.read_text().splitlines()]  # fmt: skip
    cfg, parameter, _f, _s, _r = V.gate_config(gate)
    p0 = float(EM.nominal(cfg, parameter))
    vols = volonly_sets(cfg, parameter, p0)
    v0 = np.asarray(EM.build(cfg, parameter, p0, 1)[0].volume)
    wv = np.mean([np.load(p)["wv"] for p in
                  VG.OUT_DIR.glob("ratemap_c10_spec_near1-near2_s*.npz")], axis=0)  # fmt: skip
    safe = np.where(v0 > 0.0, v0, 1.0)
    print(f"{gate} {parameter}: {len(rows)} seeds; the volume route alone (body nominal) vs the "
          f"adjoint's sum wv dV / V0 on the same pattern (production's smoothed: -0.0755)")  # fmt: skip
    for h in VOLO_H:
        x = np.array([r[f"fd_volo_{h}"] for r in rows if f"fd_volo_{h}" in r])
        if len(x) < 2:
            continue
        dv = (np.asarray(vols[h, 1]) - np.asarray(vols[h, -1])) / (2 * h)
        ad = float(np.sum(np.where(v0 > 0.0, wv * dv / safe, 0.0)))
        print(
            f"  h {h:5.3f} ({len(x)} seeds): FD {x.mean():+.4f} +- "
            f"{x.std(ddof=1) / len(x) ** 0.5:.4f} (sd {x.std(ddof=1):.3f})  adjoint {ad:+.4f}"
        )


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
    ap.add_argument("--volume", action="store_true", help="the volh gate")
    ap.add_argument("--fine", action="store_true", help="volh2: h 0.05 / 0.025 only")
    ap.add_argument("--volonly", action="store_true", help="volo: the volume route alone")
    args = ap.parse_args()
    if args.report and args.volonly:
        return report_volonly(args.gate)
    if args.report:
        return report_volume(args.gate) if args.volume else report(args.gate)
    cfg, parameter, fd_steps, seed_start, _rows = V.gate_config(args.gate)
    h = fd_steps[0]
    p0 = float(EM.nominal(cfg, parameter))
    if args.volonly:
        vols = volonly_sets(cfg, parameter, p0)
    elif args.volume:
        runs = FINE_RUNS if args.fine else VOL_RUNS
        vols = volume_sets(cfg, parameter, p0, runs)
    else:
        vols = frozen_volumes(cfg, parameter, p0, h)
    prefix = ("volh2" if args.fine else "volh") if args.volume else "pulse"
    prefix = "volo" if args.volonly else prefix
    out = VG.OUT_DIR / f"{prefix}_{args.gate}_s{args.seeds[0]}-{args.seeds[1]}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(line)["seed"] for line in out.read_text().splitlines()}
    for seed in range(*args.seeds):
        if seed in done:
            continue
        t0 = time.time()
        row = {"gate": args.gate, "parameter": parameter, "seed": seed, "h": h}
        key = jax.random.key(seed_start + seed)
        if args.volonly:
            row |= run_volonly_seed(cfg, parameter, p0, key, vols)
        elif args.volume:
            row |= run_volume_seed(cfg, parameter, p0, key, vols, runs)
        else:
            row |= run_seed(cfg, parameter, p0, h, key, vols)
        row["seconds"] = time.time() - t0
        print(json.dumps(row), flush=True)
        with out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
