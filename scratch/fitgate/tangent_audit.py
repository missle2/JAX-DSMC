"""The tangent audit (2026-11-30): does a wall move do to the forward exactly what the routes say?

Every route FD agrees with its adjoint term (tally, shift, velocity, order, volume) and the
adjoint equals the route sum, yet the total FD is 0.024 lower: A - T = sum_r (A_r - F_r) - M,
so M = T - sum_r F_r ~ -0.03 is a property of the FORWARD -- what a wall move does that the
route perturbations do not reproduce.  The routes and the adjoint share one tangent model of a
wall move delta: every reflected particle ends 2 delta n further out (shift), its v_out turned
by delta omega of the circle (velocity; the flight after the hit with it), hits slip across
step boundaries (order), the volumes V(R +- delta).  Here that model against the forward
itself, one step at a time, deterministically: from the nominal state at step k (the
capture's start + k), one step at R and at R +- delta (the forward's own level-set body and
volumes, the same keys), the collisions held off (the move is the geometry's only per-particle
channel; the collisions see it through the positions and volumes), slot by slot:

* regular hitters (met the body in all three runs): the forward's d x / dR, d v / dR (central)
  against the route composite (2 n_end + (dt - t_hit) omega z x v_out, omega z x v_out) and the
  exact circle's reflection at R +- delta;
* slips (met it in some runs only): count and impulse -- the order route's;
* covered (inside the R + delta body at the step's start: pushed out, the switched FD's rule);
* everyone else: must be bitwise unchanged -- any change is a mechanism no route has;
* the body's x tally d T / dR against the regular hitters' -m sum dv_x + slips.

    bash ../run_locked.sh gpu env PYTHONPATH=. python3 scratch/fitgate/tangent_audit.py \\
        [--seed 0] [--steps 8] [--delta 1e-3 1e-4]
"""

import argparse
import dataclasses
import pickle
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "scratch/fitgate")
import pulse_fd as P  # noqa: E402
import variant_gate as V  # noqa: E402

from examples import ensemble_mesh as EM  # noqa: E402
from pathlib import Path  # noqa: E402

from jax_dsmc import grid as grid_mod  # noqa: E402
from jax_dsmc import simulate  # noqa: E402
from jax_dsmc.mesh import levelset as levelset_mod  # noqa: E402

jax.config.update("jax_enable_x64", True)
CENTRE = np.array([5.0, 5.0])
RADIUS = 3.0
_COLLIDE = simulate.collide


def frozen_collide(state, table, cstate, grid, sp, params, static, cell_temp, step, base_key,
                   **kw):  # fmt: skip
    """``collide`` run (its diagnostics, its record) with every velocity given back."""
    out = _COLLIDE(state, table, cstate, grid, sp, params, static, cell_temp, step, base_key,
                   **kw)  # fmt: skip
    return (dataclasses.replace(out[0], v=state.v), *out[1:])


def one_step(carry, obj, key, step0):
    """``(carry, x, v, alive, body x tally)`` after one step from absolute step ``step0``."""
    (state, cstate), tally = P.segment(carry, obj, key, step0, 1)
    return ((state, cstate), np.asarray(state.x), np.asarray(state.v), np.asarray(state.alive),
            float(tally[0]))  # fmt: skip


def near_body(x0, v0, dt, margin):
    """The particles whose straight flight this step passes within ``margin`` of the circle."""
    p0 = x0 - CENTRE
    d = v0[:, :2]
    t = np.clip(-np.sum(p0 * d, axis=1) / np.maximum(np.sum(d * d, axis=1), 1e-300), 0.0, dt)
    return np.linalg.norm(p0 + t[:, None] * d, axis=1) <= RADIUS + margin


def circle_reflection(x0, v0, radius, dt):
    """Exact specular flight on the circle of ``radius``: ``(x_end, v_end, hit, t_hit, n)``."""
    p0 = x0 - CENTRE
    d = v0[:, :2]
    a = np.sum(d * d, axis=1)
    b = 2.0 * np.sum(p0 * d, axis=1)
    c = np.sum(p0 * p0, axis=1) - radius**2
    disc = b * b - 4.0 * a * c
    ok = (disc > 0.0) & (a > 0.0) & (c > 0.0)
    t = (-b - np.sqrt(np.where(ok, disc, 0.0))) / (2.0 * np.where(ok, a, 1.0))
    hit = ok & (t >= 0.0) & (t < dt)
    t = np.where(hit, t, dt)
    p_h = p0 + t[:, None] * d
    n = p_h / np.maximum(np.linalg.norm(p_h, axis=1, keepdims=True), 1e-300)
    vn = np.sum(d * n, axis=1)
    v_out = v0.copy()
    v_out[:, :2] = np.where(hit[:, None], d - 2.0 * vn[:, None] * n, d)
    x_end = CENTRE + p_h + (dt - t)[:, None] * v_out[:, :2]
    return x_end, v_out, hit, t, n


def composite(x0, v0, x_nom, v_nom, body, dt):
    """The routes' d x / dR, d v / dR of a regular hitter: the shift 2 n at its end point
    (``shift_fd``'s rule) plus the circle's linear turn of v_out over the rest of the flight."""
    _p, g = levelset_mod.value_and_grad(body, jnp.asarray(x_nom))
    n_end = np.asarray(g) / np.linalg.norm(np.asarray(g), axis=1, keepdims=True)
    _x, _v, _h, t_h, n0 = circle_reflection(x0, v0, RADIUS, dt)
    d = v0[:, :2]
    vn = np.sum(d * n0, axis=1)
    dp = d / np.where(vn == 0.0, -1e-300, vn)[:, None]
    dn = (dp - np.sum(dp * n0, axis=1, keepdims=True) * n0) / RADIUS
    dv2 = -2.0 * (np.sum(d * dn, axis=1)[:, None] * n0 + vn[:, None] * dn)
    dv = np.zeros_like(v0)
    dv[:, :2] = dv2
    dx = 2.0 * n_end + (dt - t_h)[:, None] * dv2
    return dx, dv, n_end, t_h


def audit_step(k, carry, objs, key, start, deltas, dt, mass, scale):
    step0 = start + k
    x0, v0, a0 = (np.asarray(carry[0].x), np.asarray(carry[0].v), np.asarray(carry[0].alive))
    nxt, xn, vn, an, tn = one_step(carry, objs[0.0], key, step0)
    # the body's hits: a changed velocity on a flight passing within reach of the circle (the
    # rest are the domain walls' reflections, geometry-independent)
    near = near_body(x0, v0, dt, 0.01)
    hit_n = a0 & an & np.any(vn != v0, axis=1) & near
    rows = []
    for delta in deltas:
        res = {}
        for s in (1, -1):
            body = objs[s * delta][0][7].body
            covered = a0 & np.asarray(levelset_mod.inside(body, jnp.asarray(x0)))
            _c, x, v, a, t = one_step(carry, objs[s * delta], key, step0)
            res[s] = (x, v, a, t, covered, a0 & a & np.any(v != v0, axis=1) & near)
        (xp, vp, ap, tp, cov_p, hit_p), (xm, vm, am, tm, cov_m, hit_m) = res[1], res[-1]
        live = a0 & an & ap & am
        regular = live & hit_n & hit_p & hit_m & ~cov_p & ~cov_m
        slip = live & ~(hit_n == hit_p) | live & ~(hit_n == hit_m)
        slip &= ~cov_p & ~cov_m
        changed = np.any(xp != xn, axis=1) | np.any(vp != vn, axis=1)
        changed |= np.any(xm != xn, axis=1) | np.any(vm != vn, axis=1)
        other = live & ~hit_n & ~hit_p & ~hit_m & ~cov_p & ~cov_m & changed & near
        # collisions on: a changed particle that is no hitter / slip / covered one, by whether
        # its cell holds one (the gas response to a hit) or not (a geometry channel of its own:
        # the cut volumes, or something no route has)
        grid0 = objs[0.0][0][0]
        cell = np.asarray(grid_mod.cell_of(jnp.asarray(xn), grid0))
        src = hit_n | hit_p | hit_m | cov_p | cov_m
        src_cells = np.zeros(int(cell.max()) + 2, bool)
        src_cells[cell[src & an]] = True
        quiet = live & ~src & changed
        cut = np.asarray(objs[0.0][0][0].volume)
        cutc = (cut > 0) & (cut < 0.999 * cut.max())
        dx = (xp - xm) / (2.0 * delta)
        dv = (vp - vm) / (2.0 * delta)
        r = regular
        cdx, cdv, n_end, _t = composite(x0[r], v0[r], xn[r], vn[r], objs[0.0][0][7].body, dt)
        xe_p, ve_p, *_ = circle_reflection(x0[r], v0[r], RADIUS + delta, dt)
        xe_m, ve_m, *_ = circle_reflection(x0[r], v0[r], RADIUS - delta, dt)
        edx, edv = (xe_p - xe_m) / (2.0 * delta), (ve_p - ve_m) / (2.0 * delta)
        # slips: their (one-sided) impulse difference on the tally, m (v_in - v_out)_x
        slip_imp = {s: mass * np.sum(np.where((slip & res[s][5] & ~hit_n)[:, None],
                                              v0 - res[s][1], 0.0)[:, 0])
                    - mass * np.sum(np.where((slip & ~res[s][5] & hit_n)[:, None],
                                             v0 - vn, 0.0)[:, 0])
                    for s in (1, -1)}  # fmt: skip
        rows.append({
            "step": step0, "delta": delta, "hits": int(hit_n.sum()), "regular": int(r.sum()),
            "slips": int(slip.sum()), "covered+": int(cov_p.sum()), "covered-": int(cov_m.sum()),
            "other_changed": int(other.sum()),
            "far_changed": int(np.sum(live & ~near & changed)),
            "gas_in_hit_cells": int(np.sum(quiet & src_cells[cell])),
            "gas_other_cut": int(np.sum(quiet & ~src_cells[cell] & cutc[cell])),
            "gas_other_full": int(np.sum(quiet & ~src_cells[cell] & ~cutc[cell])),
            "other_max_dx": float(np.max(np.abs(xp - xn)[other], initial=0.0)),
            "tally_fd": (tp - tm) / (2.0 * delta) * scale,
            "tally_regular": float(-mass * np.sum(dv[r, 0])) * scale,
            "tally_circle": float(-mass * np.sum(edv[:, 0])) * scale,
            "tally_composite": float(-mass * np.sum(cdv[:, 0])) * scale,
            "tally_slips": (slip_imp[1] - slip_imp[-1]) / (2.0 * delta) * scale,
            "dxn_fwd": float(np.sum(np.sum(dx[r] * n_end, axis=1))),
            "dxn_comp": float(np.sum(np.sum(cdx * n_end, axis=1))),
            "dxn_circle": float(np.sum(np.sum(edx * n_end, axis=1))),
            "dx_res_med": float(np.median(np.linalg.norm(dx[r] - cdx, axis=1))),
            "dx_res_p99": float(np.percentile(np.linalg.norm(dx[r] - cdx, axis=1), 99)),
            "dv_res_rel_med": float(np.median(np.linalg.norm(dv[r] - cdv, axis=1)
                                              / np.maximum(np.linalg.norm(cdv, axis=1),
                                                           1e-300))),  # fmt: skip
            "dv_circle_rel_med": float(np.median(np.linalg.norm(dv[r] - edv, axis=1)
                                                 / np.maximum(np.linalg.norm(edv, axis=1),
                                                              1e-300))),  # fmt: skip
            "dx_tan_fwd": float(np.mean(np.abs(np.sum(dx[r] * np.stack(
                (-n_end[:, 1], n_end[:, 0]), axis=1), axis=1)))),
            "dx_tan_comp": float(np.mean(np.abs(np.sum(cdx * np.stack(
                (-n_end[:, 1], n_end[:, 0]), axis=1), axis=1)))),
        })  # fmt: skip
    return nxt, rows


def debug(carry, objs, key, start, delta, cfg):
    """The first step's regular hitters one by one."""
    dt = float(objs[0.0][0][2].dt)
    x0, v0, a0 = (np.asarray(carry[0].x), np.asarray(carry[0].v), np.asarray(carry[0].alive))
    _c, xn, vn, an, _t = one_step(carry, objs[0.0], key, start)
    _c, xp, vp, ap, _t = one_step(carry, objs[delta], key, start)
    hit = a0 & an & ap & np.any(vn != v0, axis=1)
    idx = np.flatnonzero(hit)
    xe, ve, ch, th, n0 = circle_reflection(x0[idx], v0[idx], RADIUS, dt)
    r0 = np.linalg.norm(x0[idx] - CENTRE, axis=1)
    rn = np.linalg.norm(xn[idx] - CENTRE, axis=1)
    print(f"{len(idx)} hitters; circle sees a hit in {ch.mean():.3f}; |x_end - circle| max "
          f"{np.max(np.abs(xe - xn[idx])):.2e}; |v_end - circle| max "
          f"{np.max(np.abs(ve - vn[idx])):.2e}")  # fmt: skip
    print(f"r(x0) - R: min {np.min(r0 - RADIUS):+.4f} median {np.median(r0 - RADIUS):+.4f}; "
          f"r(x_end) - R: min {np.min(rn - RADIUS):+.4f} median {np.median(rn - RADIUS):+.4f}")
    dxp = (xp[idx] - xn[idx]) / delta
    dvp = (vp[idx] - vn[idx]) / delta
    nrm = (xn[idx] - CENTRE) / rn[:, None]
    print("first 12: |v0|, t_hit/dt, r0-R, rend-R, (dx/d).n, |dv/d|, circle hit")
    for j in range(12):
        print(f"  {np.linalg.norm(v0[idx[j]]):8.1f} {th[j] / dt:6.3f} {r0[j] - RADIUS:+.4f} "
              f"{rn[j] - RADIUS:+.4f} {np.sum(dxp[j] * nrm[j]):+.4f} "
              f"{np.linalg.norm(dvp[j]):10.3f} {ch[j]}")  # fmt: skip
    dn = np.sum(dxp * nrm, axis=1)
    print("(dx/delta).n histogram:", np.histogram(dn, bins=[-10, -0.5, 0.5, 1.5, 1.9, 2.1, 10])[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--delta", type=float, nargs="+", default=[1e-3, 1e-4])
    ap.add_argument("--collide", action="store_true", help="keep the collisions on")
    ap.add_argument("--debug", action="store_true", help="per-hitter dump of the first step")
    args = ap.parse_args()
    cfg, parameter, _fd, seed_start, _rows = V.gate_config("c10_spec")
    p0 = float(EM.nominal(cfg, parameter))
    key = jax.random.key(seed_start + args.seed)
    t0 = time.time()
    objs = {0.0: P.objects(cfg, parameter, p0)}
    for d in args.delta:
        for s in (1, -1):
            objs[s * d] = P.objects(cfg, parameter, p0 + s * d)
    start = cfg["warmup"]
    cache = Path(f"/tmp/tangent_audit_start_s{args.seed}.pkl")
    if cache.exists():
        carry = jax.tree_util.tree_map(jnp.asarray, pickle.loads(cache.read_bytes()))
    else:  # the real (collisional) state at the capture's start
        carry = P.initial(cfg, parameter, p0, key, start)
        cache.write_bytes(pickle.dumps(jax.device_get(carry)))
    print(f"start state at step {start} ({time.time() - t0:.0f}s)", flush=True)
    if not args.collide:
        simulate.collide = frozen_collide
        jax.clear_caches()
    if args.debug:
        return debug(carry, objs, key, start, args.delta[0], cfg)
    params = objs[0.0][0][2]
    dt, mass = float(params.dt), float(objs[0.0][0][1].mass[0])
    scale = float(params.fnum[0]) / (cfg["window"] * dt)  # the window's tally per step
    allrows = []
    for k in range(args.steps):
        carry, rows = audit_step(k, carry, objs, key, start, args.delta, dt, mass, scale)
        allrows += rows
        for r in rows:
            print({k2: (round(v, 6) if isinstance(v, float) else v) for k2, v in r.items()},
                  flush=True)  # fmt: skip
    print(f"--- totals over {args.steps} steps ({time.time() - t0:.0f}s)")
    for d in args.delta:
        sub = [r for r in allrows if r["delta"] == d]
        tot = {k: sum(r[k] for r in sub) for k in sub[0] if k.startswith(("tally", "dxn"))}
        cnt = {k: sum(r[k] for r in sub) for k in ("hits", "regular", "slips", "covered+",
                                                   "covered-", "other_changed", "far_changed",
                                                   "gas_in_hit_cells", "gas_other_cut",
                                                   "gas_other_full")}  # fmt: skip
        print(f"delta {d:g}: {cnt}")
        print("   " + "  ".join(f"{k} {v:+.5f}" for k, v in tot.items()))
        print("   median per-hit |dx - composite| "
              f"{np.median([r['dx_res_med'] for r in sub]):.3e}, p99 "
              f"{np.max([r['dx_res_p99'] for r in sub]):.3e}; |dv - composite| / |dv| "
              f"{np.median([r['dv_res_rel_med'] for r in sub]):.3e}, vs exact circle "
              f"{np.median([r['dv_circle_rel_med'] for r in sub]):.3e}; tangential |dx| fwd "
              f"{np.mean([r['dx_tan_fwd'] for r in sub]):.4f} comp "
              f"{np.mean([r['dx_tan_comp'] for r in sub]):.4f}")  # fmt: skip


if __name__ == "__main__":
    main()
