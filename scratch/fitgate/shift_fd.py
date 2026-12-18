"""The reflected-particle shift route alone (2026-11-28): is the specular pathwise_x right?

volh + bumpsw: c10_spec's radius excess is the wall terms' (the volume channel closes as
h -> 0), at the nose; across radius, the nose / side bumps and cos 2 theta, at both horizons,
excess = ~0.5 x pathwise_x (L 300: 0.58 px - 0.05 pv), pathwise_v right.  pathwise_x is
almost all the reflection's 2 delta n shift of the outgoing particle priced by the fitted
normal slope of lambda+ (spec_jump's prod_shift 0.078 of px 0.077).

Here that route's own FD: the forward's move (``boundary.apply_faces``) patched so that
every particle that met the body this step ends it ``eps w(theta)`` further out along the
body normal at its end point (a specular hit is the only event that changes v in the move;
the body hits are the changed-v particles within one flight of the wall) -- the wall, the
volumes and everything else nominal.  From the capture's start state (the switched FD's), the
windowed drag at eps against eps = 0 (one-sided: -eps would put particles inside the body),
at eps 0.2 and 0.1 (the 2 h of the radius FD's h 0.1 / 0.05) for w = 1 (radius) and the nose
bump's cos^4.  The adjoint's prediction: sum over hits of hit_gx . n w (production fit), the
kNN's (spec_jump knn_2out / 2) alongside.  The patch is read at trace time: each variant
clears the jit caches and runs every seed from the stored start states.

    PYTHONPATH=. python3 scratch/fitgate/shift_fd.py --gate c10_spec --seeds 0 8
    PYTHONPATH=. python3 scratch/fitgate/shift_fd.py --gate c10_spec --report

routefd (64 seeds): radius 0.029 +- 0.003 (eps 0.2 / 0.1 combined) against the adjoint's 0.039,
nose 0.016 +- 0.004 against 0.023 -- the shift route over-priced by 0.020 +- 0.007 of the
radius's 0.047 excess (x 2: a wall move delta shifts by 2 delta), 0.014 +- 0.007 of the nose's
0.025: about half.

``--route pre`` (prefd): the rest of a wall move -- at each step's end the particles within
eps w of the wall moving into it (inside a wall moved out by eps w: there they had already
reflected) reflected now, their impulse onto the body's tally (they then never meet the nominal
wall).  A wall move delta = pre(delta) + 2 delta x shift (+ the curvature's velocity route:
tally, pathwise_v); production prices pre with its order term (~0.002).  The residual predicts
~-0.02 for the radius.  eps 0.2 / 0.1 / 0.05.  Rows to ``pre_<gate>_s<a>-<b>.jsonl``.
NOT a derivative at these eps (preflight 2026-11-29, one seed: radius 0.50 / 0.38 / 0.19 at
eps 0.2 / 0.1 / 0.05, nose ~0 against its -0.26 rest): linear only for eps << v_n dt ~ 5 cm
(the shell's particles are most of a step's hits beyond that, and their reflection uses the
normal at their end point, a partial curvature route), where the FD noise is prohibitive.
Not submitted.

``--route vel`` (velfd, 2026-11-29): the other wall route.  spec_order.py put the hit-slip
(order) term at ~0 under every fit, so the radius excess's rest (~0.027 after the measured shift
route) is in tally + pathwise_v (+ the flight part of pathwise_x) or the volume term (pathwise_x
~ -volume for every control, so the excess regression cannot tell them apart).  Each body hit's
outgoing velocity is reflected about the moved wall's normal (r = R + eps w(theta): its crossing
along the incoming line by Newton, its normal) instead of the nominal circle's, applied to the
forward's own v_out as a difference; the post-hit flight takes the new velocity for the rest of
the step; hit point, time and position route nominal; the impulse difference onto the body's
tally.  Against tally + pathwise_v + flight (radius 0.576, nose -0.253).  Preflight: dv on every
detected hit, mean dv_x / eps -1319 per hit vs the dumps' hit_dv -1357; one seed FD 0.554 (eps
0.1).  Rows to ``vel_<gate>_s<a>-<b>.jsonl``.
velfd (64 seeds): radius 0.500 / 0.543 / 0.574 (+- 0.004 / 0.008 / 0.014) at eps 0.2 / 0.1 /
0.05, linear in sqrt(eps): the mapped hits' own geometry (vel_nonlin.py: their exact impulse
change is 0.86 / 0.91 / 0.94 of the linearisation, the grazing hits; a moved wall's new
silhouette hits restore it at finite eps), so the route's derivative is >= 0.58 against the
adjoint's 0.576; nose -0.262 / -0.258 / -0.267 vs -0.253 (flat).  The velocity route closes.

``--route shift4`` / ``shiftx`` (shiftw): the shift route's curvature.  The switched FD is
central, so it sees this route's slope at eps -> 0, not the eps 0.2 secant routefd compared;
through 0.1 / 0.2 that is 0.017 +- 0.014 against the adjoint's 0.039 -- x 2, 0.044 of the
radius's 0.047 excess.  eps 0.4 on seeds 0-63, 0.4 / 0.2 / 0.1 on 64-191; ``--report`` pools.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "scratch/fitgate")
import hitbins as HB  # noqa: E402
import pulse_fd as P  # noqa: E402
import variant_gate as V  # noqa: E402
import volume_gate as VG  # noqa: E402

from examples import ensemble_mesh as EM  # noqa: E402
from jax_dsmc import boundary, simulate  # noqa: E402
from jax_dsmc.mesh import levelset as levelset_mod  # noqa: E402
from jax_dsmc.surface import SurfaceTallies  # noqa: E402

jax.config.update("jax_enable_x64", True)
CENTRE = (5.0, 5.0)  # the circle's (fitlab lab.CENTRE)
VARIANTS = (("radius", 0.2), ("radius", 0.1), ("nose", 0.2), ("nose", 0.1))
# route "pre": the particles a wall moved out by eps w would already have reflected
PRE_VARIANTS = tuple((f"pre_{k}", e) for k in ("radius", "nose") for e in (0.2, 0.1, 0.05))
# route "vel": each body hit's outgoing velocity reflected about the moved wall's normal at its
# hit point (the hit point, its time and the position route nominal)
VEL_VARIANTS = tuple((f"vel_{k}", e) for k in ("radius", "nose") for e in (0.2, 0.1, 0.05))
# shiftw (2026-11-29): the shift route's curvature -- eps 0.4 on routefd's seeds 0-63 (route
# shift4), all of 0.4 / 0.2 / 0.1 on 128 more (shiftx); the report pools them by seed
WIDE = (("radius", 0.4), ("nose", 0.4))
# vslip (2026-11-30): the velocity route's gas response alone (vgas: each hit's v_out turned by
# eps x the circle's linear rotation rate, hits turning faster than OMEGA per unit wall move
# left alone, no impulse onto the tally) and the hit-slip alone (slip: the hits within
# eps / |v_n| of the step boundary collide on the other side of their reflection), central
SLIP_EPS = (0.1, -0.1, 0.05, -0.05)
# slip_ (the first vslip jobs, seeds 0-223) dropped the slipped colliders' wall impulse -- an
# artefact (-0.20 / -0.30 at eps 0.1 / 0.05); slipt_ tallies it (``slipped_step``)
VSLIP = (*(("vgas_radius", e) for e in SLIP_EPS), *(("slipt_radius", e) for e in SLIP_EPS))
OMEGA = 5.0
# shiftf (2026-11-30): volh2's frozen wall-only FD falls 0.631 -> 0.605 (paired -0.026 +- 0.006)
# from h 0.05 to 0.025 while the total stays flat; the shift route at eps 0.05 (2 h of h 0.025),
# never measured (0.1 is known to +- 0.004 from shiftw)
FINE = (("radius", 0.05),)
# hitsel (2026-12-11, hitbins.py): the shift route restricted to one bin of hits at a time
# (angle from the nose x outgoing mu, cut / full end cell; all at 0.2 and 0.1), and for the
# diffuse wall the tangential shift (t_aft) by region
SEL = (*((f"sel_{row}", 0.2) for row in HB.ROWS), ("sel_all", 0.1))
SELT = tuple((f"selt_{row}", 0.1) for row in HB.TAN_ROWS)
ROUTES = {"shift": VARIANTS, "pre": PRE_VARIANTS, "vel": VEL_VARIANTS, "shift4": WIDE,
          "shiftx": (*WIDE, ("radius", 0.2), ("radius", 0.1), ("nose", 0.2)),
          "vslip": VSLIP, "slipt": tuple(("slipt_radius", e) for e in SLIP_EPS), "shiftf": FINE,
          "loo": (), "sel": SEL, "selt": SELT}  # fmt: skip
ROUTES["joint"] = tuple(("joint", e) for e in (0.0125, -0.0125, 0.00625, -0.00625))
ROUTES["vonly"] = tuple(("vonly", e) for e in (0.0125, -0.0125, 0.00625, -0.00625))
ROUTES["loo25"] = ()
RADIUS = 3.0  # the circle's (fitlab lab.RADIUS)
NEWTON = 4
_ORIGINAL = boundary.apply_faces
_PATCH = {"eps": 0.0, "kind": "radius", "routes": ()}


def weight(kind, theta):
    if kind.startswith("comp"):
        return jnp.ones_like(theta)
    kind = kind.removeprefix("pre_").removeprefix("vel_").removeprefix("vgas_")
    kind = kind.removeprefix("slip_").removeprefix("slipt_")
    if kind == "radius":
        return jnp.ones_like(theta)
    return jnp.maximum(0.0, jnp.cos(theta - EM.BUMP_CENTRES["bump_nose"][0])) ** 4


def weight_slope(kind, theta):
    """``d w / d theta``."""
    if kind.startswith("comp"):
        return jnp.zeros_like(theta)
    kind = kind.removeprefix("pre_").removeprefix("vel_")
    if kind == "radius":
        return jnp.zeros_like(theta)
    c = jnp.cos(theta - EM.BUMP_CENTRES["bump_nose"][0])
    sn = jnp.sin(theta - EM.BUMP_CENTRES["bump_nose"][0])
    return jnp.where(c > 0.0, -4.0 * c**3 * sn, 0.0)


def shifted_apply_faces(x_old, v, alive, grid, faces, wall, mass, dt, key, **kw):
    """``boundary.apply_faces`` with the body's hits moved ``eps w`` out along the normal."""
    out = _ORIGINAL(x_old, v, alive, grid, faces, wall, mass, dt, key, **kw)
    eps, mesh = _PATCH["eps"], kw.get("mesh")
    if eps == 0.0 or mesh is None or _PATCH["kind"].startswith("slip"):
        return out
    x, v_new, alive_new = out[0], out[1], out[2]
    phi, g = levelset_mod.value_and_grad(mesh.body, x)
    n = g / jnp.linalg.norm(g, axis=-1, keepdims=True)
    theta = jnp.arctan2(x[:, 1] - CENTRE[1], x[:, 0] - CENTRE[0])
    if _PATCH["kind"].startswith("pre_"):
        return pre_reflected(out, x, v_new, alive_new, phi, g, n, theta, mass, kw)
    reach = jnp.linalg.norm(v_new[:, : x.shape[1]], axis=-1) * dt
    changed = jnp.any(v_new != v, axis=-1)
    hit = alive_new & changed & (phi <= 1.05 * reach + 1e-9)
    if _PATCH["kind"] == "joint":
        from velocity_route import joint_turn  # noqa: PLC0415

        return (*joint_turn(x, v, v_new, hit, eps, jnp.asarray(CENTRE)), *out[2:])
    if _PATCH["kind"] == "vonly":
        from velocity_route import endpoint_turn  # noqa: PLC0415

        return (x, endpoint_turn(v, v_new, hit, eps), *out[2:])
    if _PATCH["kind"].startswith("comp"):
        return composite_move(out, x_old, v, hit, dt, mass, mesh, kw)
    if _PATCH["kind"].startswith("sel"):
        return selected_shift(out, x, v_new, hit, n, grid)
    if _PATCH["kind"].startswith("vel_"):
        return vel_rotated(out, x_old, v, hit, dt, mass, mesh, kw)
    if _PATCH["kind"].startswith("vgas_"):
        return vgas_rotated(out, x_old, v, hit, dt, mesh)
    step = jnp.where(hit, eps * weight(_PATCH["kind"], theta), 0.0)
    return (x + step[:, None] * n, *out[1:])


def selected_shift(out, x, v_new, hit, n, grid):
    """Route ``sel_<row>``: the hits of one :data:`hitbins.ROWS` bin moved ``eps`` along the
    normal at their end point; ``selt_<row>``: one region's (:data:`hitbins.TAN_ROWS`) moved
    ``eps`` along the surface away from the nose (``t_aft``; never into the body)."""
    kind, eps = _PATCH["kind"], _PATCH["eps"]
    _n, t_aft, masks = HB.features(x, v_new, grid)
    if kind.startswith("selt_"):
        sel = hit & HB.tan_masks(x)[:, HB.TAN_ROWS.index(kind.removeprefix("selt_"))]
        direction = t_aft
    else:
        sel = hit & masks[:, HB.ROWS.index(kind.removeprefix("sel_"))]
        direction = n
    return (x + jnp.where(sel, eps, 0.0)[:, None] * direction, *out[1:])


def composite_move(out, x_old, v, hit, dt, mass, mesh, kw):
    """The leave-one-out composite's move (route ``loo``): a wall move ``eps`` as its routes, the
    body nominal -- ``vel`` (each hit's reflection about the moved wall, its impulse difference
    and the flight after it: :func:`vel_rotated`) then ``shift`` (the reflected particle ``2 eps``
    further out along the normal at its end point); ``slip`` acts in the collisions
    (:func:`slipped_collide`), ``vol`` through the run's volumes.  ``_PATCH["routes"]``."""
    routes, eps = _PATCH["routes"], _PATCH["eps"]
    if "vel" in routes:
        out = vel_rotated(out, x_old, v, hit, dt, mass, mesh, kw)
    if "shift" in routes:
        x = out[0]
        _phi, g = levelset_mod.value_and_grad(mesh.body, x)
        n = g / jnp.linalg.norm(g, axis=-1, keepdims=True)
        out = (x + jnp.where(hit, 2.0 * eps, 0.0)[:, None] * n, *out[1:])
    return out


def pre_reflected(out, x, v, alive, phi, g, n, theta, mass, kw):
    """The particles ending the step within ``eps w`` of the wall and moving into it reflected
    now (their impulse onto the body's tally: they never meet the nominal wall)."""
    if not kw.get("return_tallies"):
        raise ValueError("route pre needs the surface tallies")
    dim = x.shape[1]
    d = phi / jnp.linalg.norm(g, axis=-1)
    n3 = jnp.zeros_like(v).at[:, :dim].set(n)
    vn = jnp.sum(v * n3, axis=-1)
    sel = alive & (d >= 0.0) & (d < _PATCH["eps"] * weight(_PATCH["kind"], theta)) & (vn < 0.0)
    v_ref = v - 2.0 * vn[:, None] * n3
    impulse = jnp.where(sel[:, None], mass * (v - v_ref), 0.0).sum(axis=0)
    tallies = out[-1]
    tallies = tallies._replace(
        hits=tallies.hits.at[2 * dim].add(jnp.sum(sel, dtype=jnp.int32)),
        momentum=tallies.momentum.at[2 * dim].add(impulse),
    )
    return (x, jnp.where(sel[:, None], v_ref, v), *out[2:-1], tallies)


def _reflect(v, n2):
    n3 = jnp.zeros_like(v).at[:, : n2.shape[1]].set(n2)
    return v - 2.0 * jnp.sum(v * n3, axis=-1)[:, None] * n3


def vel_rotated(out, x_old, v_in, hit, dt, mass, mesh, kw):
    """The hits' outgoing velocities moved by the change of the circle's reflection when the
    wall is at ``r = R + eps w(theta)`` (hit point on the moved wall along the incoming line,
    the moved wall's normal there), applied to the forward's own ``v_out`` (its element
    normals) as a difference; the post-hit flight takes the new velocity for the rest of the
    step, the hit point and time nominal; the impulse difference onto the body's tally."""
    if not kw.get("return_tallies"):
        raise ValueError("route vel needs the surface tallies")
    x, v_out = out[0], out[1]
    dim = x.shape[1]
    eps, kind = _PATCH["eps"], _PATCH["kind"]
    c = jnp.asarray(CENTRE)
    p0 = x_old - c
    d = v_in[:, :dim]
    a = jnp.sum(d * d, axis=-1)
    b = 2.0 * jnp.sum(p0 * d, axis=-1)
    disc = b * b - 4.0 * a * (jnp.sum(p0 * p0, axis=-1) - RADIUS**2)
    ok = hit & (disc > 0.0) & (a > 0.0)
    a_s = jnp.where(ok, a, 1.0)
    t_h = jnp.where(ok, (-b - jnp.sqrt(jnp.where(ok, disc, 0.0))) / (2.0 * a_s), 0.0)
    t_h = jnp.clip(t_h, 0.0, dt)
    p_h = p0 + t_h[:, None] * d
    r_hat = p_h / jnp.linalg.norm(p_h, axis=-1, keepdims=True)
    # the moved wall's crossing: Newton on |p(t)| - R - eps w(theta(t)) from the nominal one
    t = t_h
    for _ in range(NEWTON):
        p = p0 + t[:, None] * d
        r = jnp.linalg.norm(p, axis=-1)
        th = jnp.arctan2(p[:, 1], p[:, 0])
        f = r - RADIUS - eps * weight(kind, th)
        dth = (p[:, 0] * d[:, 1] - p[:, 1] * d[:, 0]) / (r * r)
        fp = jnp.sum(p * d, axis=-1) / r - eps * weight_slope(kind, th) * dth
        t = t - jnp.where(ok & (jnp.abs(fp) > 1e-12), f / jnp.where(ok, fp, 1.0), 0.0)
    p = p0 + t[:, None] * d
    r = jnp.linalg.norm(p, axis=-1)
    th = jnp.arctan2(p[:, 1], p[:, 0])
    rh = p / r[:, None]
    t_hat = jnp.stack((-rh[:, 1], rh[:, 0]), axis=1)
    nm = rh - (eps * weight_slope(kind, th) / r)[:, None] * t_hat
    nm = nm / jnp.linalg.norm(nm, axis=-1, keepdims=True)
    good = ok & jnp.all(jnp.isfinite(nm), axis=-1)
    dv = jnp.where(good[:, None], _reflect(v_in, nm) - _reflect(v_in, r_hat), 0.0)
    v_new = v_out + dv
    x_new = x + jnp.clip(dt - t_h, 0.0, dt)[:, None] * dv[:, :dim]
    # never into the body: those keep the nominal position
    inside = levelset_mod.inside(mesh.body, x_new)
    x_new = jnp.where(inside[:, None], x, x_new)
    impulse = jnp.where(good[:, None], -mass * dv, 0.0).sum(axis=0)
    tallies = out[-1]
    tallies = tallies._replace(momentum=tallies.momentum.at[2 * dim].add(impulse))
    return (x_new, v_new, *out[2:-1], tallies)


def _circle_hit(p0, d):
    """``(t, ok)``: the first crossing of the circle along ``p0 + t d`` (``p0`` relative to the
    centre), ``ok`` where the line meets it from outside."""
    a = jnp.sum(d * d, axis=-1)
    b = 2.0 * jnp.sum(p0 * d, axis=-1)
    c = jnp.sum(p0 * p0, axis=-1) - RADIUS**2
    disc = b * b - 4.0 * a * c
    ok = (disc > 0.0) & (a > 0.0) & (c > 0.0)
    t = (-b - jnp.sqrt(jnp.where(ok, disc, 0.0))) / (2.0 * jnp.where(ok, a, 1.0))
    return t, ok


def rotation_rate(p_h, v_in, v_out):
    """The circle's linear reflection change per unit radius at hit point ``p_h`` (relative to
    the centre) as a rotation rate of ``v_out`` (in-plane, rad per unit wall move): ``dv =
    omega z x v_out`` (vel_pred.dv_circle at eps 0; specular dv is normal to v_out)."""
    n0 = p_h / jnp.linalg.norm(p_h, axis=-1, keepdims=True)
    vn = jnp.sum(v_in * n0, axis=-1)
    dp = v_in / jnp.where(vn == 0.0, -1e-300, vn)[:, None]
    dn = (dp - jnp.sum(dp * n0, axis=-1, keepdims=True) * n0) / RADIUS
    dv = -2.0 * (jnp.sum(v_in * dn, axis=-1)[:, None] * n0 + vn[:, None] * dn)
    vo2 = jnp.maximum(jnp.sum(v_out * v_out, axis=-1), 1e-300)
    return (v_out[:, 0] * dv[:, 1] - v_out[:, 1] * dv[:, 0]) / vo2


def vgas_rotated(out, x_old, v_in, hit, dt, mesh):
    """The hits' ``v_out`` turned in-plane by ``eps omega`` (:func:`rotation_rate`, hits with
    ``|omega| > OMEGA`` unchanged) -- speed kept, the post-hit flight with the turned velocity,
    NO impulse onto the tally: the FD is the gas's response to the reflection change alone,
    the adjoint's pathwise_v on the same dv."""
    x, v_out = out[0], out[1]
    dim = x.shape[1]
    p0 = x_old - jnp.asarray(CENTRE)
    d = v_in[:, :dim]
    t_h, ok = _circle_hit(p0, d)
    ok = hit & ok
    t_h = jnp.clip(jnp.where(ok, t_h, 0.0), 0.0, dt)
    p_h = p0 + t_h[:, None] * d
    om = rotation_rate(p_h, d, v_out[:, :dim])
    good = ok & jnp.isfinite(om) & (jnp.abs(om) <= OMEGA)
    ang = jnp.where(good, _PATCH["eps"] * om, 0.0)
    cs, sn = jnp.cos(ang), jnp.sin(ang)
    vx = cs * v_out[:, 0] - sn * v_out[:, 1]
    vy = sn * v_out[:, 0] + cs * v_out[:, 1]
    v_new = v_out.at[:, 0].set(vx).at[:, 1].set(vy)
    x_new = x + jnp.clip(dt - t_h, 0.0, dt)[:, None] * (v_new - v_out)[:, :dim]
    inside = levelset_mod.inside(mesh.body, x_new)
    x_new = jnp.where(inside[:, None], x, x_new)
    return (x_new, v_new, *out[2:])


def slip_selection(x, v, alive, eps, dt):
    """``(selected, v_alt)`` of the hit-slip route at a step's collisions.  ``eps > 0``: the
    particles whose next move meets the wall within ``tau = eps / |v_n|`` of its start (a wall
    out by eps reflects them before these collisions) -- ``v_alt`` their reflection;
    ``eps < 0``: the ones whose last move met it within ``tau`` of its end (a wall in by eps
    reflects them after) -- ``v_alt`` their incoming velocity.  Circle geometry."""
    dim = x.shape[1]
    p0 = x - jnp.asarray(CENTRE)
    d = v[:, :dim]
    sign = 1.0 if eps > 0 else -1.0
    t, ok = _circle_hit(p0, sign * d)
    ok = alive & ok & (t >= 0.0) & (t < dt)
    p_h = p0 + (sign * t)[:, None] * d
    n0 = p_h / jnp.linalg.norm(p_h, axis=-1, keepdims=True)
    vn = jnp.abs(jnp.sum(d * n0, axis=-1))
    return ok & (t * vn < abs(eps)), _reflect(v, n0)


def slipped_collide(
    state, table, cstate, grid, sp, params, static, cell_temp, step, base_key, **kw
):
    """``ntc.collide`` with the slip route's particles colliding as ``v_alt``; those that do
    not collide get their own velocity back (their flights are nominal: a slip moves the
    hit's collision order only, the shift and velocity routes are measured apart)."""
    eps = _PATCH["eps"]
    comp_slip = _PATCH["kind"].startswith("comp") and "slip" in _PATCH["routes"]
    if eps == 0.0 or not (_PATCH["kind"].startswith("slip") or comp_slip):
        return _COLLIDE(state, table, cstate, grid, sp, params, static, cell_temp, step,
                        base_key, **kw)  # fmt: skip
    sel, v_alt = slip_selection(state.x, state.v, state.alive, eps, params.dt)
    v_in = jnp.where(sel[:, None], v_alt, state.v)
    out = _COLLIDE(dataclasses.replace(state, v=v_in), table, cstate, grid, sp, params, static,
                   cell_temp, step, base_key, **kw)  # fmt: skip
    v_post = out[0].v
    collided = jnp.any(v_post != v_in, axis=-1)
    v_fin = jnp.where((sel & ~collided)[:, None], state.v, v_post)
    if _PATCH["kind"].startswith("slipt_") or comp_slip:
        # a slipped collider's wall hit is on the other side of its collision: eps > 0 it met
        # the wall before (incoming state.v, outgoing v_alt: its impulse joins this step's
        # tally), eps < 0 after (incoming v_alt, already tallied: removed) -- both
        # m (state.v - v_alt); the step's tallies take it (:func:`slipped_step`)
        moved = sel & collided
        imp = sp.mass[0] * jnp.sum(jnp.where(moved[:, None], state.v - v_alt, 0.0), axis=0)
        _SIDE.append((state.x.shape[1], imp))
    return (dataclasses.replace(out[0], v=v_fin), *out[1:])


def slipped_step(carry, k, *args, **kw):
    """``simulate._step`` with the slip route's collider impulse (traced in the same step by
    :func:`slipped_collide`) added to the step's body tally."""
    _SIDE.clear()
    new_carry, out = _STEP(carry, k, *args, **kw)
    if _SIDE and isinstance(out[-1], SurfaceTallies):
        dim, imp = _SIDE.pop()
        t = out[-1]
        out = (*out[:-1], t._replace(momentum=t.momentum.at[2 * dim].add(imp)))
    _SIDE.clear()
    return new_carry, out


boundary.apply_faces = shifted_apply_faces
_COLLIDE = simulate.collide
simulate.collide = slipped_collide
_STEP = simulate._step
simulate._step = slipped_step
_SIDE = []  # the slip impulse, from the collisions to the same step's tallies (one trace)


def capture(state0, obj, key, cfg, scale):
    _c, t = P.segment(state0, obj, key, cfg["warmup"], cfg["steps"])
    return float(t[cfg["steps"] - cfg["window"] :].sum() * scale)


def joint_start(cfg, parameter, p0, key):
    """Keep the nominal warmup as one scan, as in the reference adjoint."""
    warm_up = EM._warm_up
    saved = []

    def remember(*args, **kwargs):
        result = warm_up(*args, **kwargs)
        saved.append(result[0])
        return result

    with patch.object(EM, "_warm_up", remember):
        _, _, diag, _, tallies, setup = EM.forward(cfg, parameter, p0, key, False)
    EM._check(diag)
    (state,) = saved
    params = setup["params"]
    scale = float(params.fnum[0]) / (cfg["window"] * float(params.dt))
    return state, EM.objective_value(cfg, tallies, setup["static"].D, scale)


def run_job(gate, cfg, parameter, seed_start, seeds, out, variants=VARIANTS):
    p0 = float(EM.nominal(cfg, parameter))
    obj = P.objects(cfg, parameter, p0)
    scale = float(obj[0][2].fnum[0]) / (cfg["window"] * float(obj[0][2].dt))
    done = set()
    if out.exists():
        done = {json.loads(line)["seed"] for line in out.read_text().splitlines()}
    todo = [s for s in seeds if s not in done]
    rows, states = {}, {}
    t0 = time.time()
    _PATCH.update(eps=0.0, kind="radius")  # the nominal runs unpatched, whatever ran before
    jax.clear_caches()
    for seed in todo:
        key = jax.random.key(seed_start + seed)
        if variants == ROUTES["joint"]:
            states[seed], nominal = joint_start(cfg, parameter, p0, key)
            np.testing.assert_allclose(capture(states[seed], obj, key, cfg, scale), nominal, rtol=1e-12)
        else:
            states[seed] = P.initial(cfg, parameter, p0, key, cfg["warmup"])
            nominal = capture(states[seed], obj, key, cfg, scale)
        rows[seed] = {"gate": gate, "seed": seed, "objective": nominal}
        print(f"  seed {seed}: start state + nominal ({time.time() - t0:.0f}s)", flush=True)
    for kind, eps in variants:
        _PATCH.update(eps=eps, kind=kind)
        jax.clear_caches()
        for seed in todo:
            key = jax.random.key(seed_start + seed)
            j = capture(states[seed], obj, key, cfg, scale)
            rows[seed][f"j_{kind}_{eps}"] = j
            rows[seed][f"fd_{kind}_{eps}"] = (j - rows[seed]["objective"]) / eps
        print(f"  {kind} eps {eps} ({time.time() - t0:.0f}s)", flush=True)
    for seed in todo:
        rows[seed]["seconds_total"] = time.time() - t0
        with out.open("a") as fh:
            fh.write(json.dumps(rows[seed]) + "\n")
        print(json.dumps(rows[seed]), flush=True)


def report_pre(gate):
    sys.path.insert(0, "scratch/fitlab")
    import lab  # noqa: PLC0415

    rows = [json.loads(line) for p in sorted(VG.OUT_DIR.glob(f"pre_{gate}_s*.jsonl"))
            for line in p.read_text().splitlines()]  # fmt: skip
    order = {"radius": [], "nose": []}
    for _seed, path in lab.seed_files(lab.CASES["spec"]):
        meta = json.loads(path.with_suffix(".json").read_text())
        for kind, control in (("radius", "radius"), ("nose", "bump_nose")):
            order[kind].append(meta["production"][control]["terms"][lab.BASE_VARIANT]["order"])
    print(f"{gate}: {len(rows)} FD seeds; d J / d eps of reflecting the inward particles within "
          f"eps w of the wall at each step's end, against production's order term")  # fmt: skip
    for kind in order:
        for k, eps in PRE_VARIANTS:
            if k != f"pre_{kind}":
                continue
            x = np.array([r[f"fd_{k}_{eps}"] for r in rows])
            print(f"  {kind:6s} eps {eps:4.2f}: FD {x.mean():+.4f} +- "
                  f"{x.std(ddof=1) / len(x) ** 0.5:.4f}   order {np.mean(order[kind]):+.4f}")  # fmt: skip


def report_vel(gate):
    sys.path.insert(0, "scratch/fitlab")
    import lab  # noqa: PLC0415

    rows = [json.loads(line) for p in sorted(VG.OUT_DIR.glob(f"vel_{gate}_s*.jsonl"))
            for line in p.read_text().splitlines()]  # fmt: skip
    pred = {"radius": [], "nose": []}
    parts = {"radius": [], "nose": []}
    for _seed, path in lab.seed_files(lab.CASES["spec"]):
        meta = json.loads(path.with_suffix(".json").read_text())
        z = lab.load(path, ("hit_x", "hit_dx", "hit_gx"))
        prod = meta["variants"].index(lab.BASE_VARIANT)
        rel = z["hit_x"] - np.asarray(CENTRE)
        theta = np.arctan2(rel[:, 1], rel[:, 0])
        n = np.stack((np.cos(theta), np.sin(theta)), axis=1)
        for kind, control in (("radius", "radius"), ("nose", "bump_nose")):
            i = meta["controls"].index(control)
            w = np.asarray(weight(kind, jnp.asarray(theta)))
            flight = float(np.sum(z["hit_gx"][prod] * (z["hit_dx"][i] - 2.0 * w[:, None] * n)))
            t = meta["production"][control]["terms"][lab.BASE_VARIANT]
            parts[kind].append((t["pathwise_tally"], t["pathwise_v"], flight))
            pred[kind].append(t["pathwise_tally"] + t["pathwise_v"] + flight)
    print(f"{gate}: {len(rows)} FD seeds; d J / d eps of the reflections about the moved wall's "
          f"normal, against the adjoint's tally + pathwise_v + pathwise_x's flight part")  # fmt: skip
    for kind in pred:
        tl, pv, fl = np.mean(parts[kind], axis=0)
        print(f"  {kind}: adjoint {np.mean(pred[kind]):+.4f} (tally {tl:+.4f}, pathwise_v "
              f"{pv:+.4f}, flight {fl:+.4f})")  # fmt: skip
        for k, eps in VEL_VARIANTS:
            if k == f"vel_{kind}":
                x = np.array([r[f"fd_{k}_{eps}"] for r in rows])
                print(f"    eps {eps:4.2f}: FD {x.mean():+.4f} +- "
                      f"{x.std(ddof=1) / len(x) ** 0.5:.4f}")  # fmt: skip


def hit_points(hit_x, hit_v, centre, radius):
    """The hit points relative to the centre: the dumps' hit_x is the END-of-step position, so
    trace back along the outgoing flight to the circle (tally_geom.py: the forward's normals
    there to 1e-13; the radial projection of hit_x is off by up to 0.03 rad)."""
    p0 = np.asarray(hit_x, dtype=np.float64) - np.asarray(centre)
    d = -np.asarray(hit_v, dtype=np.float64)[:, :2]
    a = np.sum(d * d, axis=1)
    b = 2.0 * np.sum(p0 * d, axis=1)
    c = np.sum(p0 * p0, axis=1) - radius**2
    t = (-b - np.sqrt(np.maximum(b * b - 4.0 * a * c, 0.0))) / (2.0 * a)
    return p0 + np.maximum(t, 0.0)[:, None] * d


def vgas_prediction():
    """The adjoint's pathwise_v on vgas's dv (the circle's linear rotation, ``|omega| <=
    OMEGA``) from the c10_spec dumps: production's hit_gv, mean over seeds."""
    sys.path.insert(0, "scratch/fitlab")
    import lab  # noqa: PLC0415

    out = []
    for _seed, path in lab.seed_files(lab.CASES["spec"]):
        meta = json.loads(path.with_suffix(".json").read_text())
        z = lab.load(path, ("hit_x", "hit_v", "hit_v_pre", "hit_gv"))
        gv = z["hit_gv"][meta["variants"].index(lab.BASE_VARIANT)][:, :2]
        p = hit_points(z["hit_x"], z["hit_v"], CENTRE, RADIUS)
        v = z["hit_v_pre"][:, :2].astype(float)
        n0 = p / RADIUS
        vn = np.sum(v * n0, axis=1)
        v_out = v - 2.0 * vn[:, None] * n0
        om = np.asarray(rotation_rate(jnp.asarray(p), jnp.asarray(v), jnp.asarray(v_out)))
        keep = (vn < 0.0) & np.isfinite(om) & (np.abs(om) <= OMEGA)
        perp = np.stack((-v_out[:, 1], v_out[:, 0]), axis=1)
        out.append(float(np.sum(gv[keep] * om[keep, None] * perp[keep])))
    return np.mean(out), np.std(out, ddof=1) / len(out) ** 0.5


def report_vslip(gate):
    merged = {}
    for route in ("vslip", "slipt"):
        for p in sorted(VG.OUT_DIR.glob(f"{route}_{gate}_s*.jsonl")):
            for line in p.read_text().splitlines():
                r = json.loads(line)
                merged.setdefault(r["seed"], {}).update(r)
    rows = list(merged.values())
    print(f"{gate}: {len(rows)} seeds; central FDs (J(+eps) - J(-eps)) / 2 eps")
    pv, pv_se = vgas_prediction()
    order = {}
    path = Path("scratch/fitlab/out/spec_order_spec.json")
    if path.exists():
        rs = json.loads(path.read_text())["rows"]
        for form in ("lin", "mean"):
            for eps in (0.1, 0.05):
                key = f"radius_order_{form}_e{eps}"
                if key in rs[0]:
                    order[form, eps] = np.mean([r[key] for r in rs])
            order[form, 0.0] = np.mean([r[f"radius_order_{form}"] for r in rs])
    for kind in ("vgas_radius", "slip_radius", "slipt_radius"):
        for eps in (0.1, 0.05):
            a, b = f"j_{kind}_{eps}", f"j_{kind}_{-eps}"
            x = np.array([(r[a] - r[b]) / (2 * eps) for r in rows if a in r and b in r])
            one = np.array([r[f"fd_{kind}_{eps}"] for r in rows if a in r])
            if not len(x):
                continue
            if kind == "vgas_radius":
                pred = f"adjoint pathwise_v (production) {pv:+.4f} +- {pv_se:.4f}"
            else:
                pred = "order (kNN lin / mean) " + " / ".join(
                    f"{order.get((f, eps), np.nan):+.4f}" for f in ("lin", "mean")
                )
            print(
                f"  {kind} eps {eps:4.2f}: FD {_mean_se(x)}; one-sided +eps {np.mean(one):+.4f}"
                f"; {pred}"
            )
    if order:
        print(
            "  order at eps -> 0 (kNN lin / mean): "
            f"{order['lin', 0.0]:+.4f} / {order['mean', 0.0]:+.4f}"
        )


def shift_rows(gate):
    """The shift-route rows of every run (shift / shift4 / shiftx / shiftf), merged by seed."""
    rows = {}
    for route in ("shift", "shift4", "shiftx", "shiftf"):
        for p in sorted(VG.OUT_DIR.glob(f"{route}_{gate}_s*.jsonl")):
            for line in p.read_text().splitlines():
                r = json.loads(line)
                rows.setdefault(r["seed"], {}).update(r)
    return rows


def _mean_se(x):
    return f"{np.mean(x):+.4f} +- {np.std(x, ddof=1) / len(x) ** 0.5:.4f} ({len(x)} seeds)"


def report(gate):
    sys.path.insert(0, "scratch/fitlab")
    import lab  # noqa: PLC0415

    rows = shift_rows(gate)
    pred = {"radius": [], "nose": []}
    for _seed, path in lab.seed_files(lab.CASES["spec"]):
        meta = json.loads(path.with_suffix(".json").read_text())
        z = lab.load(path, ("hit_x", "hit_gx"))
        prod = meta["variants"].index(lab.BASE_VARIANT)
        rel = z["hit_x"] - np.asarray(CENTRE)
        theta = np.arctan2(rel[:, 1], rel[:, 0])
        n = np.stack((np.cos(theta), np.sin(theta)), axis=1)
        gn = np.sum(z["hit_gx"][prod] * n, axis=1)
        for kind in pred:
            pred[kind].append(float(np.sum(gn * np.asarray(weight(kind, jnp.asarray(theta))))))
    print(f"{gate}: d J / d eps of the reflected particles' shift eps w n (one-sided), against "
          f"the adjoint's sum hit_gx . n w (production); a wall move delta shifts by 2 delta, "
          f"and the (central) switched FD sees the slope at eps -> 0")  # fmt: skip
    for kind in pred:
        print(f"  {kind}: adjoint {np.mean(pred[kind]):+.4f}")
        fd = {}
        for r in rows.values():
            for k, v in r.items():
                if k.startswith(f"fd_{kind}_"):
                    fd.setdefault(float(k.rsplit("_", 1)[1]), {})[r["seed"]] = v
        for eps in sorted(fd, reverse=True):
            print(f"    eps {eps:4.2f}: FD {_mean_se(list(fd[eps].values()))}")
        for e1, e2 in ((0.05, 0.1), (0.1, 0.2), (0.2, 0.4)):
            both = sorted(set(fd.get(e1, {})) & set(fd.get(e2, {})))
            if len(both) > 1:
                x = [(e2 * fd[e1][s] - e1 * fd[e2][s]) / (e2 - e1) for s in both]
                print(f"    eps -> 0, linear through {e1} / {e2}: {_mean_se(x)}")
        every = sorted(set.intersection(*(set(fd.get(e, {})) for e in (0.1, 0.2, 0.4))))
        if len(every) > 1:  # quadratic through the three (Lagrange weights at 0)
            x = [8 / 3 * fd[0.1][s] - 2 * fd[0.2][s] + fd[0.4][s] / 3 for s in every]
            print(f"    eps -> 0, quadratic through 0.1 / 0.2 / 0.4: {_mean_se(x)}")


# loo (2026-12-01): every route at once and each left out, one-sided at +h with the true move
LOO_ROUTES = ("vel", "shift", "slip", "vol")
LOO_H = 0.05
LOO_VARIANTS = (("comp", LOO_ROUTES), *((f"comp_no{r}", tuple(q for q in LOO_ROUTES if q != r))
                                        for r in LOO_ROUTES))  # fmt: skip


def run_loo_job(gate, cfg, parameter, seed_start, seeds, out, h=LOO_H):
    """Per seed, from the capture's start state: the nominal capture, the true move to
    ``R + h`` and the route composites at ``h`` (:data:`LOO_VARIANTS`, the body nominal),
    one-sided: ``fd_<name> = (J - J0) / h``."""
    p0 = float(EM.nominal(cfg, parameter))
    nominal = P.objects(cfg, parameter, p0)
    true = P.objects(cfg, parameter, p0 + h)
    vol = P.objects(cfg, parameter, p0, P.volonly_sets(cfg, parameter, p0)[h, 1])
    scale = float(nominal[0][2].fnum[0]) / (cfg["window"] * float(nominal[0][2].dt))
    done = set()
    if out.exists():
        done = {json.loads(line)["seed"] for line in out.read_text().splitlines()}
    todo = [s for s in seeds if s not in done]
    rows, states = {}, {}
    t0 = time.time()
    _PATCH.update(eps=0.0, kind="radius", routes=())
    jax.clear_caches()
    for seed in todo:
        key = jax.random.key(seed_start + seed)
        states[seed] = P.initial(cfg, parameter, p0, key, cfg["warmup"])
        j0 = capture(states[seed], nominal, key, cfg, scale)
        jt = capture(states[seed], true, key, cfg, scale)
        rows[seed] = {"gate": gate, "seed": seed, "h": h, "objective": j0, "j_true": jt,
                      "fd_true": (jt - j0) / h}  # fmt: skip
        print(f"  seed {seed}: start, nominal, true ({time.time() - t0:.0f}s)", flush=True)
    for name, routes in LOO_VARIANTS:
        _PATCH.update(eps=h, kind=name, routes=routes)
        jax.clear_caches()
        for seed in todo:
            key = jax.random.key(seed_start + seed)
            j = capture(states[seed], vol if "vol" in routes else nominal, key, cfg, scale)
            rows[seed][f"j_{name}"] = j
            rows[seed][f"fd_{name}"] = (j - rows[seed]["objective"]) / h
        print(f"  {name} ({time.time() - t0:.0f}s)", flush=True)
    _PATCH.update(eps=0.0, kind="radius", routes=())
    for seed in todo:
        rows[seed]["seconds_total"] = time.time() - t0
        with out.open("a") as fh:
            fh.write(json.dumps(rows[seed]) + "\n")


def report_loo(gate, prefix="loo"):
    rows = [json.loads(line) for p in sorted(VG.OUT_DIR.glob(f"{prefix}_{gate}_s*.jsonl"))
            for line in p.read_text().splitlines()]  # fmt: skip
    print(f"{gate}: {len(rows)} seeds, one-sided at +h {rows[0]['h']}: (J - J0) / h")
    def ms(x):  # noqa: E306
        x = np.asarray(x)
        return f"{x.mean():+.4f} +- {x.std(ddof=1) / len(x) ** 0.5:.4f}"
    print(f"  true move         {ms([r['fd_true'] for r in rows])}")
    print(f"  composite (all)   {ms([r['fd_comp'] for r in rows])}")
    print(f"  true - composite  {ms([r['fd_true'] - r['fd_comp'] for r in rows])}  (missing: the "
          f"routes' incompleteness)")  # fmt: skip
    for r_ in LOO_ROUTES:
        k = f"fd_comp_no{r_}"
        print(f"  route {r_:5s} in place (composite - without it) "
              f"{ms([r['fd_comp'] - r[k] for r in rows])}")  # fmt: skip


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gate", required=True)
    ap.add_argument("--seeds", type=int, nargs=2, help="first, end (exclusive)")
    ap.add_argument("--route", choices=tuple(ROUTES), default="shift")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="fnum x 16, 150 + 40 steps, *_smoke")
    args = ap.parse_args()
    if args.report and args.route == "loo25":
        return report_loo(args.gate, args.route)
    if args.report and args.route in ("vonly", "joint"):
        paths = VG.OUT_DIR.glob(f"{args.route}_{args.gate}_s*.jsonl")
        rows = [json.loads(line) for p in paths for line in p.read_text().splitlines()]
        for h in (0.0125, 0.00625):
            x = np.array([(r[f"j_{args.route}_{h}"] - r[f"j_{args.route}_{-h}"]) / (2*h) for r in rows])
            print(h, len(x), x.mean(), x.std(ddof=1) / np.sqrt(len(x)))
        return
    if args.report:
        reports = {"pre": report_pre, "vel": report_vel, "vslip": report_vslip, "loo": report_loo}
        return reports.get(args.route, report)(args.gate)
    cfg, parameter, _fd, seed_start, _rows = V.gate_config(args.gate)
    name = args.gate
    if args.smoke:
        cfg = {**cfg, "fnum_scale": 16.0 * cfg["fnum_scale"], "warmup": 150, "steps": 40,
               "window": 20}  # fmt: skip
        name = f"{args.gate}_smoke"
    VG.OUT_DIR.mkdir(exist_ok=True, parents=True)
    out = VG.OUT_DIR / f"{args.route}_{name}_s{args.seeds[0]}-{args.seeds[1]}.jsonl"
    if args.route in ("vonly", "loo25", "joint") and args.gate not in ("c10_spec_M3_kn02", "c10_spec_M032", "c10_spec"):
        ap.error("use a specular disk radius gate")
    if args.route in ("loo", "loo25"):
        h = 0.025 if args.route == "loo25" else LOO_H
        return run_loo_job(args.gate, cfg, parameter, seed_start, range(*args.seeds), out, h)
    run_job(args.gate, cfg, parameter, seed_start, range(*args.seeds), out, ROUTES[args.route])


if __name__ == "__main__":
    main()
