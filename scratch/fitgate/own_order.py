"""The collision-order term from the slots' own increments, recorded inside a reference_gate run.

  own = sum_hits c w / (|v_n| dt) - sum_{about to hit} c w / (|v_n| dt)

c = dt L* lam of the slot itself (the run's own backward), no fit; ``own_wall`` extrapolates both
sums to the wall (weights 4 - 6 u, u the time from the wall over dt).  Recorded for the five
controls beside the fitted (``fit``) and virtual-partner (``wall``) forms, and for the side control
with slip_diffuse.py's clipped weights (``side_clip``).  Disk only.
"""

import jax
import jax.numpy as jnp
import numpy as np

from jax_dsmc import shape

CENTRE, RADIUS = (5.0, 5.0), 3.0
CONTROLS = ("radius", "mode2", "mode2s", "bump_nose", "bump_side")
# amplitude of the forward test's flips (m of wall motion); other gates record at DEFAULT_EPS
EPS = {"c10_hot_m2": 0.04, "c25_diff_m2": 0.02, "c10_diff_M3_kn02": 0.12}
DEFAULT_EPS = 0.04
ORIGINAL = {"order_jump": shape.order_jump, "order_jump_wall": shape.order_jump_wall}
STATE = {}
RECORDS, WALL = [], []


def clipped(ny, inverse, eps):
    """Flip probability ``min(1, eps w / (|v_n| dt))``, ``w = sin^4 theta``."""
    return jnp.minimum(1.0, eps * ny**4 * inverse)


def weights(n, inverse):
    """``f64[6, N]``: the controls' and the clipped side's weights over ``|v_n| dt``."""
    x, y = n[:, 0], n[:, 1]
    basis = jnp.stack([jnp.ones_like(x), x * x - y * y, 2 * x * y, jnp.maximum(-x, 0.0) ** 4, y**4])
    eps = STATE["eps"]
    return jnp.concatenate([basis * inverse, clipped(y, inverse, eps)[None] / eps])


def begin(cfg, gate, inner=None):
    """Settings of the coming run; ``inner`` replaces ``shape.order_jump`` underneath."""
    RECORDS.clear()
    WALL.clear()
    STATE.update(dt=cfg["dt"], grazing=cfg["grazing"], eps=EPS.get(gate, DEFAULT_EPS),
                 inner=inner or ORIGINAL["order_jump"])  # fmt: skip


def _inverse(v_in, n):
    """``1 / (|v_n| dt)`` with production's grazing floor."""
    floor = STATE["grazing"] * jnp.linalg.norm(v_in[:, :2], axis=1)
    return 1.0 / (jnp.maximum(-jnp.sum(v_in[:, :2] * n, axis=1), floor) * STATE["dt"])


def _hits(events, survivors):
    split = shape.as_split(events)
    head = split.head
    slots, _ = shape.lane_slots((head.face[0] >= 4) & survivors, split.slot.shape[0])
    used = slots >= 0
    q = jnp.where(used, slots, 0)
    n = head.normal[0][q][:, :2]
    w = jnp.where(used, weights(n, _inverse(head.v_in[0][q], n)), 0.0)
    return q, w, 1.0 - head.time[0][q] / STATE["dt"], used


def about_to_hit(x, v, alive, dt):
    """``(sel, normal, u)``: the slots whose straight flight meets the disk in the next move."""
    p, d = x - jnp.asarray(CENTRE), v[:, :2]
    a, b = jnp.sum(d * d, axis=1), jnp.sum(p * d, axis=1)
    disc = b * b - a * (jnp.sum(p * p, axis=1) - RADIUS**2)
    ok = alive & (disc > 0.0) & (b < 0.0)
    t = (-b - jnp.sqrt(jnp.where(ok, disc, 0.0))) / jnp.where(ok, a, 1.0)
    ok = ok & (t >= 0.0) & (t < dt)
    n = p + jnp.where(ok, t, 0.0)[:, None] * d
    return ok, n / jnp.linalg.norm(n, axis=1, keepdims=True), jnp.where(ok, t / dt, 0.0)


def _store(sums, counts):
    RECORDS.append((np.asarray(sums).copy(), np.asarray(counts).copy()))


def _store_wall(sums):
    WALL.append(np.asarray(sums).copy())


def order_jump(events, survivors, rec_k, coll_k, *args, **kw):
    jump = STATE["inner"](events, survivors, rec_k, coll_k, *args, **kw)
    c = coll_k.astype(jnp.float64)
    q, w_out, left, used = _hits(events, survivors)
    sel, n, u = about_to_hit(rec_k.x, rec_k.v, rec_k.alive, STATE["dt"])
    w_in = jnp.where(sel, weights(n, _inverse(rec_k.v, n)), 0.0)
    c_in = jnp.where(sel, c, 0.0)
    sums = jnp.stack([w_out @ c[q], w_in @ c_in, w_out @ ((4 - 6 * left) * c[q]),
                      w_in @ ((4 - 6 * u) * c_in), -(w_out @ jump[q])])  # fmt: skip
    jax.debug.callback(_store, sums, jnp.stack([used.sum(), sel.sum()]), ordered=True)
    return jump


def order_jump_wall(events, survivors, *args, probe=None, **kw):
    out = ORIGINAL["order_jump_wall"](events, survivors, *args, probe=probe, **kw)
    if not probe:
        q, w, _, _ = _hits(events, survivors)
        jax.debug.callback(_store_wall, -(w @ out[0][q]), ordered=True)
    return out


def finish(steps, fitted):
    """The run's sums by control; ``fitted`` production's stored ``order_alt`` (a check)."""
    jax.effects_barrier()
    if len(RECORDS) != steps:
        raise RuntimeError(f"expected one own-order record per step, got {len(RECORDS)}")
    if WALL and len(WALL) != steps:
        raise RuntimeError(f"expected one wall-order record per step, got {len(WALL)}")
    total = np.sum([r[0] for r in RECORDS], axis=0)
    hits, coming = np.sum([r[1] for r in RECORDS], axis=0)
    forms = {"own": total[0] - total[1], "own_wall": total[2] - total[3], "fit": total[4]}
    if WALL:
        forms["wall"] = np.sum(WALL, axis=0)
    forms |= {"out": total[0], "in": total[1]}
    np.testing.assert_allclose(forms["fit"][:5], fitted, rtol=1e-4, atol=1e-6)
    RECORDS.clear()
    WALL.clear()
    return {
        "hits": int(hits),
        "about_to_hit": int(coming),
        "eps": STATE["eps"],
        "controls": {k: dict(zip(CONTROLS, v[:5].tolist(), strict=True)) for k, v in forms.items()},
        "side_clip": {k: float(v[5]) for k, v in forms.items() if k not in ("in", "out")},
    }
