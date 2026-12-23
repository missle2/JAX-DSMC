"""Synthetic bed for the 3-D wall slope: a collisionless Mach 10 stream over a gate body at the
gate's cell size, step and particle density, stepped with the solver's own hit search.

The value of a state is its future streamwise impulse, so what a hit's displacement carries into
LATER hits, d lam . (dx, dv), is known exactly by differentiating the trajectory.  Beside it the
same sum from production's wall-frame fit (``shape.frame_gradients``), without and with the
next-hit reference.  Units: the body's drag J, as d ln J of the coefficient direction.

    bash ../run_locked.sh gpu env PYTHONPATH=.:scratch/fitgate python3 scratch/fitgate/nose_bed.py
"""

import argparse
import dataclasses
import functools
import time

import jax
import jax.numpy as jnp
import numpy as np
from level_beam import DISC, S, body_of, rays, trace
from level_gate import directions
from examples.mesh import forward as F
from jax_dsmc import shape
from jax_dsmc.grid import GridSpec
from jax_dsmc.mesh import cut, flight
from jax_dsmc.mesh import levelset as ls

DT, SIGMA = 2.5e-5, 238.4
C = SIGMA * np.sqrt(2.0)
U = S * C
FRONT = {"sphere": -1.8, "drag": -3.4, "ldfl": -3.4}  # the gas the fits see: 2 m from here
NAMES = ("expand", "stretch")


def fly(coef, body, x, v, duration, tries):
    """Ballistic flight with specular bounces: state, impulse, hits, last normal."""
    b = dataclasses.replace(body, coef=coef)
    speed = jnp.linalg.norm(v, axis=1)
    left = jnp.full(len(x), duration)
    reach = 0.9 * b.reach / speed

    def step(c, _):
        x, v, left, pay, hits, normal = c
        seg = jnp.minimum(left, reach)
        t = ls.hit_body(x, v, b, seg)
        hit = t < seg
        t = jnp.where(hit, t, seg)
        x = x + t[:, None] * v
        n = ls.normal(b, x)
        out = v - 2 * (v * n).sum(1, keepdims=True) * n
        pay = pay + jnp.where(hit, (v - out)[:, 0], 0.0)
        v = jnp.where(hit[:, None], out, v)
        return (x, v, left - t, pay, hits + hit, jnp.where(hit[:, None], n, normal)), None

    zero = jnp.zeros(len(x))
    out, _ = jax.lax.scan(step, (x, v, left, zero, zero, jnp.zeros_like(x)), None, length=tries)
    return out


@functools.partial(jax.jit, static_argnames=("tries",))
def advance(x, v, body, duration, tries):
    out = fly(body.coef, body, x, v, duration, tries)
    return out[0], out[1]


@functools.partial(jax.jit, static_argnames=("npc", "room"))
def one_step(x, v, body, w, grid, mesh, surfaces, box, npc, room):
    """A step of the stream, then the carried sums of its hits, exact and fitted."""
    moved = functools.partial(fly, body=body, x=x, v=v, duration=DT, tries=4)
    (x1, v1, _, _, hits, normal) = moved(body.coef)
    inside = jnp.all((x1 > box[0]) & (x1 < box[1]), axis=1)
    rows = jnp.nonzero(inside, size=room, fill_value=len(x))[0]
    alive = rows < len(x)
    q = jnp.minimum(rows, len(x) - 1)
    p, u, n = x1[q], v1[q], normal[q]
    p = jnp.where(alive[:, None], p, box[0])
    ahead = functools.partial(fly, body.coef, body, duration=30 * DT, tries=8)
    lam, later = ahead(x=p, v=u)[3:5]
    hit = alive & (hits[q] > 0)
    queries = jnp.nonzero(hit, size=64, fill_value=-1)[0]
    scale = jnp.concatenate(((grid.hi - grid.lo) / jnp.asarray(grid.n), jnp.full(3, SIGMA)))
    slopes = []
    for surface in (None, *surfaces):
        fit = shape.frame_gradients
        if surface is not None:
            ahead_ref = flight.Flight(surface, 0, True)
            fit = functools.partial(shape.flight_frame_gradients, ahead_ref)
        gx, gv, lost = fit(
            p, u, alive, lam, grid, mesh, npc, scale, 0,
            "cell:cubic:adapt1.5:guard32:pool1:slope32:weight_ridge", 4096, n, 1, None,
            queries=queries, halfspace=0.25, compact=True,
        )  # fmt: skip
        slopes.append((shape.along_flight(gx, u, jnp.zeros(room)), gv))
    out = []
    for wk in w:
        _, tangent = jax.jvp(moved, (body.coef,), (wk,))
        dx, dv = tangent[0][q], tangent[1][q]
        exact = jax.jvp(lambda a, b: ahead(x=a, v=b)[3], (p, u), (dx, dv))[1]
        sums = [exact] + [(gx * dx).sum(1) + (gv * dv).sum(1) for gx, gv in slopes]
        out.append(jnp.stack([jnp.where(hit, s, 0.0) for s in sums]))
    return x1, v1, jnp.stack(out), hit & (later > 0), hit, alive.sum(), lost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=("sphere", "drag", "ldfl"), nargs="?", default="drag")
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--per-cell", type=float, default=8.0)
    ap.add_argument("--radii", type=float, nargs="+", default=[0.4, 0.8])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    body = dataclasses.replace(body_of(a.case), grazing=0.01)
    case = F.CASES["sphere_long"]
    grid = GridSpec(
        lo=jnp.array(case["lo"]), hi=jnp.array(case["hi"]), n=case["n"], volume=jnp.zeros(0),
        **({"transverse": 1.0} if "transverse" in GridSpec.__dataclass_fields__ else {}),
    )  # fmt: skip
    mesh = cut.build_mesh(body, grid, radius=1)
    x, d, sp = rays(jax.random.key(5), 32768)
    beam = float(trace(body.coef, body, x, d, sp)[0].mean()) * np.pi * DISC**2 * C**2
    density = a.per_cell / 0.008
    J = beam * density * DT  # impulse per step on the whole body
    cot = jnp.zeros((400, 3, 2)).at[:, 0, 0].set(1.0)
    surfaces = tuple(
        flight.Surface(body, ls.free_path(body), grid.lo, grid.hi, DT, cot, 1.0, 1.0, r)
        for r in a.radii
    )
    w = jnp.stack([directions(body)[k] for k in NAMES])
    span = U * DT * a.steps + 3.0
    front = FRONT[a.case]
    box = (jnp.array([front, -1.0, -1.0]), jnp.array([front + 2.0, 1.0, 1.0]))
    lo = np.array([front - span, -1.7, -1.7])
    size = np.array([front + 2.0, 1.7, 1.7]) - lo
    n = int(density * size.prod())
    room = int(density * 8.0 * 1.3)
    rows, events, t0 = [], [], time.time()
    for c in range(a.chunks):
        k1, k2 = jax.random.split(jax.random.key(1000 * a.seed + c))
        v = jnp.array([U, 0.0, 0.0]) + SIGMA * jax.random.normal(k2, (n, 3))
        # uniform at -T, so the nose region holds the stream and what it has reflected
        x = jnp.asarray(lo) + jnp.asarray(size) * jax.random.uniform(k1, (n, 3))
        x = jnp.where((ls.value(body, x) < 0.02)[:, None], x - jnp.array([4.0, 0, 0]), x)
        x, v = advance(x, v, body, 3.0 / U, 14)
        for _ in range(a.steps):
            x, v, s, again, hit, alive, lost = one_step(
                x, v, body, w, grid, mesh, surfaces, box, 48, room
            )
            assert int(alive) < room and float(lost) == 0
            s, again = np.asarray(s) / J, np.asarray(again)
            events.append(s[:, :, again])
            rows.append([hit.sum(), again.sum(), *s.sum(2).ravel(), *s[:, :, again].sum(2).ravel()])
    r = np.array(rows, float)
    tag = f"scratch/fitgate/out/nose_{a.case}_{a.per_cell:g}_{a.seed}.npz"
    np.savez(tag, rows=r, events=np.concatenate(events, 2), radii=a.radii)
    m, se = r.mean(0), r.std(0, ddof=1) / len(r) ** 0.5
    k = 2 + len(a.radii)
    label = ["exact", "production fit", *(f"with next hit, {q} m" for q in a.radii)]
    print(f"{a.case} {a.per_cell}/cell, {len(r)} steps, {time.time() - t0:.0f}s: hits/step {m[0]:.1f}, hitting again {m[1]:.2f}")  # fmt: skip
    for j, name in enumerate(NAMES):
        for i, t in enumerate(label):
            g = 2 + j * k + i
            e = r[:, g] - r[:, 2 + j * k]
            print(f"  {name:8s}{t:22s}{m[g]:+.3f}+-{se[g]:.3f}   minus exact {e.mean():+.3f}+-{e.std(ddof=1) / len(e) ** 0.5:.3f}"
                  f"   hitting again {m[g + 2 * k]:+.3f}, others {m[g] - m[g + 2 * k]:+.3f}")  # fmt: skip


if __name__ == "__main__":
    main()
