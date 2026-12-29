"""Manufactured one-collision contributions on a frozen sphere. No trajectory evolution.
Run with PYTHONPATH=. JAX_PLATFORMS=cpu from repository root.
"""

import argparse
import numpy as np
import jax
import jax.numpy as jnp
from sphere_null import cloud
from examples import ensemble_mesh as em
from jax_dsmc import cell_fit, ensemble_device as ed, shape
from jax_dsmc.ensemble_backward import CELL_BASIS

jax.config.update("jax_enable_x64", True)


def dot(x, y):
    return (x * y).sum(1)


def emission(rng, n, sigma):
    z = rng.normal(size=n.shape)
    return sigma * (z + (rng.rayleigh(size=len(z)) - dot(z, n))[:, None] * n)


def rays(x, v):
    speed = np.linalg.norm(v, axis=1)
    d = v / speed[:, None]
    t = -dot(x, d)
    foot = x + t[:, None] * d
    disc = 1 - dot(foot, foot)
    s = t - np.sqrt(disc.clip(0))
    return speed, np.where((disc > 0) & (t > 0), s.clip(0), np.inf), x + s[:, None] * d


def run(seed, partners, law):
    (
        rng,
        x,
        v,
        n,
        lo,
        dx,
        vol,
        count,
        cells,
        r,
        rows,
        k,
        i,
        table,
        valid,
        sp,
        sigma,
        cw,
        scale,
        normals,
        ctx,
    ) = cloud("spherediff_f4", 8, seed)
    dt = 2.5e-5
    fnum = 5e-4 * 4 / 8 * em.knudsen_density(dict(case="sphere_long", knudsen=0.5))
    unit = fnum * float(sp.mass[0]) / dt
    U = 10 * np.sqrt(5 / 3) * sigma
    speed, dist, wall = rays(x, v)
    hits = np.flatnonzero(dist < speed * dt)
    cell_id = np.ravel_multi_index(((wall[hits] - lo) / dx).astype(int).T, tuple(n))
    good = np.isin(cell_id, cells)
    h = hits[good]
    hr = np.searchsorted(cells, cell_id[good])
    nw, vin = wall[h], v[h]
    vn = np.maximum(-dot(nw, vin), 0.01 * speed[h])
    mu = nw[:, 0]
    control = unit * np.stack([mu**2, 1 - mu**2, mu], 0) / (vn * dt)
    print(
        "hits",
        len(h),
        "of",
        len(hits),
        "mean impulse drag",
        unit * (vin[:, 0] - cw * mu).sum(),
        flush=True,
    )

    # Manufactured continuation at fixed x: B(x,v)=a(x)+b(x) v_x.
    # The conditional mean of impulse+B(x,v_out) is B(x,v)+(1-b)*impulse.
    # Model a future hit with the reference's finite distance taper.
    def background(p):
        radius = np.linalg.norm(p, axis=1)
        angle = p[:, 0] / radius
        layer = np.exp(-(radius - 1).clip(0) / 0.25)
        a = U * (0.25 - 0.45 * angle) * layer
        if law == "zero":
            return 0 * a, 0 * a
        if law == "constant":
            return 0 * a, 0 * a - 0.27
        return a, layer * (-0.27 if law == "layer" else 0.27) * (1 - 0.6 * angle)

    a, b = background(x[i])
    miss = ~np.isfinite(dist[i])
    vx = v[i, 0][miss]
    du = vx - vx.mean()
    beta = du @ (a[miss] + b[miss] * vx) / (du @ du)
    # Columns use unmodified reference, global momentum projection, exact
    # local jump amplitude. Restore the momentum at each query.
    proj = np.array([0, beta, 0])

    def values(p, u):
        speed, s, normal = rays(p, u)
        a, b = background(p)
        impulse = np.clip(2 * (1 - (s - speed * dt).clip(0) / 0.4), 0, 1) * (
            u[:, 0] - cw * normal[:, 0]
        )
        exact = a + b * u[:, 0] + (1 - b) * impulse
        reference = (1 - proj) * impulse[:, None] + u[:, 0, None] * proj
        reference[:, 2] = (1 - b) * impulse
        return exact, reference, s < speed * dt, normal

    exact, ref, imminent, _ = values(x[i], v[i])
    keep = valid.copy()
    keep[r, k] &= ~imminent
    target = np.zeros((*table.shape, 3))
    target[r, k] = exact[:, None] - ref
    field = cell_fit.fit_split(
        jnp.asarray(x[table]),
        jnp.asarray(v[table]),
        jnp.asarray(keep),
        jnp.asarray(target),
        *ctx,
        scale,
        CELL_BASIS,
    )

    @jax.jit
    def evaluate(field, row, p, u):
        return cell_fit.evaluate(
            field, row, p, u, scale, CELL_BASIS, q_normal=p / jnp.linalg.norm(p, axis=1)[:, None]
        )

    def query(row, p, u):
        exact, ref, now, normal = values(p, u)
        # The continuation is affine in velocity. For the immediate hit,
        # evaluate at the mean outgoing velocity at fixed p, then pay the
        # impulse. This is exact for the manufactured continuation, and
        # approximates the mapped fit (which in production samples a draw).
        u = np.where(now[:, None], cw * normal, u)
        ref[now] = (
            exact[now, None]
            - background(p[now])[0][:, None]
            - background(p[now])[1][:, None] * u[now, 0, None]
            + u[now, 0, None] * proj
        )
        fit = ref + np.asarray(evaluate(field, jnp.asarray(row), jnp.asarray(p), jnp.asarray(u)))
        return np.column_stack([exact, fit])

    pair = jax.jit(jax.vmap(ed._pair_kernel, in_axes=(0, 0, 0, 0, None)))
    pre = query(r, x[i], v[i])
    rate = dt * fnum * (count[rows] - 1) / vol[rows]
    source = np.zeros((len(i), 4))
    offset = np.cumsum(count[cells]) - count[cells]
    # At each slot form dt L* on the same collision draws in all columns.
    for _ in range(partners):
        jk = (k + 1 + (rng.random(len(i)) * (count[rows] - 1)).astype(int)) % count[rows]
        j = table[r, jk]
        q, vi, vj = map(np.asarray, pair(v[i], v[j], rng.random(len(i)), rng.random(len(i)), sp))
        source += (q * rate / partners)[:, None] * (
            query(r, x[i], vi) + query(r, x[j], vj) - pre - pre[offset[r] + jk]
        )
    increments = np.zeros((*table.shape, 4))
    increments[r, k] = source
    tables = tuple(map(jnp.asarray, (x[table], v[table], valid, increments)))

    @jax.jit
    def guard(u, direction):
        return ed.cell_query(
            tables,
            jnp.asarray(hr),
            jnp.asarray(nw),
            u,
            scale,
            32,
            shape.ORDER_GUARD["basis"],
            512,
            direction=direction,
        )

    ci_fit = np.asarray(guard(vin, -nw))
    # Independent thermal draws. Evaluate both wall limits using identical
    # partners. Compute a reference at the wall using the known continuation.
    out = {}
    rep = 32
    rr = np.tile(hr, rep)
    normal = np.tile(nw, (rep, 1))
    v_in = np.tile(vin, (rep, 1))
    v_out = emission(rng, normal, sigma)
    co_fit = np.mean([np.asarray(guard(vo, nw)) for vo in v_out.reshape(rep, -1, 3)], 0)
    # A tagged particle at the wall is inserted into the snapshot. Exclude
    # its own slot if already resident, including in the pair-count factor.
    ids = table[rr]
    selfmask = valid[rr] & (ids == np.tile(h, rep)[:, None])
    resident = selfmask.any(1)
    avail = count[cells[rr]] - resident
    rank = (rng.random(len(rr)) * avail).astype(int)
    rank += resident & (rank >= selfmask.argmax(1))
    j = ids[np.arange(len(rr)), rank]
    weight = dt * fnum * avail / vol[cells[rr]]
    chi, eps = rng.random((2, len(rr)))
    pre_j = query(rr, x[j], v[j])

    def wall_increment(vel, p=normal):
        q, vi, vj = map(np.asarray, pair(vel, v[j], chi, eps, sp))
        delta = query(rr, p, vi) + query(rr, x[j], vj) - query(rr, p, vel) - pre_j
        return (q * weight)[:, None] * delta

    ci, co = wall_increment(v_in), wall_increment(v_out)
    # Freeze partner distribution to separate displacement from cell changes.
    flight = np.tile(dt - dist[h] / speed[h], rep)
    endpoint = normal + flight[:, None] * v_out
    end_co = wall_increment(v_out, endpoint)
    parallel = dot(v_in, v_out) / dot(v_out, v_out)

    def mean(y):
        return y.reshape(rep, len(h), 4).mean(0)

    order = mean(co - ci)
    position = mean((parallel - 1)[:, None] * co)
    guarded = co_fit - ci_fit

    def add(name, array):
        out[name] = control @ array

    displacement = mean((parallel - 1)[:, None] * (co - end_co))
    add("endpoint_to_wall_exact", displacement[:, 0])
    add("endpoint_to_wall_fit", displacement[:, 1])
    add("order_exact", order[:, 0])
    add("position_exact", position[:, 0])
    add("order_guard", guarded[:, 1])
    add("position_error", position[:, 1] - position[:, 0])
    add("order_error", guarded[:, 1] - order[:, 0])
    add("cin_error", mean(ci)[:, 0] - ci_fit[:, 1])
    add("cout_error", co_fit[:, 1] - mean(co)[:, 0])
    add("guard_only", guarded[:, 0] - order[:, 0])
    add("couple_out", mean(co)[:, 1] - co_fit[:, 1])
    add("couple_both", order[:, 1] - guarded[:, 1])
    add("base_error", (position + guarded)[:, 1] - (position + order)[:, 0])
    for key, l in [("projection", 2), ("jump", 3)]:
        add(key, (position + guarded)[:, l] - (position + guarded)[:, 1])
        add(key + "_coupled", (position + order)[:, l] - (position + guarded)[:, 1])
    print("law", law, "beta", beta, "pole, side, shift", flush=True)
    for key, y in out.items():
        print(key, *np.round(y, 5), flush=True)
    if law == "zero":
        np.testing.assert_allclose(out["position_error"], 0, atol=1e-8)
        np.testing.assert_allclose(out["base_error"] + out["couple_both"], 0, atol=1e-8)
    if law == "constant":
        np.testing.assert_allclose(out["base_error"] + out["projection_coupled"], 0, atol=1e-8)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--partners", type=int, default=8)
    parser.add_argument("--law", choices=["layer", "reverse", "constant", "zero"], default="layer")
    args = parser.parse_args()
    run(args.seed, args.partners, args.law)
