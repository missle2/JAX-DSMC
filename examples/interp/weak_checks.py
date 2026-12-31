"""Exact checks of the closed-form increments and the pooled fit (quadrature, invariants, identities).

    cd /tmp/chem/main_snap && python3 -m examples.interp.weak_checks

Each line prints the largest relative error and its limit; the run fails if one is exceeded.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np

from examples.interp import weak_backward, weak_ops, weak_pool
from jax_dsmc import cell_fit, ensemble_device
from jax_dsmc.collide import species_params
from jax_dsmc.collide.vss import collision_rate, scatter
from jax_dsmc.constants import K_BOLTZ
from jax_dsmc.state import GridSpec

POLY, DIM, ALPHA = "cubicv", 2, 1.4
BASIS = "cell:cubicv:adapt1.5:guard32:align0.9:both"
SP = species_params(*(jnp.array(a) for a in ([K_BOLTZ], [[0.7]], [[0.81]], [[1.0]], [[ALPHA]])))


def angles(n=400, m=8):
    """Nodes ``(u_chi, u_eps, weight)`` exact to rounding for cubics: ``cos chi`` is smooth in
    ``t = u^(1/alpha)``, ``du = alpha t^(alpha - 1) dt``."""
    x, w = np.polynomial.legendre.leggauss(n)
    s = 0.5 * (x + 1)  # t = s^5 tames t^(alpha - 1) at 0
    u, w = s ** (5 * ALPHA), 0.5 * w * 5 * ALPHA * s ** (5 * ALPHA - 1)
    e = (np.arange(m) + 0.5) / m
    u, e = np.meshgrid(u, e, indexing="ij")
    return jnp.asarray(u.ravel()), jnp.asarray(e.ravel()), jnp.asarray(np.repeat(w, m) / m)


def value(beta, x, v):
    return cell_fit.features(jnp.concatenate((x, v), axis=-1), POLY) @ beta


def pair_quadrature(beta, xi, vi, xj, vj):
    u, e, w = angles()
    a, b = jax.vmap(functools.partial(scatter, vi, vj, 0, 0, SP))(u, e)
    after = value(beta, jnp.broadcast_to(xi, (len(u), DIM)), a)
    after = after + value(beta, jnp.broadcast_to(xj, (len(u), DIM)), b)
    return jnp.sum(w * after) - value(beta, xi, vi) - value(beta, xj, vj), a, b, w


def draw(key, n):
    k = jax.random.split(key, 3)
    x, v = jax.random.normal(k[0], (n, DIM)), jax.random.normal(k[1], (n, 3))
    return x, v, jax.random.normal(k[2], (len(cell_fit.monomials(POLY, DIM)),))


def check_rows():
    """The all-partner increments of a cubic against angle quadrature of every pair."""
    x, v, beta = draw(jax.random.key(0), 6)
    w = collision_rate(v[:, None], v[None], 0, 0, SP) * (1.0 - jnp.eye(6))
    rows = weak_ops.increment_rows(v[None], w[None], weak_ops.kappa(ALPHA), POLY, DIM)[0]
    want = [sum(w[i, j] * pair_quadrature(beta, x[i], v[i], x[j], v[j])[0]
                for j in range(6) if j != i) for i in range(6)]  # fmt: skip
    return error(rows @ beta, jnp.stack(want))


def check_one_particle():
    """One outgoing particle alone (odd angular moments)."""
    x, v, beta = draw(jax.random.key(1), 2)
    _, a, b, w = pair_quadrature(beta, x[0], v[0], x[1], v[1])
    mid, half = 0.5 * (v[0] + v[1]), 0.5 * (v[0] - v[1])
    coef = (beta[0], *weak_ops.tensors(beta, POLY, DIM))
    m = weak_ops.cosine_moments(ALPHA)
    got = [weak_ops.scattered_mean(mid, s, coef, m) for s in (half, -half)]
    zero = jnp.zeros((len(w), DIM))
    return error(jnp.stack(got), jnp.stack([jnp.sum(w * value(beta, zero, p)) for p in (a, b)]))


def check_cap():
    """The two-sided average over isotropic angles against quadrature in the polar angle about
    the wall normal, split at the plane."""
    x, v, beta = draw(jax.random.key(2), 2)
    other = draw(jax.random.key(3), 2)[2]
    n, e1, e2 = (jnp.asarray(a) for a in ((0.6, 0.8, 0.0), (0.8, -0.6, 0.0), (0.0, 0.0, 1.0)))
    mid, r = 0.5 * (v[0] + v[1]), 0.5 * jnp.linalg.norm(v[0] - v[1])
    cut = jnp.clip(-(mid @ n) / r, -1, 1)
    gx, gw = np.polynomial.legendre.leggauss(8)
    phi = 2 * np.pi * np.arange(8) / 8
    total = 0.0
    for coef, lo, hi in ((beta, cut, 1.0), (other, -1.0, cut)):
        mu = 0.5 * (hi - lo) * gx + 0.5 * (hi + lo)
        w = jnp.repeat(0.5 * (hi - lo) * gw / 2 / 8, 8)
        mu, ph = (a.ravel() for a in jnp.meshgrid(mu, phi, indexing="ij"))
        s = jnp.sqrt(1 - mu**2)
        turn = r * (
            mu[:, None] * n + (s * np.cos(ph))[:, None] * e1 + (s * np.sin(ph))[:, None] * e2
        )
        for i in (0, 1):
            total += jnp.sum(w * value(coef, jnp.broadcast_to(x[i], (64, DIM)), mid + turn))
    parts, chi = [], []
    for coef in (beta, other):
        parts.append((jnp.zeros(3), coef[0], *weak_ops.tensors(coef, POLY, DIM)))
        chi.append(jnp.sum(value(coef, x, jnp.zeros((2, 3))) - coef[0]))
    return error(weak_ops.split_gain(v[0], v[1], n, *parts, chi), total)


def one_cell(key, count=60, places=80):
    x, v, _ = draw(key, places)
    live = jnp.arange(places) < count
    x = 0.5 + 0.2 * jnp.tanh(x)
    return x, v, live


def check_pool():
    """The pooled fit with one run is main's split fit."""
    x, v, live = one_cell(jax.random.key(4))
    lam = jnp.stack((jnp.sin(v[:, 0]) + (v[:, 1] > 0), v[:, 2] ** 3), axis=1)
    normal = jnp.broadcast_to(jnp.array([0.0, 1.0, 0.0]), v.shape)
    ids, scale = jnp.arange(80)[None], jnp.ones(5)
    split = ensemble_device._split_context(normal, ids, live[None], BASIS)
    tables = (x[None], v[None], live[None], lam[None])
    grid = GridSpec(jnp.zeros(2), jnp.ones(2), (1, 1))
    want = ensemble_device._field(tables, scale, BASIS, grid, split)
    run = functools.partial(weak_pool.field, scale=scale, basis=BASIS, split=split,
                            live=live[None], axis="runs")  # fmt: skip
    got = jax.vmap(lambda _, t: run(t), in_axes=(0, None), axis_name="runs")(jnp.zeros(1), tables)
    ask = functools.partial(cell_fit.evaluate, c=jnp.zeros(80, jnp.int32), q_x=x, q_v=1.5 * v,
                            scale=scale, basis=BASIS, q_normal=normal)  # fmt: skip
    return error(ask(jax.tree.map(lambda a: a[0], got)), ask(want))


def check_invariants(fit_noise):
    """Increments of a fitted collision invariant (0) and the pair symmetry of the cell sum:
    returned relative to the increments of a non-invariant."""
    x, v, live = one_cell(jax.random.key(5))
    odd = v[:, 0] * v[:, 1] + fit_noise * jax.random.normal(jax.random.key(6), (80,))
    lam = jnp.stack((3.0 + v[:, 0] - 0.7 * jnp.sum(v**2, axis=1), odd), axis=1)
    tables = (x[None], v[None], live[None], lam[None])
    field = cell_fit.fit(*tables, jnp.ones(5), BASIS)
    cells = weak_backward.Cells(jnp.arange(80)[None], live[None], *tables[:2], jnp.ones(1))
    inc = weak_backward.closed_form(field, cells, jnp.zeros(1, bool), jnp.ones(5), BASIS, SP,
                                    weak_backward.Method(guard=0.0))[0]  # fmt: skip
    return jnp.max(jnp.abs(inc[:, 0])) / jnp.max(jnp.abs(inc[:, 1]))


def _delta(key, method, x, v, live, lam):
    """One substep's increments without realised collisions, no surface, 8 partners."""
    n = len(live)
    ids, rank = jnp.arange(n)[None], jnp.arange(n)
    grid = GridSpec(jnp.zeros(2), jnp.ones(2), (1, 1))
    cell = jnp.where(live, 0, 1)
    out = weak_backward.substep(
        (lam, key), (v, v), x, ids, live[None], cell, rank, jnp.sum(live)[None],
        jnp.where(live, 0.01, 0.0), live, SP, jnp.ones(5), 32, BASIS.replace(":guard32", ""), n,
        8, None, None, grid, None, 0, method=method,
    )  # fmt: skip
    return out[1][1]


def check_sampled(shared, draws=4000):
    """Mean of the sampled increments over many draws against the closed form: the rms over the
    particles of (difference / standard error), minus 1 (0 if unbiased)."""
    x, v, live = one_cell(jax.random.key(7), 30, 32)
    lam = jnp.sin(v[:, 0] + 0.5 * v[:, 1]) * v[:, 1] + 0.1 * v[:, 2] ** 3
    lam = jnp.where(live, lam, 0.0)
    want = _delta(jax.random.key(0), weak_backward.Method(guard=0.0), x, v, live, lam)
    method = weak_backward.Method(pairs="sampled", shared=shared)
    run = functools.partial(_delta, method=method, x=x, v=v, live=live, lam=lam)
    got = jax.lax.map(run, jax.random.split(jax.random.key(1), draws), batch_size=200)
    se = jnp.std(got, axis=0) / draws**0.5
    z = jnp.where(live, (jnp.mean(got, axis=0) - want) / jnp.maximum(se, 1e-300), 0.0)
    jax.debug.print("   shared={s}: sd per particle {a:.3g}, of the cell sum {b:.3g}, sum {c:.3g}",
                    s=shared, a=jnp.sqrt(jnp.mean(jnp.var(got, axis=0)[:30])),
                    b=jnp.std(jnp.sum(got, axis=1)), c=jnp.sum(want))  # fmt: skip
    return jnp.sqrt(jnp.sum(z**2) / jnp.sum(live)) - 1.0


def error(got, want):
    return jnp.max(jnp.abs(got - want)) / jnp.max(jnp.abs(want))


CHECKS = {
    "all partners, all angles": (check_rows, 1e-9),
    "one outgoing particle": (check_one_particle, 1e-9),
    "two polynomials at a surface": (check_cap, 1e-12),
    "pooled fit, one run = main": (check_pool, 1e-9),
    "main's partners, mean": (functools.partial(check_sampled, False), 0.4),
    "shared partners, mean": (functools.partial(check_sampled, True), 0.4),
    "invariants": (functools.partial(check_invariants, 0.3), 1e-6),
}


def main():
    failed = []
    for name, (check, limit) in CHECKS.items():
        err = float(jax.jit(check)())
        print(f"{name:32s} {err:.2e}  (limit {limit:g})", flush=True)
        if not err <= limit:
            failed.append(name)
    if failed:
        raise SystemExit(f"FAILED: {failed}")


if __name__ == "__main__":
    main()
