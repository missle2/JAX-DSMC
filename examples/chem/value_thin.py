"""Value fields fitted to a thinned part of the carried values of an inert flow (disk dumps).

A random part of the particles plays a scarce species ``X`` next to the bulk ``B``.  Both have the same
law and value here, so the majority reference is right by construction; to see what a wrong one
costs, a known difference of ``shift`` standard deviations can be added to the values of ``X``.

The carried values are noisy, so nothing is scored on the nodes of a fit.  Seeds ``a`` and ``b``
each give a fit; a third seed ``h`` gives the states at which they are compared; the others, not
thinned, give the field ``T`` taken as the truth.  With ``e_a = f_a - T`` the mean of ``e_a e_b`` is the
squared bias (plus the variance of ``T``, which is printed) and that of ``e_a^2`` less it the variance.

* value: rms over the states of ``h``, over the standard deviation of ``T``;
* increment: the same for ``f(v_i') + T(v_j') - f(v_i) - T(v_j)`` of random collisions ``i, j`` of the cell;
* gradient: the sum of ``q`` times that increment over the pairs, a collision-rate gradient of the
  scarce species: ratio to the one of ``T``, with the standard error over seeds.

Cells within ``gap`` cells of the body are left out: there the wall map answers part of the states.
Not tested: species differences other than ``shift``, reactions, own history (no realised pairs).
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jax_dsmc.chem import fields
from jax_dsmc.chem.energy import Internal
from jax_dsmc.chem.tables import SpeciesData, build_species
from jax_dsmc.chem.value import Points
from jax_dsmc.collide.vss import collision_rate, scatter
from jax_dsmc.constants import K_BOLTZ
from jax_dsmc.state import GridSpec

ARGON = 6.63e-26
GRID = GridSpec(jnp.zeros(2), jnp.full(2, 10.0), (20, 20), jnp.float64(1.0))
FORMS = {"F": "none", "R": "majority"}


def table():
    one, none = jnp.ones(2), jnp.zeros((2, 1))
    return build_species(SpeciesData(
        ARGON * one, 4.11e-10 * one, 0.81 * one, 273.0 * one, one, none[:, 0], none, none,
        *(0.0 * one,) * 4, jnp.zeros((4, 2, 2)), ("B", "X"), (0, 0), (0, 0),
    ))  # fmt: skip


def load(prefix, seeds, steps, gap):
    """Per (seed, step): ``(x, v, lam)`` of the particles away from the body."""
    out = {}
    for seed in seeds:
        with np.load(f"{prefix}_s{seed}.npz") as z:
            step, x, v, lam = (z[k] for k in ("node_step", "node_x", "node_v", "node_lam"))
        far = np.hypot(x[:, 0] - 5.0, x[:, 1] - 5.0) > 1.5 + 0.5 * gap
        for k in steps:
            keep = (step == k) & far
            out[seed, k] = tuple(np.asarray(a[keep], np.float64) for a in (x, v, lam))
    return out


def _points(x, v, species):
    cell = jnp.floor(x / 0.5).astype(jnp.int32)
    zero = jnp.zeros(x.shape[0])
    return Points(cell[:, 0] * 20 + cell[:, 1], species, x, v, Internal(zero, zero))


def _difference(points, shift):
    """The known species difference: smooth, neither a polynomial nor a constant."""
    w = points.v / jnp.sqrt(2 * K_BOLTZ * 300.0 / ARGON)
    return shift * (1.0 + jnp.tanh(w[:, 1]) + jnp.exp(-0.5 * jnp.sum(w**2, axis=1)))[:, None]


@functools.partial(jax.jit, static_argnames="cfg")
def fitted(cfg, t, x, v, lam, species, shift):
    nodes = _points(x, v, species)
    lam = lam[:, None] + _difference(nodes, shift) * (species == 1)[:, None]
    lay = fields.plan(cfg, t, GRID, nodes, species >= 0)
    return fields.fit(cfg, t, GRID, lay, nodes, species >= 0, lam)


@jax.jit
def compare(f_a, f_b, truth, x, v, partner, u, shift):
    """Mean products of the errors of two fits: ``(value, increment, gradients)``."""
    t = table()
    zero = jnp.zeros(x.shape[0], jnp.int32)
    w, other = jax.vmap(functools.partial(scatter, isp=0, jsp=0, sp=t.vss))(
        v, v[partner], u_chi=u[:, 0], u_eps=u[:, 1]
    )
    q = jax.vmap(functools.partial(collision_rate, isp=0, jsp=0, sp=t.vss))(v, v[partner])
    before, after = _points(x, v, zero + 1), _points(x, w, zero + 1)
    bulk = truth.value(_points(x, other, zero)) - truth.value(_points(x, v[partner], zero))
    exact = [truth.value(p._replace(species=zero)) + _difference(p, shift) for p in (before, after)]
    rows = [(f.value(before), f.value(after)) for f in (f_a, f_b)]
    value = [r[0] - exact[0] for r in rows]
    step = [r[1] - r[0] - (exact[1] - exact[0]) for r in rows]
    total = exact[1] - exact[0] + bulk
    sums = [jnp.mean(q[:, None] * (total + s)) for s in step]
    return (
        jnp.stack([jnp.mean(value[0] ** 2), jnp.mean(value[0] * value[1]), jnp.var(exact[0])]),
        jnp.stack([jnp.mean(step[0] ** 2), jnp.mean(step[0] * step[1]), jnp.mean(total**2)]),
        jnp.stack([*sums, jnp.mean(q[:, None] * total)]),
    )


def _pad(a, n):
    return np.pad(a[:n], [(0, max(0, n - len(a)))] + [(0, 0)] * (a.ndim - 1))


def _fit_seed(cfg, t, rows, rng, fraction, keep, size, shift):
    x, v, lam = (np.concatenate(a) for a in zip(*rows, strict=True))
    n = len(x)
    species = np.where(rng.random(n) < fraction, 1, 0)
    species = np.where(rng.random(n) < keep, species, -1).astype(np.int32)
    species = np.pad(species[:size], (0, max(0, size - n)), constant_values=-1)
    args = (jnp.asarray(_pad(a, size)) for a in (x, v, lam))
    return fitted(cfg, t, *args, jnp.asarray(species), shift)


def _partners(rng, x):
    """A random other particle of the cell of every particle (itself if alone)."""
    cell = np.floor(x / 0.5).astype(int) @ [20, 1]
    order = np.lexsort((rng.random(len(x)), cell))
    c = cell[order]
    following = np.roll(order, -1)
    first = np.maximum.accumulate(np.where(np.r_[True, c[1:] != c[:-1]], np.arange(len(c)), 0))
    last = np.r_[c[1:] != c[:-1], True]
    out = np.empty(len(x), int)
    out[order] = np.where(last, order[first], following)
    return out


def run(cfg_of, prefix, seeds, steps, fractions, keep, shift_sd, gap=2, queries=4096):
    """Rows of the table: one per fraction and formulation."""
    data, t = load(prefix, seeds, steps, gap), table()
    size = max(len(r[0]) for r in data.values())
    sd = float(np.mean([r[2].std() for r in data.values()]))
    data = {k: (x, v, lam / sd) for k, (x, v, lam) in data.items()}
    truth_cfg = cfg_of("none")
    out = []
    sums = {}
    for i, a in enumerate(seeds):
        b, h = seeds[(i + 1) % len(seeds)], seeds[(i + 2) % len(seeds)]
        rest = [s for s in seeds if s not in (a, b, h)]
        for k in steps:
            rng = np.random.default_rng((a, k))
            truth = _fit_seed(truth_cfg, t, [data[s, k] for s in rest], rng, 0.0, 1.0,
                              size * len(rest), 0.0)  # fmt: skip
            x, v, _ = data[h, k]
            pick = rng.permutation(len(x))[:queries]
            x, v = x[pick], v[pick]
            pairs = _partners(rng, x)
            states = tuple(_pad(z, queries) for z in (x, v, pairs))
            if len(x) < queries:  # repeat states instead of inventing empty ones
                at = np.arange(queries) % len(x)
                states = (x[at], v[at], pairs[at])
            u = rng.random((queries, 2))
            for f in fractions:
                for name, form in FORMS.items():
                    draw = np.random.default_rng((a, k, 7))
                    fits = [_fit_seed(cfg_of(form), t, [data[s, k]], draw, f, keep, size, shift_sd)
                            for s in (a, b)]  # fmt: skip
                    got = compare(*fits, truth, *map(jnp.asarray, (*states, u)), shift_sd)
                    sums.setdefault((f, name), []).append([np.asarray(g) for g in got])
    for (f, name), rows in sums.items():
        value, step, grad = (np.array([r[i] for r in rows]) for i in range(3))
        per_seed = grad.reshape(len(seeds), len(steps), 3).mean(1)
        ratio = 0.5 * (per_seed[:, 0] + per_seed[:, 1]) / per_seed[:, 2].mean()
        exact = per_seed[:, 2] / per_seed[:, 2].mean()
        out.append({
            "fraction": f, "form": name, "per_cell": f * keep * size / 370.0,
            **_split(value, "value"), **_split(step, "increment"),
            "gradient": float(ratio.mean()),
            "gradient_se": float((ratio - exact).std(ddof=1) / np.sqrt(len(seeds))),
        })  # fmt: skip
    return out


def _split(m, name):
    """Bias and noise, over the size of the quantity."""
    total, cross, size = m.mean(axis=0)
    return {f"{name}_bias": float(np.sqrt(max(cross, 0.0) / size)),
            f"{name}_noise": float(np.sqrt(max(total - cross, 0.0) / size))}  # fmt: skip


def show(rows):
    names = [k for k in rows[0] if k != "form"]
    print("form " + " ".join(f"{n:>16s}" for n in names))
    for r in rows:
        print(f"{r['form']:4s} " + " ".join(f"{r[n]:16.3f}" for n in names))


def save(rows, path):
    Path(path).write_text(json.dumps(rows))
