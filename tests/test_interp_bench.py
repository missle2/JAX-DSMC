"""The common interpolant test: its ``main`` is production's code, its exact values are exact.

Needs main's current collision fit; run it from a checkout that has it:
    cd /tmp/chem/main_snap && PYTHONPATH=. python3 -m pytest -q W/tests/test_interp_bench.py
"""

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_dsmc import ensemble_device

if not hasattr(ensemble_device, "mapped_crossing"):
    pytest.skip("needs main's mapped collision fit", allow_module_level=True)

from examples.interp import bench, cases, known, score

SMALL = cases.SlabSpec(per_cell=60, steps=12, window=8, columns=3)


class Wall(NamedTuple):
    temp: jax.Array
    acc: jax.Array
    vwall: jax.Array


class PlainReference(NamedTuple):
    """``OneHit`` behind production's reference interface."""

    one: object

    @property
    def zero_after_hit(self):
        return True

    def fit(self, tables, scale, split):
        del tables, scale, split
        return self.at

    def at(self, x, v):
        n = len(x.reshape(-1, 2))
        zero = jnp.zeros(n, jnp.int32)
        points = bench.make_points(self.one.ctx, zero, x.reshape(-1, 2), v.reshape(-1, 3), zero)
        return self.one(points).reshape(*x.shape[:-1], 1)


@pytest.fixture(scope="module")
def specular():
    spec = SMALL._replace(diffuse=0.0)
    ctx = cases.slab_context(spec)
    x, v, s = cases.slab_start(jax.random.key(3), spec, ctx)
    x = x.at[:300, 0].multiply(0.01)  # many particles about to hit
    points = bench.make_points(ctx, cases.slab_cell(x, spec.columns), x, v, s)
    value = jax.random.normal(jax.random.key(4), (len(s), 1))
    return ctx, bench.Nodes(*points, value, s, v, s)


def test_main_is_production(specular):
    """Values of ``Main`` = ``ensemble_device.mapped_query`` on production's own tables."""
    ctx, nodes = specular
    width, basis = 256, bench.CELL_BASIS
    ids, valid, rank, _ = bench.tables(nodes.cell, ctx.C, width)
    law = ctx.law
    wall = Wall(jnp.full(5, law.temp), jnp.zeros(5), jnp.zeros((5, 3)))
    hit = ensemble_device.HitMap(None, ctx.push[0, 0], ctx.dt, wall, law.mass)
    far = jnp.where(jnp.isfinite(nodes.dist), nodes.dist, 1e9)
    use = ensemble_device._unmapped_nodes(valid, ids, nodes.x, nodes.v, nodes.normal, far, hit)
    split = ensemble_device._split_context(nodes.normal, ids, valid, basis)
    field = ensemble_device._field(
        (nodes.x[ids], nodes.v[ids], use, nodes.value[ids]), ctx.scale, basis, None, split,
        reference=PlainReference(bench.OneHit(ctx)),
    )  # fmt: skip
    v = nodes.v[::-1]
    want = ensemble_device.mapped_query(
        field, nodes.cell, nodes.x, v, nodes.normal, ctx.scale, 32, basis, 4096, (ids, rank), far,
        hit, jax.random.key(0),
    )  # fmt: skip
    method = bench.Main(width=width)
    got = method.fit(nodes, ctx).query(nodes.points._replace(v=v), jax.random.key(0))
    assert float(jnp.mean(bench.next_hit(nodes.points._replace(v=v), ctx, ctx.key).now)) > 0.02
    np.testing.assert_allclose(got, want, atol=1e-9 * float(jnp.abs(want).max()))


def test_block_and_species_split(specular):
    """Two species with equal values and enough nodes give each its own fit; empty rows give 0."""
    ctx, nodes = specular
    law = ctx.law._replace(wall=jnp.zeros((2, 2)), gas=jnp.zeros((2, 2)))
    ctx2 = ctx._replace(law=law, push=jnp.repeat(ctx.push, 2, 1), count=jnp.repeat(ctx.count, 2, 1))
    kind = (jnp.arange(len(nodes.cell)) % 2).astype(jnp.int32)
    method = bench.Main(width=256)
    both = method.fit(nodes._replace(species=kind), ctx2).query(
        nodes.points._replace(species=kind), ctx.key)  # fmt: skip
    alone = nodes._replace(cell=jnp.where(kind == 1, nodes.cell, ctx.C))
    one = method.fit(alone, ctx).query(alone.points, ctx.key)
    np.testing.assert_allclose(jnp.where(kind[:, None] == 1, both, 0.0), one, atol=1e-7)
    assert not np.any(np.asarray(one)[np.asarray(kind) == 0])


@pytest.mark.parametrize("name", ["slab", "slab_spec", "slab_react"])
def test_exact_increment_against_sampled_collisions(name):
    """``C_k`` of the solution = the mean over sampled partners and scattering of its own values."""
    spec = cases.SLABS[name]._replace(steps=16, window=12)
    ctx = cases.slab_context(spec)
    share = jnp.asarray(spec.share)
    value = known.solve_slab(ctx, ctx.rate[0], share, 4.0, 8, spec.steps)
    n, m = 32, 10000
    key = jax.random.split(jax.random.key(0), 3)
    x = jax.random.uniform(key[0], (n,)) * jnp.where(jnp.arange(n) % 2, 0.04, 0.8)
    v = ctx.law.thermal * jax.random.normal(key[1], (n, 3))
    s = (jnp.arange(n) % len(spec.share)).astype(jnp.int32)
    draw = functools.partial(_sampled, value=value, ctx=ctx, share=share, m=m)
    mean, error = jax.jit(functools.partial(jax.lax.map, draw))(
        (x, v, s, jax.random.split(key[2], n)))  # fmt: skip
    got = value.increment(5, x, v, s)
    assert float(jnp.sqrt(jnp.mean(error**2)) / jnp.std(mean)) < 0.1  # sharp enough to matter
    assert float(jnp.sqrt(jnp.mean((got - mean) ** 2))) < 0.1 * float(jnp.std(mean))
    assert abs(float(jnp.mean(got - mean))) < 0.03 * float(jnp.std(mean))


def _sampled(a, value, ctx, share, m):
    x, v, s, key = a
    k = jax.random.split(key, 6)
    other = (jnp.floor(x / cases.WIDTH) + jax.random.uniform(k[0], (m,))) * cases.WIDTH
    w = ctx.law.thermal * jax.random.normal(k[1], (m, 3))
    kind = jnp.sum(jax.random.uniform(k[2], (m, 1)) > jnp.cumsum(share)[:-1], 1).astype(jnp.int32)
    mine, here = jnp.broadcast_to(v, (m, 3)), jnp.full(m, x)
    s = jnp.full(m, s)
    vi, vj, si, sj, q = bench.collide(k[3:], mine, w, s, kind, ctx)
    b = functools.partial(value.before, 5)
    four = b(here, vi, si) + b(other, vj, sj) - b(here, mine, s) - b(other, w, kind)
    d = ctx.rate[0] * q * four
    return jnp.mean(d), jnp.std(d) / jnp.sqrt(m)


def test_exact_method_carries_no_error(monkeypatch):
    """The control: values read from the solution leave only sampling noise, no bias."""
    monkeypatch.setitem(cases.SLABS, "slab", SMALL)
    cases.slab_value.cache_clear()
    rows = []
    for seed in range(6):
        case = cases.slab_case("slab", seed)
        out, seconds = score.run(score.Exact(), case, seed)
        rows.append(score.with_sums(score.reduce_seed(out, case, seconds, seed)))
    cases.slab_value.cache_clear()
    for k in ("volume", "order"):
        e = np.array([r["error"][k] for r in rows])
        assert abs(e.mean()) < 3 * e.std(ddof=1) / len(e) ** 0.5 + 0.01


def test_dropping_the_hit_map_is_seen(specular):
    """The ablation differs: the scorer would notice a missing hit map."""
    ctx, nodes = specular
    a = bench.Main(width=256).fit(nodes, ctx).query(nodes.points, ctx.key)
    b = dataclasses.replace(bench.PLAIN, width=256).fit(nodes, ctx).query(nodes.points, ctx.key)
    assert float(jnp.abs(a - b).max()) > 0.1
