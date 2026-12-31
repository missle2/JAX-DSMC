"""A gas-free harness of the adsorbing wall: prescribed hits, a known value field.

``J`` is the value (a known field) of everything that leaves the surface during the run, plus ``end``
per adsorbate left.  :func:`forward` runs :class:`~jax_dsmc.chem.adsorb_wall.AdsorbWall` itself.
"""

import functools
import os
import tempfile
from typing import NamedTuple

import jax
import jax.numpy as jnp

from examples.chem import adsorb_case as case_mod
from jax_dsmc.chem import adsorb as ads
from jax_dsmc.chem import adsorb_wall, capture, track
from jax_dsmc.chem import coverage_adjoint as cov
from jax_dsmc.chem.energy import ChemStatic, Internal
from jax_dsmc.mesh import surface as mesh_surface
from jax_dsmc.state import GridSpec

NAMES = ("O", "CO", "CO2", "O2", "C")
ADSORBED = ("O", "CO")
DT = 1e-4
FACES = 4
GRID = GridSpec(jnp.array([-2.0, -2.0]), jnp.array([2.0, 2.0]), (2, 2), jnp.float64(1.0))


def write_file(text):
    path = os.path.join(tempfile.mkdtemp(), "x.surf")
    with open(path, "w") as fh:
        fh.write(text)
    return path


def make(gs, ps, *, elements, sites, count0, nsync=1, max_births=1, clocks="poisson"):
    """``(model, params)``: ``elements`` copies of one segment that ``sites`` particles fill."""
    data, table = case_mod.species(NAMES)
    body = mesh_surface.circle(1.0, 6)
    model, params = adsorb_wall.make_wall(
        data, table, body, ADSORBED, gs=write_file(gs) if gs else None,
        ps=write_file(ps) if ps else None, fnum=1.0, max_cover=1.0, temp=1000.0, nsync=nsync,
        surface_model=ads.CLL, surface_coeff=case_mod.CLL, dt=DT, cfg=ChemStatic(rotate="no"),
        max_births=max_births, clocks=clocks,
    )  # fmt: skip
    first = functools.partial(jnp.repeat, repeats=elements, axis=0)
    params = params._replace(
        corners=first(params.corners[:1]), normals=first(params.normals[:1]),
        count0=jnp.tile(jnp.asarray(count0, jnp.int32), (elements, 1)),
        sites=cov._replace(params.sites, area=jnp.full(elements, float(sites))),
    )  # fmt: skip
    return model, params


class Record(NamedTuple):
    rows: capture.WallRows
    before: adsorb_wall.AdsorbState
    after: adsorb_wall.AdsorbState
    key: jax.Array


def incoming(key, model, params, per_element, kinds):
    """The step's hits: ``per_element`` on each element, species cycling through ``kinds``."""
    element = jnp.repeat(jnp.arange(params.corners.shape[0]), per_element)
    b = element.size
    k_v, k_u = jax.random.split(key)
    species = jnp.asarray(kinds, jnp.int32)[jnp.arange(b) % per_element % len(kinds)]
    normal = cov._three(params.normals[element])
    v = 500.0 * jax.random.normal(k_v, (b, 3), jnp.float64)
    v = v - (jnp.sum(v * normal, axis=1) + 600.0)[:, None] * normal
    u = jax.random.uniform(k_u, (b, model.n_uniforms), jnp.float64)
    zero = jnp.zeros(b)
    return track.Hits(
        jnp.ones(b, bool), element + FACES, species, v, Internal(zero, zero), normal,
        params.corners[element].mean(axis=1), zero, jnp.arange(b, dtype=jnp.int32), u,
    )  # fmt: skip


def as_rows(hits, reaction):
    unused = [None] * len(capture.WallRows._fields)
    return capture.WallRows(*unused)._replace(
        slot=hits.slot, kind=jnp.zeros_like(hits.slot), surface=hits.element, x=hits.x,
        reaction=reaction, species_in=hits.species, v_in=hits.v, int_in=hits.internal,
    )  # fmt: skip


def _worth(field, out, x, normal):
    return jnp.sum(field.value(cov._points(GRID, out, x, normal)), axis=0)


def _step(wstate, k, model, params, field, per_element, kinds, key):
    k_in, k_sync, k_back = jax.random.split(jax.random.fold_in(key, k), 3)
    hits = incoming(k_in, model, params, per_element, kinds)
    hit_state, result = model.hit(params, wstate, hits)
    j = sum(_worth(field, q, hits.x, hits.normal) for q in (result.out_i, result.out_j))
    after, births = model.finish(params, hit_state, k, k_sync)
    if births is not None:
        j = j + _worth(field, births.out, births.x, births.normal)
    return after, (j, Record(as_rows(hits, result.reaction), wstate, after, k_back))


@functools.partial(jax.jit, static_argnames=("model", "steps", "per_element", "kinds"))
def forward(model, params, field, end, steps, per_element, kinds, key):
    """``(J f64[R], final state, records)``; ``end`` ``f64[A, R]`` per adsorbate left."""
    first = model.start(params, params.corners.shape[0] + FACES)
    step = functools.partial(
        _step, model=model, params=params, field=field, per_element=per_element, kinds=kinds,
        key=key,
    )  # fmt: skip
    last, (j, records) = jax.lax.scan(step, first, jnp.arange(steps))
    left = last.coverage.count + last.coverage.delta
    return jnp.sum(j, axis=0) + jnp.sum(left, axis=0) @ end, last, records


def _back(carry, xs, model, params, field, n_slots, first_order):
    carry, total = carry
    k, rec = xs
    k_sync, k_hits = jax.random.split(rec.key)
    carry, g = cov.back_sync(model, params, carry, k, rec.after, field, GRID, k_sync)
    gas = cov.branch_values(model, params, rec.rows, field, GRID, k_hits, n_slots)
    carry, _, h = cov.back_hits(
        model, params, carry, rec.rows, rec.before.coverage.count, gas, n_slots
    )
    if first_order:
        carry = no_curve(carry)
    return (carry, jax.tree.map(_add, total, g, h)), None


def no_curve(carry):
    """Without the second order, to see what it is worth."""
    return carry._replace(curve=0.0 * carry.curve, bend=0.0 * carry.bend, drift=0.0 * carry.drift)


def _add(*a):
    return sum(a)


@functools.partial(jax.jit, static_argnames=("model", "first_order"))
def backward(model, params, field, end, last, records, first_order=False):
    """``(lam0, curve0, Rates)`` of a :func:`forward` run."""
    e, r = params.corners.shape[0], end.shape[1]
    lam = jnp.broadcast_to(end, (e, *end.shape))
    carry = cov.start(params, last, r, lam)
    steps, n_slots = records.rows.slot.shape
    zero = cov._no_sync(params, carry)[1]
    back = functools.partial(
        _back, model=model, params=params, field=field, n_slots=n_slots,
        first_order=first_order,
    )  # fmt: skip
    (carry, total), _ = jax.lax.scan(
        back, (carry, zero), (jnp.arange(steps), records), reverse=True
    )
    return *cov.at_start(carry), total
