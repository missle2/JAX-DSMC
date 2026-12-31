"""``surf_react adsorb`` on body elements as a wall model of :mod:`.track` (docs/CHEM.md, F6).

The kernels are those of :mod:`.adsorb`.  ``hit``: probabilities from the counts of the last sync,
reaction, scatter, record.  ``finish``: every ``nsync`` steps, after the collisions, commit the
counts, run the pure-surface reactions, commit again, and release the desorbed particles.

As SPARTA: each simulated particle stands for ``fnum`` sites (cell weights are 1 on surface
elements), and a desorbed particle flies a whole ``dt`` in the next step (``flight = "full"``;
``"sampled"`` uses the ``dt U`` that SPARTA draws and then overwrites).

**Surface ids** are :mod:`.track`'s: the ``2D`` box faces, then element ``e`` as ``2D + e``; the
state and the parameters are per element.  Box faces that react (SPARTA's ``face`` mode) are not
implemented: leave every box face of ``faces`` other than ``DIFFUSE``.

Desorbed particles are left out of the flux tally, as SPARTA's ``compute surf`` does: their
``Births.element`` is past the last surface id.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from jax_dsmc.chem import adsorb as ads
from jax_dsmc.chem.energy import ChemStatic
from jax_dsmc.chem.surface import NONE
from jax_dsmc.chem.tables import SpeciesTable
from jax_dsmc.chem.track import Births, HitResult, WallModel
from jax_dsmc.mesh import surface as mesh_surface


class AdsorbParams(NamedTuple):
    """Traced parameters.  ``ps`` is ``None`` without pure-surface reactions."""

    species: SpeciesTable
    gs: ads.AdsorbReactions
    """May hold no reaction."""
    ps: ads.AdsorbReactions | None
    sites: ads.Sites
    """Per-element areas, site density, wall temperature of the rates, ``fnum``."""
    surface: jax.Array
    """``f64[N_COEFF]``: coefficients of the surface's own ``surf_collide``."""
    corners: jax.Array
    """``f64[E, D, D]``: element vertices."""
    normals: jax.Array
    """``f64[E, D]``, into the flow."""
    count0: jax.Array
    """``i32[E, A]``: initial counts of adsorbed simulated particles."""
    dt: jax.Array


class LastSync(NamedTuple):
    """What the reverse sweep needs of the last sync and cannot see in the counts."""

    total: jax.Array  # i32[E, A], count + change before the clamp at 0
    settled: jax.Array  # i32[E, A], the same after the pure-surface reactions
    fired: jax.Array  # bool[E, P], has the reaction ever happened on the element
    gain: jax.Array  # f64[E, P], s, d(expected events) / d(rate), see _gain


class AdsorbState(NamedTuple):
    coverage: ads.Coverage
    gs_events: jax.Array  # i64[R_gs], since the start
    ps_events: jax.Array  # i64[R_ps]
    hits: jax.Array  # i64, surface collisions since the start
    births_lost: jax.Array  # i64, desorbed particles beyond ``max_births``: must be 0
    invented: jax.Array  # i64, adsorbates released that were not there (SPARTA's clamp)
    over_capacity: jax.Array  # i64, syncs after which some element held more than its sites
    last: LastSync


@dataclass(frozen=True)
class AdsorbWall(WallModel):
    """Static part; build with :func:`make_wall`."""

    cfg: ChemStatic
    surface_model: int
    """``adsorb.SPECULAR``, ``DIFFUSE``, ``CLL`` or ``TD``."""
    max_births: int
    """Rows for desorbed particles per sync."""
    n_uniforms: int
    flight: str = "full"
    clocks: str = "sparta"
    """``"poisson"``: pure-surface events without SPARTA's clocks (``adsorb.ps_counts_poisson``)."""

    def start(self, params: AdsorbParams, n_elements: int) -> AdsorbState:
        n_ps = 0 if params.ps is None else params.ps.n_reactions
        count = jnp.asarray(params.count0, jnp.int32)
        n_body = count.shape[0]
        if n_body != n_elements - _n_faces(params):
            raise ValueError(f"count0 has {n_body} elements, the body {n_elements}")
        coverage = ads.Coverage(count, jnp.zeros_like(count), jnp.zeros((n_body, n_ps)))
        zero = jnp.int64(0)
        return AdsorbState(
            coverage,
            jnp.zeros(params.gs.n_reactions, jnp.int64),
            jnp.zeros(n_ps, jnp.int64),
            zero,
            zero,
            zero,
            zero,
            LastSync(count, count, jnp.zeros((n_body, n_ps), bool), jnp.zeros((n_body, n_ps))),
        )

    def _surface(self, params):
        return ads.WallModel(self.surface_model, params.surface)

    def hit(self, params: AdsorbParams, wstate: AdsorbState, hits):
        t, rx, sites = params.species, params.gs, params.sites
        on = hits.on
        e = jnp.where(on, hits.element - _n_faces(params), 0)
        s = jnp.where(on, hits.species, 0)
        normal = _three(hits.normal)
        count = wstate.coverage.count[e]
        p = ads.gs_probabilities(rx, sites, t, s, count, sites.area[e], hits.v, normal)
        reaction = jnp.where(on, ads.gs_react(rx, s, p, hits.u[:, 0]), NONE)
        u = hits.u[:, 1:].reshape(s.shape[0], 2, ads.n_uniforms_scatter(t, self.cfg))
        out_i, out_j = ads.gs_scatter(
            t, self.cfg, rx, self._surface(params), s, hits.v, hits.internal, normal, reaction, u
        )
        events = jnp.sum(reaction[:, None] == jnp.arange(rx.n_reactions), axis=0)
        wstate = wstate._replace(
            coverage=ads.record(rx, wstate.coverage, e, reaction, on),
            gs_events=wstate.gs_events + events,
            hits=wstate.hits + jnp.sum(on),
        )
        return wstate, HitResult(out_i, out_j, jnp.zeros(s.shape), None, reaction)

    def finish(self, params: AdsorbParams, wstate: AdsorbState, step, key):
        nsync = params.sites.nsync
        if nsync == 1:
            return self._sync(params, key, wstate)
        due = (step + 1) % nsync == 0  # SPARTA's ntimestep starts at 1
        return lax.cond(
            due, partial(self._sync, params, key), partial(self._wait, params, key), wstate
        )

    def _wait(self, params, key, wstate):
        """A step without sync: the state as it is, and rows of no particle."""
        if params.ps is None:
            return wstate, None
        none = jnp.full(self.max_births, NONE, jnp.int32)
        element = jnp.zeros(self.max_births, jnp.int32)
        return wstate, self._births(params, key, element, none)

    def _sync(self, params, key, wstate):
        total = wstate.coverage.count + wstate.coverage.delta
        coverage, invented = ads.commit(wstate.coverage)
        last = wstate.last._replace(total=total, settled=coverage.count)
        births = None
        if params.ps is not None:
            k_events, k_emit = jax.random.split(key)
            coverage, n, gain = self._events(params, coverage, wstate.last.fired, k_events)
            last = last._replace(
                settled=coverage.count + coverage.delta, fired=last.fired | (n > 0), gain=gain
            )
            coverage, more = ads.commit(coverage)
            invented = invented + more
            element, reaction, lost = _event_rows(params.ps, n, self.max_births)
            births = self._births(params, k_emit, element, reaction)
            wstate = wstate._replace(
                ps_events=wstate.ps_events + jnp.sum(n, axis=0),
                births_lost=wstate.births_lost + lost,
            )
        over = jnp.any(ads.over_capacity(params.sites, coverage.count))
        wstate = wstate._replace(
            coverage=coverage,
            invented=wstate.invented + jnp.sum(invented),
            over_capacity=wstate.over_capacity + over,
            last=last,
        )
        return wstate, births

    def _events(self, params, coverage, fired, key):
        """The pure-surface events of a sync: ``(coverage, n i32[E, P], LastSync.gain)``."""
        rx, sites, wait = params.ps, params.sites, params.dt * params.sites.nsync
        if self.clocks == "poisson":
            coverage, n = ads.ps_counts_poisson(rx, sites, coverage, params.dt, key)
            return coverage, n, jnp.full(n.shape, wait)
        clock = coverage.clock + jnp.where(ads.ps_available(rx, coverage.count), wait, 0.0)
        coverage, n = ads.ps_counts(rx, sites, coverage, params.dt, key)
        return coverage, n, _gain(fired, n > 0, clock, wait)

    def _births(self, params, key, element, reaction):
        """The gas particle of each row's reaction on its element."""
        t = params.species
        u = jax.random.uniform(
            key, (self.max_births, ads.n_uniforms_emit(t, self.cfg)), dtype=jnp.float64
        )
        out, x, left = ads.ps_emit(
            t,
            self.cfg,
            params.ps,
            self._surface(params),
            reaction[None, :],
            params.corners[element],
            _three(params.normals[element]),
            params.dt,
            u,
        )
        if self.flight == "full":
            left = jnp.where(out.species >= 0, params.dt, 0.0)
        untallied = jnp.full(element.shape, _n_faces(params) + params.corners.shape[0], jnp.int32)
        return Births(
            out, x, left, untallied, _three(params.normals[element]), reaction.astype(jnp.int32)
        )


def _gain(fired, happens, clock, wait):
    """Seconds by which a rate acts on the expected events of a sync with SPARTA's clocks.

    From its first event on a clock is nearly a Poisson process: ``wait``, the time since the last
    sync.  Before, it waits without any chance for ``rate * clock >= 1``: 0, and all the time on
    the clock at the sync where that is reached."""
    return jnp.where(fired, wait, jnp.where(happens, clock, 0.0))


def _n_faces(params) -> int:
    return 2 * params.corners.shape[-1]


def _three(normal):
    """Normals with three components, as the velocities."""
    return jnp.pad(normal, ((0, 0), (0, 3 - normal.shape[-1])))


def _event_rows(rx, n, size):
    """``n`` ``i32[E, P]`` events as rows ``(element, reaction)`` of the ones releasing gas.

    ``size`` rows, padded with reaction ``-1``; also the number that did not fit.
    """
    n_reactions = n.shape[1]
    releases = jnp.asarray(np.array([g[0] != NONE for g in rx.gas], bool))
    flat = jnp.where(releases, n, 0).reshape(-1)
    total = jnp.sum(flat)
    row = jnp.repeat(jnp.arange(flat.size), flat, total_repeat_length=size)
    valid = jnp.arange(size) < total
    element = jnp.where(valid, row // n_reactions, 0)
    reaction = jnp.where(valid, row % n_reactions, NONE)
    return element, reaction, jnp.maximum(total - size, 0)


def no_reactions(species, surface_names) -> ads.AdsorbReactions:
    """A GS set without reactions (a ``ps`` surface)."""
    columns = tuple(species.names.index(q) for q in surface_names)
    return ads._build([], len(species.names), columns)


def make_wall(
    data,
    table: SpeciesTable,
    body,
    surface_names,
    *,
    gs=None,
    ps=None,
    fnum,
    max_cover,
    temp,
    nsync=1,
    surface_model,
    surface_coeff,
    dt,
    cfg: ChemStatic | None = None,
    count0=None,
    max_births=0,
    flight="full",
    clocks="sparta",
):
    """``(model, params)`` from SPARTA's inputs.

    ``data``/``table``: the species; ``body``: a :class:`jax_dsmc.mesh.types.Surface`; ``gs``,
    ``ps``: reaction file paths (``None``: that half is off).  ``surface_names``: the adsorbed
    species in the order of the ``surf_react`` command.  ``surface_coeff``: the numbers of the
    ``surf_collide`` line, e.g. ``(300, .5, .5, .5, .5)`` for cll.
    """
    cfg = cfg or ChemStatic()
    if flight not in ("full", "sampled"):
        raise ValueError("flight must be full or sampled")
    if clocks not in ("sparta", "poisson"):
        raise ValueError("clocks must be sparta or poisson")
    rx_gs = (
        no_reactions(data, surface_names)
        if gs is None
        else ads.read_reactions(gs, data, surface_names, ads.GS_KINDS)
    )
    rx_ps = None if ps is None else ads.read_reactions(ps, data, surface_names, ads.PS_KINDS)
    if rx_ps is not None and rx_ps.n_reactions == 0:
        rx_ps = None
    if rx_ps is not None and max_births < 1:
        raise ValueError("pure-surface reactions need max_births > 0")
    codes = {surface_model}
    for rx in (rx_gs, rx_ps):
        if rx is not None:
            codes |= {m for row in rx.model for m in row if m != ads.NOMODEL}
    ads.check(table, cfg, codes)
    points, elements = jnp.asarray(body.points), jnp.asarray(body.elements)
    area = mesh_surface.areas(points, elements)
    coeff = np.zeros(ads.N_COEFF)
    coeff[: len(surface_coeff)] = surface_coeff
    sites = ads.Sites(area, jnp.float64(max_cover), jnp.float64(temp), jnp.float64(fnum), nsync)
    if count0 is None:
        count0 = jnp.zeros((elements.shape[0], len(surface_names)), jnp.int32)
    params = AdsorbParams(
        table,
        rx_gs,
        rx_ps,
        sites,
        jnp.asarray(coeff),
        points[elements],
        mesh_surface.normals(points, elements),
        jnp.asarray(count0, jnp.int32),
        jnp.float64(dt),
    )
    n_uniforms = 1 + 2 * ads.n_uniforms_scatter(table, cfg)
    model = AdsorbWall(cfg, surface_model, max_births if rx_ps else 0, n_uniforms, flight, clocks)
    return model, params
