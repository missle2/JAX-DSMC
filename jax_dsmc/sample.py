"""Per-cell macroscopic moments (spec section 10).

Every reduction is a :func:`jax.ops.segment_sum` with a **static**
``num_segments = C``.  Static because ``C = prod(grid.n)`` is a compile-time
constant (section 3.2) and because a data-dependent segment count would make
every downstream array shape dynamic.

**Two passes, deliberately.**  The single-pass identity
``<|c|^2> = <|v|^2> - |<v>|^2`` is catastrophically ill-conditioned in a
near-equilibrium cell: there the bulk speed is small against the thermal speed,
so the two terms agree to many digits and their difference keeps only the
digits they disagree in.  The second pass subtracts the measured bulk velocity
*inside* the sum instead, which is unconditionally stable.  It costs one extra
gather of ``u[c]`` and one extra reduction.

Differentiability.  This module is where objective functionals ``r(x, v)`` are
built, so it is the entry point of the whole adjoint (section 11): the moments
are differentiable in ``v`` directly, in ``x`` through nothing (``cell_of``
stop-gradients its argument — a frozen decision, section 0.5), and in the mesh
geometry through ``cell_volume``.  Empty cells go through
:func:`jax_dsmc.safe.safe_recip_count`, which returns ``0`` rather than ``inf``
and has a zero — not ``NaN`` — derivative there.

Time averaging follows SPARTA's ``fix ave/grid``: accumulate *sums* over the
sampling window and divide once at the end.  See :class:`MomentAccumulator`.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.tree_util import register_dataclass

from jax_dsmc.constants import K_BOLTZ
from jax_dsmc.grid import cell_volume, collision_cell, num_cells
from jax_dsmc.safe import safe_div, safe_recip_count
from jax_dsmc.state import CellTable, GridSpec, ParticleState, SimParams, SpeciesParams

jax.config.update("jax_enable_x64", True)  # section 0.3: f64 throughout


@register_dataclass
@dataclass(frozen=True)
class CellMoments:
    """Macroscopic moments of one cell population.  All fields TRACED.

    Fields:
        nrho: ``f64[C]`` number density ``count * fnum / V`` [1/m^3].
        u: ``f64[C, 3]`` bulk velocity [m/s].  Three components whatever ``D``
            is (section 0.2).
        temp: ``f64[C]`` translational temperature [K].
        P: ``f64[C, 3, 3]`` pressure tensor ``rho <c_a c_b>`` [Pa].
        q: ``f64[C, 3]`` heat flux ``(rho/2) <c_a |c|^2>`` [W/m^2].
        count: ``f64[C]`` number of simulator particles (a float, so it can be
            averaged; it is a frozen integer quantity and carries no tangent).

    ``c`` is the peculiar velocity ``v - u``.  Empty cells are exactly zero in
    every field, never ``NaN``.
    """

    nrho: jax.Array
    u: jax.Array
    temp: jax.Array
    P: jax.Array
    q: jax.Array
    count: jax.Array
    rho: jax.Array | None = None
    """``f64[C]`` mass density [kg/m^3] of a mixture; ``None`` with one species."""


@register_dataclass
@dataclass(frozen=True)
class SpeciesMoments:
    """Moments of each species of a mixture.  Empty entries are zero.

    ``temp`` is ``m_s <|v - u|^2> / 3k`` about the *mixture's* bulk velocity ``u`` (Bird's
    species temperature), so ``sum_s nrho_s temp_s = nrho temp`` exactly.  It therefore
    contains the species' own drift; :attr:`u` is that species' mean velocity."""

    nrho: jax.Array  # f64[C, S]
    u: jax.Array  # f64[C, S, 3]
    temp: jax.Array  # f64[C, S]
    count: jax.Array  # f64[C, S]


@register_dataclass
@dataclass(frozen=True)
class MomentAccumulator:
    """Running *sums* over a sampling window (SPARTA ``fix ave/grid``).

    Sums, not averages: averaging incrementally would either need a division
    per step or a running-mean update, and both lose the exactness of "divide
    once at the end".  ``n_samples`` counts the steps folded in.

    Fields mirror :class:`CellMoments` and hold the same units multiplied by
    ``n_samples``.
    """

    nrho: jax.Array
    u: jax.Array
    temp: jax.Array
    P: jax.Array
    q: jax.Array
    count: jax.Array
    n_samples: jax.Array
    mass: jax.Array
    rho: jax.Array | None = None
    """Sums of :attr:`CellMoments.rho`; ``None`` with one species, where it is ``mass nrho``."""


def moments(
    state: ParticleState,
    table: CellTable,
    grid: GridSpec,
    params: SimParams,
    species: SpeciesParams,
) -> CellMoments:
    """Per-cell moments of the live particles.  Spec section 10.

    Args:
        state: ``ParticleState``; ``x`` is ``f64[N, D]`` and ``v`` is
            ``f64[N, 3]``, both TRACED; ``alive`` is ``bool[N]``.
        table: ``CellTable``.  Only ``table.cell`` is read, and only as a
            cross-check that it agrees with ``cell_of`` is *not* performed —
            the cell index is recomputed here through the mesh interface so
            that this module holds no cell-index arithmetic of its own
            (section 4).  ``table`` is accepted for signature compatibility and
            because M5's cut cells will need the occupancy structure.
        grid: ``GridSpec``; ``lo``/``hi`` TRACED, ``n`` STATIC.
        params: ``SimParams``; ``fnum`` is ``f64[C]``, **per cell** — not a
            scalar (section 3.3).
        species: ``SpeciesParams``.  With ``S > 1`` every moment is mass-weighted
            (:func:`_mixture_moments`).

    Returns:
        :class:`CellMoments`, every field ``f64`` with leading dimension ``C``.

    Reference: SPARTA ``compute_grid.cpp`` (``nrho``, ``u``, ``temp``) and
    ``compute_thermal_grid.cpp`` / ``compute_sonine_grid.cpp`` (``P``, ``q``).
    """
    C = num_cells(grid)
    c = collision_cell(state.x, grid)  # i32[N], frozen decision
    w = state.alive.astype(jnp.float64)  # f64[N]

    cnt = jax.ops.segment_sum(w, c, num_segments=C)  # f64[C]
    inv = safe_recip_count(cnt)  # 0 where empty
    vol = cell_volume(grid)  # f64[C], TRACED
    if species.mass.shape[0] > 1:
        return _mixture_moments(state, c, cnt, vol, params, species)

    nrho = safe_div(cnt * params.fnum, vol)

    # --- pass 1: bulk velocity ------------------------------------------
    u = jax.ops.segment_sum(w[:, None] * state.v, c, num_segments=C) * inv[:, None]

    # --- pass 2: central moments about the measured u --------------------
    # Never <v^2> - <v>^2: see the module docstring.
    cpec = state.v - u[c]  # f64[N, 3] peculiar velocity
    c2 = jnp.sum(cpec * cpec, axis=-1)  # f64[N]

    e = jax.ops.segment_sum(w * c2, c, num_segments=C) * inv  # <|c|^2>
    mass = species.mass[0]
    temp = mass * e / (3.0 * K_BOLTZ)

    rho = mass * nrho  # mass density
    P = rho[:, None, None] * (
        jax.ops.segment_sum(
            w[:, None, None] * cpec[:, :, None] * cpec[:, None, :], c, num_segments=C
        )
        * inv[:, None, None]
    )
    q = (
        0.5
        * rho[:, None]
        * (jax.ops.segment_sum(w[:, None] * cpec * c2[:, None], c, num_segments=C) * inv[:, None])
    )

    return CellMoments(nrho=nrho, u=u, temp=temp, P=P, q=q, count=cnt)


def _over_mass(x, mass):
    """``x / mass``, zero where nothing is present.  Not ``safe_div``: its absolute threshold
    (1e-30) is of the order of a particle's mass in kg."""
    present = mass > 0.0
    return jnp.where(present, x / jnp.where(present, mass, 1.0), 0.0)


def _mixture_moments(state, c, cnt, vol, params, species) -> CellMoments:
    """:func:`moments` of a mixture: ``u = sum m v / sum m``; ``T = sum m |c|^2 / (3 k n)``;
    ``P`` and ``q`` the densities of ``m c c`` and ``m c |c|^2 / 2``, with ``c = v - u``."""
    n_cells = cnt.shape[0]
    m = jnp.where(state.alive, species.mass[state.species], 0.0)
    m_cell = jax.ops.segment_sum(m, c, num_segments=n_cells)
    u = jax.ops.segment_sum(m[:, None] * state.v, c, num_segments=n_cells)
    u = _over_mass(u, m_cell[:, None])
    cpec = state.v - u[c]
    c2 = jnp.sum(cpec * cpec, axis=-1)
    energy = jax.ops.segment_sum(m * c2, c, num_segments=n_cells)
    outer = m[:, None, None] * cpec[:, :, None] * cpec[:, None, :]
    pressure = jax.ops.segment_sum(outer, c, num_segments=n_cells)
    heat = 0.5 * jax.ops.segment_sum((m * c2)[:, None] * cpec, c, num_segments=n_cells)
    per_volume = safe_div(params.fnum, vol)
    return CellMoments(
        nrho=cnt * per_volume,
        u=u,
        temp=energy * safe_recip_count(cnt) / (3.0 * K_BOLTZ),
        P=pressure * per_volume[:, None, None],
        q=heat * per_volume[:, None],
        count=cnt,
        rho=m_cell * per_volume,
    )


def species_moments(
    state: ParticleState, grid: GridSpec, params: SimParams, species: SpeciesParams
) -> SpeciesMoments:
    """Density, velocity and temperature of each species in each cell."""
    n_cells, n_species = num_cells(grid), species.mass.shape[0]
    c = collision_cell(state.x, grid)
    w = state.alive.astype(jnp.float64)
    m = w * species.mass[state.species]
    m_cell = jax.ops.segment_sum(m, c, num_segments=n_cells)
    u = jax.ops.segment_sum(m[:, None] * state.v, c, num_segments=n_cells)
    u = _over_mass(u, m_cell[:, None])
    c2 = jnp.sum((state.v - u[c]) ** 2, axis=-1)
    rows = jnp.concatenate([w[:, None], w[:, None] * state.v, (m * c2)[:, None]], axis=1)
    key = c * n_species + state.species
    sums = jax.ops.segment_sum(rows, key, num_segments=n_cells * n_species)
    sums = sums.reshape(n_cells, n_species, 5)
    count = sums[..., 0]
    inv = safe_recip_count(count)
    return SpeciesMoments(
        nrho=count * safe_div(params.fnum, cell_volume(grid))[:, None],
        u=sums[..., 1:4] * inv[..., None],
        temp=sums[..., 4] * inv / (3.0 * K_BOLTZ),
        count=count,
    )


def cell_temperature(
    state: ParticleState,
    table: CellTable,
    grid: GridSpec,
    species: SpeciesParams,
) -> jax.Array:
    """Per-cell translational temperature only, ``f64[C]``.

    :func:`moments` computes the pressure tensor and heat flux as well, and the
    pressure tensor materialises an ``(N, 3, 3)`` intermediate -- nine f64 per
    particle.  The time loop calls this every step purely to feed the a-priori
    majorant of section 7.2.3, which needs nothing but ``temp``, so paying for
    ``P`` and ``q`` on every step is pure waste.  Measured 2.9-3.5x faster than
    the full :func:`moments` at production sizes.

    It also **reuses** ``table.cell`` rather than recomputing ``cell_of``.
    ``sort.build_table`` has already computed exactly this array and returns it
    for precisely this reason (section 6); recomputing it measured a further
    1.6-3.0x.  That does not weaken the section-4 mesh rule -- no cell-index
    arithmetic appears here, the index is simply taken from the module that owns
    it instead of asking for it twice.

    One pass, about a shift: the velocities are taken relative to the population's mean
    ``s`` (one reduction), and each cell's ``<|c|^2> - |<c>|^2`` with ``c = v - s`` is formed
    from ONE segment sum of ``(c, |c|^2)`` -- not :func:`moments`' two passes (a gather of
    the cell velocity per particle and a second segment sum).  ``<|v|^2> - |<v>|^2`` about
    zero cancels catastrophically at high Mach number; about ``s`` the cancellation is
    that of the cell's bulk speed *relative to the population's* over the thermal speed,
    ``~ eps (|u_cell - s| / v_th)^2`` -- ``1e-14`` relative at a relative Mach number of 10
    (``tests/test_sample.py`` holds it to :func:`moments` at ``1e-12``, also under a bulk
    shift of ``1e8`` thermal speeds).
    """
    C = num_cells(grid)
    c = table.cell  # i32[N], already computed by build_table
    w = state.alive.astype(jnp.float64)
    # the live count per cell is the table's (dead slots carry the sentinel cell C): the
    # same integers as a segment sum of `w`, without a scatter over every slot
    cnt = table.counts.astype(jnp.float64)
    inv = safe_recip_count(cnt)
    if species.mass.shape[0] > 1:
        return _mixture_temperature(state, c, inv, species)
    shift = jnp.sum(w[:, None] * state.v, axis=0) * safe_recip_count(jnp.sum(w))
    rel = state.v - shift
    rows = jnp.concatenate([rel, jnp.sum(rel * rel, axis=-1, keepdims=True)], axis=1)
    sums = jax.ops.segment_sum(w[:, None] * rows, c, num_segments=C) * inv[:, None]
    e = jnp.maximum(sums[:, 3] - jnp.sum(sums[:, :3] ** 2, axis=1), 0.0)
    return species.mass[0] * e / (3.0 * K_BOLTZ)


def _mixture_temperature(state, c, inv, species):
    """:func:`cell_temperature` of a mixture: ``sum m |v - u|^2 / (3 k n)`` about the
    mass-averaged ``u``, in one pass about the population's mean velocity."""
    n_cells = inv.shape[0]
    m = jnp.where(state.alive, species.mass[state.species], 0.0)
    shift = _over_mass(jnp.sum(m[:, None] * state.v, axis=0), jnp.sum(m))
    rel = state.v - shift
    ones = jnp.ones_like(m)[:, None]
    rows = jnp.concatenate([ones, rel, jnp.sum(rel * rel, axis=1, keepdims=True)], axis=1)
    sums = jax.ops.segment_sum(m[:, None] * rows, c, num_segments=n_cells)
    bulk = _over_mass(jnp.sum(sums[:, 1:4] ** 2, axis=1), sums[:, 0])
    return jnp.maximum(sums[:, 4] - bulk, 0.0) * inv / (3.0 * K_BOLTZ)


def energy_spectrum_1d(u: jax.Array, component: int = 0) -> jax.Array:
    """One-sided kinetic-energy spectrum of a 1-D periodic velocity field.

    Args:
        u: ``f64[C]`` or ``f64[C, 3]`` per-cell bulk velocity on a uniform
            periodic 1-D grid of ``C`` cells.  TRACED.
        component: which velocity component to transform when ``u`` is 2-D.

    Returns:
        ``f64[C // 2]`` energy at wavenumbers ``k = 1 .. C//2`` (the ``k = 0``
        mean is dropped, since a uniform drift carries no fluctuation energy).

    Normalised so that ``sum(E) == mean((u - <u>)**2) / 2``, i.e. Parseval holds
    against the specific fluctuation kinetic energy.  The factor of two for the
    conjugate pair ``+k, -k`` is folded in.

    **What to expect, and what will mislead you.** A 1-D compressible flow steepens
    into shocks; a field with jump discontinuities has Fourier coefficients decaying
    as ``1/k``, so ``E(k) ~ k^-2``.  That is the Burgers result and it is what this
    measures.  But a DSMC velocity field also carries *statistical* noise of size
    ``v_th / sqrt(npc)`` per cell, and that noise is **white** -- flat in ``k``.  So
    the measured spectrum is a ``k^-2`` range that rolls over onto a flat noise
    floor, and the floor is a property of the sampling, not of the physics.  The
    crossover sits near ``k`` where ``E_signal(k)`` falls to ``v_th^2/(npc * C)``;
    pushing it out means more particles per cell or more seeds, not a finer grid.
    Reporting a spectral slope without showing where that floor is would be
    meaningless.
    """
    if u.ndim == 2:
        u = u[:, component]
    C = u.shape[0]
    uk = jnp.fft.rfft(u - jnp.mean(u)) / C
    e = jnp.abs(uk) ** 2  # |u_k|^2; the 1/2 of kinetic energy cancels the +k/-k pair
    # ... except at Nyquist, which is its own conjugate and must not be doubled.
    e = e.at[C // 2].set(0.5 * e[C // 2]) if C % 2 == 0 else e
    return e[1 : C // 2 + 1]


def spectrum_bins(n: tuple[int, ...]) -> tuple[jax.Array, int]:
    """Shell index of every Fourier mode of an ``n``-shaped grid, and the count.

    ``n`` is STATIC, so this is pure host-side setup: the shell each mode falls in
    never depends on a traced value, which is what lets the binning be a
    ``segment_sum`` rather than a data-dependent scatter.

    Shell ``j`` collects the modes with ``round(|k|) == j`` where ``k`` is measured
    in units of the box wavenumber ``2 pi / L`` -- i.e. integer mode numbers, the
    convention in which a periodic box's lowest mode is ``k = 1``.
    """
    D = len(n)
    ks = jnp.meshgrid(*[jnp.fft.fftfreq(nd) * nd for nd in n], indexing="ij")
    kmag = jnp.sqrt(sum(k**2 for k in ks))
    idx = jnp.round(kmag).astype(jnp.int32)
    nb = int(min(n) // 2) + 1
    # Modes beyond the smallest Nyquist are in the corners of the cube, where the
    # shell is only partly sampled; folding them into the last bin would put a
    # spurious upturn there, so they go to a discard bin instead.
    idx = jnp.where(idx < nb, idx, nb)
    del D
    return idx.reshape(-1), nb


def energy_spectrum(u: jax.Array, n: tuple[int, ...]) -> jax.Array:
    """Shell-averaged kinetic-energy spectrum ``E(k)`` for ``D`` in {1, 2, 3}.

    Args:
        u: ``f64[C, 3]`` per-cell bulk velocity on the uniform periodic grid,
            raveled row-major to match ``grid.cell_of``.  TRACED.
        n: the grid shape.  STATIC.

    Returns:
        ``f64[min(n)//2 + 1]`` indexed by integer wavenumber, with ``E[0]`` the
        (dropped) mean and ``sum(E) == 0.5 * mean(|u - <u>|^2)`` by Parseval.

    All three velocity components are included whatever ``D`` is, because a DSMC
    velocity field is genuinely three-component even in a 1-D box (section 0.2) and
    the transverse components carry real energy.

    The same statistical-noise floor described in :func:`energy_spectrum_1d`
    applies, and it is worse here: shell ``k`` in ``D`` dimensions averages
    ``~k^(D-1)`` modes, so the noise floor *falls* with ``k`` as the shell count
    grows, which can be mistaken for a physical decay.  Plot the floor.
    """
    C = u.shape[0]
    field = u.reshape(*n, 3) - jnp.mean(u, axis=0)
    axes = tuple(range(len(n)))
    uk = jnp.fft.fftn(field, axes=axes) / C
    e = 0.5 * jnp.sum(jnp.abs(uk) ** 2, axis=-1).reshape(-1)
    idx, nb = spectrum_bins(n)
    return jax.ops.segment_sum(e, idx, num_segments=nb + 1)[:nb]


def zero_accumulator(grid: GridSpec, mass) -> MomentAccumulator:
    """An empty accumulator sized for ``grid``.  Host-side setup.  ``mass``: the scalar mass
    of a single species, or the table ``f64[S]`` of a mixture."""
    C = num_cells(grid)
    return MomentAccumulator(
        nrho=jnp.zeros((C,), dtype=jnp.float64),
        u=jnp.zeros((C, 3), dtype=jnp.float64),
        temp=jnp.zeros((C,), dtype=jnp.float64),
        P=jnp.zeros((C, 3, 3), dtype=jnp.float64),
        q=jnp.zeros((C, 3), dtype=jnp.float64),
        count=jnp.zeros((C,), dtype=jnp.float64),
        n_samples=jnp.asarray(0.0, dtype=jnp.float64),
        mass=jnp.asarray(mass, dtype=jnp.float64),
        rho=jnp.zeros((C,), dtype=jnp.float64) if jnp.size(mass) > 1 else None,
    )


def merge_accumulators(a: MomentAccumulator, b: MomentAccumulator) -> MomentAccumulator:
    """Merge centered sufficient statistics without subtracting bulk kinetic energy.

    Both accumulators must use the same mass and fixed cell measures/weights.
    P and q store sums of centered pressure and heat-flux numerators; u is the
    pooled density-weighted mean. Translation terms include bulk fluctuations.
    """
    # velocities average by mass: by number with one species, by mass density in a mixture
    wa, wb = (a.nrho, b.nrho) if a.rho is None else (a.rho, b.rho)
    w = wa + wb
    inv = jnp.where(w > 0, 1 / jnp.maximum(w, jnp.finfo(w.dtype).tiny), 0.0)
    delta = b.u - a.u
    u = a.u + (wb * inv)[:, None] * delta
    da, db = a.u - u, b.u - u

    def shifted(acc, d):
        outer = d[:, :, None] * d[:, None, :]
        rho = acc.mass * acc.nrho if acc.rho is None else acc.rho
        pressure = acc.P + rho[:, None, None] * outer
        heat = acc.q + 0.5 * (
            jnp.trace(acc.P, axis1=1, axis2=2)[:, None] * d
            + 2 * jnp.einsum("nij,nj->ni", acc.P, d)
            + rho[:, None] * d * jnp.sum(d * d, axis=1)[:, None]
        )
        return pressure, heat

    pa, qa = shifted(a, da)
    pb, qb = shifted(b, db)
    pressure = pa + pb
    return MomentAccumulator(
        nrho=a.nrho + b.nrho,
        u=u,
        temp=jnp.trace(pressure, axis1=1, axis2=2) / (3 * K_BOLTZ),
        P=pressure,
        q=qa + qb,
        count=a.count + b.count,
        n_samples=a.n_samples + b.n_samples,
        mass=a.mass,
        rho=None if a.rho is None else w,
    )


def accumulate(acc: MomentAccumulator, m: CellMoments) -> MomentAccumulator:
    """Pool raw particle statistics; empty samples affect density, not mean velocity."""
    one = MomentAccumulator(
        nrho=m.nrho,
        u=m.u,
        temp=m.temp,
        P=m.P,
        q=m.q,
        count=m.count,
        n_samples=jnp.float64(1),
        mass=acc.mass,
        rho=m.rho,
    )
    return merge_accumulators(acc, one)


def finalize(acc: MomentAccumulator) -> CellMoments:
    """Normalize pooled moments; occupancy masks are available as count > 0."""
    inv = jnp.where(acc.n_samples > 0, 1 / jnp.maximum(acc.n_samples, 1.0), 0.0)
    temp = jnp.where(
        acc.nrho > 0, acc.temp / jnp.maximum(acc.nrho, jnp.finfo(jnp.float64).tiny), 0.0
    )
    return CellMoments(
        nrho=acc.nrho * inv,
        u=acc.u,
        temp=temp,
        P=acc.P * inv,
        q=acc.q * inv,
        count=acc.count * inv,
        rho=None if acc.rho is None else acc.rho * inv,
    )


def pressure_scalar(m: CellMoments) -> jax.Array:
    """``trace(P)/3``, ``f64[C]`` [Pa].

    **Not a physics check.**  Spec section 10.1: ``temp`` is *defined* from the
    same ``<|c|^2>`` that forms ``trace(P)``, so ``trace(P)/3 == nrho k T`` is
    an identity by construction.  It is worth asserting as a typo/refactor
    regression guard and worth nothing as validation; the real test of ``P`` is
    against the analytic Chapman-Enskog stress at a known shear rate (M4).
    """
    return jnp.trace(m.P, axis1=-2, axis2=-1) / 3.0
