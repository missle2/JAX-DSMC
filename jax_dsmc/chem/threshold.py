"""Derivatives of the reacting weights with respect to activation energies and cut-off heats.

A reaction opens at ``E = e*``, ``e* = max(Ea, -heat)``, with probability ``~ (E - Ea)^a``, and
``a`` is 0 or negative for most of ``air.tce``: the pointwise derivative misses a boundary term
(``a <= 0``) or has infinite variance (``a <= 1/2``).  The term needs the density ``h(E)`` of
pairs (times the bracket ``D``) at the threshold, which a set of virtual pairs only gives by
smoothing.

**Kernel.**  For ``0 < S = E - e* < delta`` replace ``d p / d Ea`` by the function
``g(S) = sum_m c_m (S / kT)^m``, ``m = 0 .. ORDER``, that is exact, ``integral of g h = d / dEa
integral of p h``, for every ``h(E) = E^s exp(-E / kT) (S / kT)^m``.  Beyond ``delta`` the
pointwise derivative is used.  Since the pairs of an equilibrium gas have ``h = E^s exp(-E / kT)``
times a smooth ``D``, with ``s = z + 3/2 - omega``, the estimator has no bias there up to the
curvature of ``D`` over the band, and the band can be wide: ``delta = 1.5 kT``.  Among the functions
that satisfy these conditions ``g`` has the smallest mean square.  Out of equilibrium the
polynomial absorbs the wrong temperature (measured in tests/test_chem_threshold.py).

The conditions are integrals of the forward's own probabilities over ``S``, with the pair's other
coordinates fixed, so clipping, both channel rules, the boosted third body and the other
reactions of the pair are included: opening one reaction can displace another.

**Which derivative.**  ``Ea`` raised alone, or for a dissociation (``heat = -Ea``) ``Ea`` and
``-heat`` raised together: the same threshold term.  Lowering ``Ea`` alone below ``-heat`` leaves
a kink and has no two-sided derivative.  ``heat`` alone moves the threshold only where
``-heat > Ea``; at ``heat = -Ea`` the derivative is that of raising ``heat``, which has none.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from jax_dsmc.chem import increments, tce
from jax_dsmc.constants import K_BOLTZ

jax.config.update("jax_enable_x64", True)

ORDER = 2
"""Highest power of the kernel.  1: half the variance, 6 % bias at a wrong temperature."""
WIDTH = 1.5
"""Band width over ``k T``.  2 has a quarter less variance, but 3.6 % bias for the exponent -1/2 at
pairs 1.5 times hotter than told."""
NODES = 48
GRADING = 4
"""Quadrature nodes in ``t``, ``S = delta t^GRADING``: resolves ``S^a`` for ``a > -3/4``."""


def _nodes(n):
    """``(S / delta, weight / delta)`` of the band quadrature."""
    x, w = np.polynomial.legendre.leggauss(n)
    t, w = 0.5 * (x + 1.0), 0.5 * w
    return t**GRADING, w * GRADING * t ** (GRADING - 1)


def _shifted(t, rx, cfg, pairs, etrans, ea):
    """Raw probabilities at ``etrans`` with activation energies ``ea``."""
    return increments.raw_probabilities(t, dataclasses.replace(rx, ea=ea), cfg, pairs, etrans)


def _raw_and_slopes(t, rx, cfg, pairs, etrans):
    """Raw probabilities, their slopes in ``E`` with ``E - Ea`` held, and at fixed ``Ea``."""
    at = functools.partial(_shifted, t, rx, cfg, pairs)
    one, zero = (jnp.ones_like(etrans), jnp.ones_like(rx.ea)), jnp.zeros_like(rx.ea)
    p, held = jax.jvp(at, (etrans, rx.ea), one)
    _, moving = jax.jvp(at, (etrans, rx.ea), (one[0], zero))
    return p, held, moving


def _pick(mask, a, b):
    return tuple(jnp.where(mask, x, y) for x, y in zip(a, b, strict=True))


def _opened(cfg, p, slope, mask):
    """What reaction ``mask`` changes in the effective probabilities, and the derivative of that
    along ``slope``."""
    chance = functools.partial(increments.total_chance, cfg)
    zero = tuple(jnp.zeros_like(x) for x in p)
    with_it, d_with = jax.jvp(chance, p, slope)
    without, d_without = jax.jvp(chance, _pick(mask, zero, p), _pick(mask, zero, slope))
    return with_it - without, d_with - d_without


def _solve(gram, rhs):
    """``gram^-1 rhs`` for small positive definite ``gram f64[..., M, M]``, ``rhs f64[..., M, L]``,
    by elimination without pivoting."""
    m = gram.shape[-1]
    rows = [jnp.concatenate([gram, rhs], axis=-1)[..., k, :] for k in range(m)]
    for k in range(m):
        rows[k] = rows[k] / rows[k][..., k : k + 1]
        for i in range(m):
            if i != k:
                rows[i] = rows[i] - rows[i][..., k : k + 1] * rows[k]
    return jnp.stack([r[..., m:] for r in rows], axis=-2)


class _Band(NamedTuple):
    """One reaction column of every pair, ``[B]``."""

    present: jax.Array
    cut: jax.Array  # e*, J; 0 where neither derivative needs the band
    moves: jax.Array  # raising Ea moves the threshold
    jumps: jax.Array  # -heat is the threshold and lies above Ea
    kt: jax.Array
    power: jax.Array  # s of the equilibrium density of E
    above: jax.Array  # E - e*
    start: jax.Array  # relative energy that puts E at e*, the internal energies held


def _band(t, rx, cfg, pairs, etrans, column, temp):
    s1, s2 = pairs.one.species, pairs.two.species
    ecc, z = tce.collision_energy(
        t, rx, cfg, s1, s2, etrans, pairs.one.internal, pairs.two.internal
    )
    rid = jnp.asarray(rx.pair_array())[s1, s2][:, column]
    r = jnp.maximum(rid, 0)
    ea, floor = rx.ea[r], -rx.heat[r]
    present = (rid >= 0) & (s1 >= 0) & (s2 >= 0)
    moves = present & (ea >= floor) & (ea >= 0.0)
    jumps = present & (floor > ea) & (floor > 0.0)
    cut = jnp.where(moves | jumps, jnp.maximum(ea, floor), 0.0)
    power = z[:, column] + 1.5 - t.vss.omega[s1, s2]
    e = ecc[:, column]
    # exact for e* = 0 without internal energy, where 1 / E terms cancel at the lowest nodes
    start = cut - (e - etrans)
    return _Band(present, cut, moves, jumps, K_BOLTZ * temp, power, e - cut, start)


def _basis(band, x, order):
    """``(rho, basis, k T d basis / d E)`` at ``S = x k T``, ``x f64[n, 1]``: the equilibrium
    density ``[n, B]`` up to a factor, and its products with ``x^m``, ``[n, B, M]``."""
    m = jnp.arange(order + 1)
    e = band.cut + x * band.kt
    rho = jnp.exp(band.power * jnp.log(e / (band.cut + band.kt)) - x)
    dlog = band.power * band.kt / e - 1.0
    power, slope = x[..., None] ** m, m * x[..., None] ** jnp.maximum(m - 1, 0)
    return rho, rho[..., None] * power, rho[..., None] * (power * dlog[..., None] + slope)


def _kernel(t, rx, cfg, pairs, band, mask, width, order, nodes):
    """Coefficients ``f64[2, B, M, L]`` of ``g`` in powers of ``S / kT``, times ``kT``: derivative
    with respect to ``Ea`` where it moves the threshold, to ``heat`` where ``-heat`` is it."""
    x, w = _nodes(nodes)
    x = jnp.asarray(np.append(x, [1.0, 1e-12]))[:, None] * width  # S / kT; last: the edges
    w = jnp.asarray(w)[:, None, None] * width
    p, held, moving = _raw_and_slopes(t, rx, cfg, pairs, band.start + x * band.kt)
    f, df = _opened(cfg, p, _pick(mask, held, moving), mask)
    rho, basis, moved = _basis(band, x, order)
    n, last = nodes, nodes + 1
    gram = jnp.einsum("nbm,nbk->bmk", w * basis[:n], basis[:n] / rho[:n, :, None])
    df = df * band.kt[:, None]
    ea = jnp.einsum("nbm,nbl->bml", w * moved[:n], f[:n])
    ea = ea + jnp.einsum("nbm,nbl->bml", w * basis[:n], df[:n])
    ea = ea - basis[n][:, :, None] * f[n][:, None, :]
    heat = basis[last][:, :, None] * f[last][:, None, :]
    return jnp.stack([_solve(gram, ea), _solve(gram, heat)])


def slopes(t, rx, cfg, pairs, temp, width=WIDTH, order=ORDER, nodes=NODES):
    """``(d_ea, d_heat)``, each ``f64[B, L, L]``: entry ``[b, r, l]`` is the estimator of the
    derivative of the effective probability of the pair's reaction ``l`` (two- and three-body
    parts together) with respect to ``Ea`` or ``heat`` of its reaction ``r``.

    Unbiased only when averaged over pairs whose energies have a density.  ``pairs``: ordered
    (:func:`increments.ordered`); ``temp f64[B]`` a temperature of the cell's pairs, K."""
    etrans = increments.relative_energy(t, pairs)
    p, held, moving = _raw_and_slopes(t, rx, cfg, pairs, etrans)
    by_ea = tuple(a - b for a, b in zip(held, moving, strict=True))
    zero = tuple(jnp.zeros_like(a) for a in p)
    out = []
    for r in range(p[0].shape[-1]):
        band = _band(t, rx, cfg, pairs, etrans, r, temp)
        mask = jnp.arange(p[0].shape[-1]) == r
        c = _kernel(t, rx, cfg, pairs, band, mask, width, order, nodes)
        x = band.above / band.kt
        inside = (x > 0.0) & (x < width)
        powers = jnp.where(inside, x, 0.0)[:, None] ** jnp.arange(order + 1)
        g = jnp.einsum("abml,bm->abl", c, powers) / band.kt[:, None]
        chance = functools.partial(increments.total_chance, cfg)
        point = jax.jvp(chance, p, _pick(mask, by_ea, zero))[1]
        ea = jnp.where((band.moves & inside)[:, None], g[0], point)
        heat = jnp.where((band.jumps & inside)[:, None], g[1], 0.0)
        there = band.present[:, None]
        out.append((jnp.where(there, ea, 0.0), jnp.where(there, heat, 0.0)))
    return jnp.stack([a for a, _ in out], axis=1), jnp.stack([b for _, b in out], axis=1)


def energy_slopes(t, rx, cfg, pairs, temp, by=None):
    """``f64[B, L]``: estimator of the derivative of the effective probabilities with respect to
    the pair's collision energy ``E``, the thresholds held: what a parameter that moves ``E`` at
    fixed velocities needs, e.g. ``theta_v`` when level energies count (``partial_energy`` no).

    Raising ``E`` is lowering every ``Ea`` and ``-heat`` with ``E - Ea`` held.  ``by``:
    :func:`slopes` of the same pairs if already there."""
    etrans = increments.relative_energy(t, pairs)
    d_ea, d_heat = slopes(t, rx, cfg, pairs, temp) if by is None else by
    p, held, _ = _raw_and_slopes(t, rx, cfg, pairs, etrans)
    along = jax.jvp(functools.partial(increments.total_chance, cfg), p, held)[1]
    return along - jnp.sum(d_ea, axis=1) + jnp.sum(d_heat, axis=1)
