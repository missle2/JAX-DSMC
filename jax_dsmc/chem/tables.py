"""Species and reaction tables: traced floats, static topology.

``SpeciesData`` / ``ReactionData`` hold the *primitive* constants of SPARTA's input files.
:func:`build_species` derives the tables the solver reads.  Differentiate **through**
``build_species``: a gradient with respect to a built table loses the paths through the
derived fields (the rule of :func:`jax_dsmc.collide.vss.species_params`).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.tree_util import register_dataclass

from jax_dsmc.collide.vss import species_params
from jax_dsmc.state import SpeciesParams, static_field

jax.config.update("jax_enable_x64", True)

DISSOCIATION, EXCHANGE, RECOMBINATION = "D", "E", "R"
NONE = -1
ANY_ATOM, ANY_MOLECULE = -1, -2
"""SPARTA's codes for a recombination's third body ``atom`` / ``mol``."""


@register_dataclass
@dataclass(frozen=True)
class SpeciesData:
    """Primitive constants of ``S`` species (``.species`` and ``.vss`` files)."""

    mass: jax.Array  # f64[S], kg
    diam: jax.Array  # f64[S], m
    omega: jax.Array  # f64[S]
    tref: jax.Array  # f64[S], K
    alpha: jax.Array  # f64[S]
    rotrel: jax.Array  # f64[S], constant rotational exchange probability 1/Z
    vibrel: jax.Array  # f64[S, M], constant vibrational exchange probability per mode
    vibtemp: jax.Array  # f64[S, M], characteristic temperature per mode, K
    zrot_inf: jax.Array  # f64[S], variable-relaxation constants (0 when not given)
    tstar: jax.Array  # f64[S]
    vibc1: jax.Array  # f64[S]
    vibc2: jax.Array  # f64[S]
    pair_value: jax.Array  # f64[4, S, S], explicit cross-pair diam/omega/tref/alpha
    names: tuple = static_field()
    rotdof: tuple = static_field()
    vibdof: tuple = static_field()
    pair_given: tuple = static_field(default=())
    """``(i, j)``, ``i < j``: the pairs whose ``pair_value`` replaces the mixing rule."""


@register_dataclass
@dataclass(frozen=True)
class SpeciesTable:
    """What the solver reads: the VSS pair tables plus the internal-energy constants."""

    vss: SpeciesParams
    rotrel: jax.Array
    vibrel: jax.Array
    vibtemp: jax.Array
    zrot_inf: jax.Array
    tstar: jax.Array
    vibc1: jax.Array
    vibc2: jax.Array
    names: tuple = static_field()
    rotdof: tuple = static_field()
    vibdof: tuple = static_field()

    @property
    def n_species(self):
        return len(self.names)


@register_dataclass
@dataclass(frozen=True)
class ReactionData:
    """``R`` active gas reactions (``.tce``), in file order.

    ``z, ea, a, b, heat`` are the file's five numbers (heat > 0: released).  They are **not**
    pre-multiplied as SPARTA's ``ReactBird::init`` does: :mod:`jax_dsmc.chem.tce` forms the
    prefactor from the primitives, so gradients reach every one.
    """

    z: jax.Array
    ea: jax.Array
    a: jax.Array
    b: jax.Array
    heat: jax.Array
    formula: tuple = static_field()
    kind: tuple = static_field()
    reactants: tuple = static_field()
    """``((i, j), ...)``."""
    products: tuple = static_field()
    """``((p0, p1, p2), ...)``: the species slot I, slot J and the new slot K take, ``-1``
    absent.  A recombination has ``p1 = p2 = -1``; its third body is in ``third``."""
    third: tuple = static_field()
    """Per reaction: ``None`` (not a recombination, or any third body), a species index, or
    ``ANY_ATOM`` / ``ANY_MOLECULE``."""
    pairs: tuple = static_field()
    """``pairs[i][j]``: the reaction indices of a colliding pair, in file order; symmetric."""
    recomb_of: tuple = static_field()
    """``recomb_of[i][j][k]``: the most specific recombination of ``i + j`` with third body
    ``k`` (explicit, then atom/mol, then any), ``-1`` for none."""

    @property
    def n_reactions(self):
        return len(self.kind)

    @property
    def max_per_pair(self):
        return max((len(c) for row in self.pairs for c in row), default=0)

    def pair_array(self):
        """``i32[S, S, L]`` of ``pairs`` padded with ``-1``."""
        s, width = len(self.pairs), max(1, self.max_per_pair)
        out = np.full((s, s, width), NONE, np.int32)
        for i, row in enumerate(self.pairs):
            for j, ids in enumerate(row):
                out[i, j, : len(ids)] = ids
        return out


@register_dataclass
@dataclass(frozen=True)
class SurfReactionData:
    """``R`` active ``surf_react prob`` reactions, in file order."""

    prob: jax.Array
    heat: jax.Array
    formula: tuple = static_field()
    kind: tuple = static_field()
    reactant: tuple = static_field()
    products: tuple = static_field()
    """``((p0, p1), ...)``: what the hitting slot and the new slot become, ``-1`` absent."""
    of_species: tuple = static_field()
    """``of_species[s]``: the reactions of species ``s``, in file order."""


def _pair_table(x, given, value):
    """SPARTA's rule: the arithmetic mean, unless the file gives the cross pair."""
    mean = 0.5 * (x[:, None] + x[None, :])
    if not given:
        return mean
    mask = np.zeros(mean.shape, bool)
    for i, j in given:
        mask[i, j] = mask[j, i] = True
    return jnp.where(mask, value, mean)


def build_species(data: SpeciesData) -> SpeciesTable:
    """Derived tables of ``data`` (traced: differentiate through this call)."""
    pair = [
        _pair_table(x, data.pair_given, data.pair_value[k])
        for k, x in enumerate((data.diam, data.omega, data.tref, data.alpha))
    ]
    return SpeciesTable(
        vss=species_params(data.mass, *pair),
        rotrel=data.rotrel,
        vibrel=data.vibrel,
        vibtemp=data.vibtemp,
        zrot_inf=data.zrot_inf,
        tstar=data.tstar,
        vibc1=data.vibc1,
        vibc2=data.vibc2,
        names=data.names,
        rotdof=data.rotdof,
        vibdof=data.vibdof,
    )
