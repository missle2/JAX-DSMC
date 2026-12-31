"""Wall models of :mod:`jax_dsmc.chem.track` without a surface state.

:class:`SurfaceWall`: ``surf_collide diffuse`` (``acc < 1``: partly specular) with no chemistry,
``surf_react prob`` or ``surf_react global``.  :class:`StickingWallModel`: a diffuse wall that
holds a particle for an exponential residence time.  The kernels are :mod:`jax_dsmc.chem.surface`.

Both take a :class:`WallInput` as traced parameters, so gradients reach the wall temperature and,
through :func:`jax_dsmc.chem.surface.probabilities`, the reaction data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.tree_util import register_dataclass

from jax_dsmc.chem import surface
from jax_dsmc.chem.energy import ChemStatic
from jax_dsmc.chem.tables import NONE, SpeciesTable
from jax_dsmc.chem.track import HitResult, Hits, WallModel

jax.config.update("jax_enable_x64", True)


@register_dataclass
@dataclass(frozen=True)
class WallInput:
    """Traced parameters of a wall."""

    species: SpeciesTable
    temp: jax.Array  # scalar or f64[n_elements], K (by surface id)
    acc: jax.Array = 1.0  # as temp
    chem: object = None  # SurfReactionData, GlobalReaction or None
    sticking: surface.StickingWall | None = field(default=None)
    velocity: jax.Array | None = None  # f64[3] or f64[n_elements, 3], tangential, m/s


def wall_at(params: WallInput, element) -> surface.Wall:
    """The wall state at each hit."""
    temp, acc = jnp.asarray(params.temp, float), jnp.asarray(params.acc, float)
    velocity = params.velocity
    if velocity is not None and velocity.ndim == 2:
        velocity = velocity[element]
    return surface.Wall(
        temp[element] if temp.ndim else temp, acc[element] if acc.ndim else acc, velocity
    )


def n_reactions(chem) -> int:
    """Length of :class:`SurfaceWall`'s ``wstate``."""
    if isinstance(chem, surface.GlobalReaction):
        return 2
    return max(1, 0 if chem is None else len(chem.formula))


@dataclass(frozen=True)
class SurfaceWall(WallModel):
    """``wstate``: ``f64[R]``, reactions since the start (``R``: :func:`n_reactions`; for
    ``global``: destroy, create)."""

    cfg: ChemStatic
    n_uniforms: int

    @classmethod
    def build(cls, t: SpeciesTable, cfg: ChemStatic):
        return cls(cfg, surface.n_uniforms_hit(t, cfg))

    def start(self, params: WallInput, n_elements: int):
        return jnp.zeros(n_reactions(params.chem))

    def hit(self, params: WallInput, wstate, hits: Hits):
        t, chem, s = params.species, params.chem, jnp.maximum(hits.species, 0)
        reaction, out_i, out_j = surface.wall_hit(
            t, self.cfg, chem, wall_at(params, hits.element), s, hits.v, hits.internal,
            hits.normal, hits.u,
        )  # fmt: skip
        if chem is None or isinstance(chem, surface.GlobalReaction):
            heat = jnp.zeros(s.shape)
        else:
            heat = surface.reaction_heat(chem, reaction)
        at = jnp.where(hits.on & (reaction >= 0), reaction, wstate.shape[0])
        wstate = wstate.at[at].add(1.0, mode="drop")
        return wstate, HitResult(out_i, out_j, heat, None, reaction)


class Stuck(NamedTuple):
    """``wstate`` of :class:`StickingWallModel`: events since the start."""

    stuck: jax.Array
    released: jax.Array


@dataclass(frozen=True)
class StickingWallModel(WallModel):
    """``WallInput.sticking``: a hit sticks with probability ``stick[s]`` and the particle leaves
    after ``Exp(tau[s])``, re-emitted diffusely; else it is re-emitted at once."""

    cfg: ChemStatic
    n_uniforms: int
    holds = True

    @classmethod
    def build(cls, t: SpeciesTable, cfg: ChemStatic):
        return cls(cfg, 1 + surface.n_uniforms_reemit(t, cfg))

    def start(self, params: WallInput, n_elements: int):
        return Stuck(jnp.float64(0.0), jnp.float64(0.0))

    def _reemit(self, params: WallInput, hits: Hits, u):
        s = jnp.where(hits.on, hits.species, NONE)
        wall = wall_at(params, hits.element)
        return surface.reemit(
            params.species, self.cfg, wall, s, hits.v, hits.internal, hits.normal, u
        )  # fmt: skip

    def hit(self, params: WallInput, wstate: Stuck, hits: Hits):
        s = jnp.maximum(hits.species, 0)
        hold = hits.on & surface.sticks(params.sticking, s, hits.u[:, 0])
        out = self._reemit(params, hits, hits.u[:, 1:])
        none = jnp.full_like(out.species, NONE)
        nobody = surface.Outgoing(none, *jax.tree.map(jnp.zeros_like, out[1:]))
        wstate = wstate._replace(stuck=wstate.stuck + jnp.sum(hold))
        return wstate, HitResult(out, nobody, jnp.zeros(s.shape), hold)

    def release(self, params: WallInput, species, available, u):
        return surface.release(params.sticking, species, available, u)

    def emit(self, params: WallInput, wstate: Stuck, hits: Hits):
        wstate = wstate._replace(released=wstate.released + jnp.sum(hits.on))
        return wstate, self._reemit(params, hits, hits.u[:, : self.n_uniforms - 1])
