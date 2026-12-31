"""The gas-phase collision increment of a virtual pair: elastic, exchange, reactions, third body.

Interface.  Everything is a pure function of a pair batch, a value field, the tables and uniforms.

* :class:`Pairs`: ``one`` (the particle that receives the increment), ``two`` (its virtual
  partner) and ``third`` (a virtual third body), each :class:`value.Points` of ``B`` rows, and the
  number density.  Species -1 for no third body; a row without ``one`` or ``two`` gives 0.
* :func:`uniforms` draws what ``B`` rows need.
* :func:`increment` returns :class:`Increment` ``(two, three, density)``, each ``f64[B, R]``.

With ``w = q / Sigma * 2 n_att / N_c / (K S)`` the weight of a virtual pair (chem_adjoint.tex,
eq. virtual) and ``v = q / Sigma * n_att / N_c / (K_3 S)`` (eq. thirdbody)::

    reactant role    lambda_i += w (two + three)
    third-body role  lambda_i += v three,   for a pair that excludes i, with third = i
    clipping         every member of the cell += sum over the cell's reactant rows of
                     w / 2 (density - three) / N_c;  0 unless a boosted probability is clipped
    volume           dJ = - dV / V  sum over reactant rows of  w / 2 (two + three + density)

``two`` is the bracket of the elastic branch plus the two-body reactions, ``three`` what the third
body adds, ``density = d three / d log n`` (equal to ``three`` while the boosted total is below 1).

**Estimator.**  The elastic (exchange) branch is always evaluated, and one reacting branch, column
``l`` drawn with probability ``pi_l`` and weighted by ``p_l / pi_l``.  The branches come from the
forward's own kernels (``collide.collide_pair``, ``tce.probabilities``) with common uniforms.  The
forward calls either particle I with probability 1/2, and products take I's and J's positions, so
the order is drawn too.  Queries per row: 2 elastic, at most 3 reacting (none, species -1, where
no reaction is open), 3 values before (none with ``own``).

**Splitting the pass.**  Few pairs can react, so the reacting part of a random partner is rare and
large.  ``parts = "elastic"`` and ``"reactions"`` give the two terms of ``two + three``, whose sum
is the whole: evaluate the first with random partners and the second with a partner chosen by
:func:`focus` in proportion to its reaction rate, which costs probabilities of many candidates but
queries for one.

**Discrete levels** work as they are: the level is drawn by the forward's kernel, which is
unbiased for a value.  A sum over levels instead needs :func:`branches`, :func:`products` and
:func:`combine`, which are separate for that purpose.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from jax_dsmc.chem import collide, energy, tce
from jax_dsmc.chem.tables import NONE, RECOMBINATION
from jax_dsmc.chem.value import Points
from jax_dsmc.collide.vss import collision_rate

jax.config.update("jax_enable_x64", True)

EVEN_SHARE = 0.2
"""Part of the reacting branch's draw that ignores the probabilities: it keeps the weights of
derivatives bounded where one of several open reactions has a small probability."""


class Pairs(NamedTuple):
    """``B`` virtual pairs, each with a virtual third body (species -1: none)."""

    one: Points
    two: Points
    third: Points | None
    density: jax.Array  # f64[B], N_c F_num / V_c


class Uniforms(NamedTuple):
    """Uniforms of ``B`` rows.  ``chi``, ``eps``, ``energy``, ``split`` as ``collide.Draws``."""

    order: jax.Array
    channel: jax.Array
    mode: jax.Array  # which exchange decision pair_params flips
    chi: jax.Array
    eps: jax.Array
    energy: jax.Array  # f64[B, width]
    split: jax.Array  # f64[B, 0 or N_SPLIT]


class Increment(NamedTuple):
    """See the module docstring; each ``f64[B, R]``."""

    two: jax.Array
    three: jax.Array
    density: jax.Array


class Chances(NamedTuple):
    """Effective probabilities of a pair's reactions given a collision, ``f64[B, L]``."""

    two: jax.Array  # without a third body
    three: jax.Array  # what the third body adds; negative for channels it displaces
    density: jax.Array  # d three / d log n

    @property
    def total(self):
        return self.two + self.three


class Branch(NamedTuple):
    """The reacting branch drawn for each row."""

    column: jax.Array  # i32[B], in the pair's list
    reaction: jax.Array  # i32[B], -1: none open
    pi: jax.Array  # f64[B], probability of this draw; 1 where none is open


def has_reactions(rx, cfg):
    """Whether collisions change species (statically)."""
    return rx is not None and rx.n_reactions > 0 and not cfg.tally_only


def recombines(rx):
    return rx is not None and RECOMBINATION in rx.kind


def uniform_widths(t, rx, cfg):
    """``(width of energy, width of split)``."""
    width = energy.n_uniforms_exchange(t, cfg)
    if not has_reactions(rx, cfg):
        return width, 0
    split = collide.N_SPLIT if cfg.dissociation_scatter == "two_stage" else 0
    return max(width, energy.n_uniforms_dispose(t, cfg)), split


def uniforms(key, n, t, rx, cfg) -> Uniforms:
    """:class:`Uniforms` of ``n`` rows."""
    width, split = uniform_widths(t, rx, cfg)
    u = jax.random.uniform(key, (n, 5 + width + split), jnp.float64)
    return Uniforms(*(u[:, k] for k in range(5)), u[:, 5 : 5 + width], u[:, 5 + width :])


# --- choosing a partner that can react ----------------------------------------


def focus(rate, u):
    """One of ``K`` candidate partners per row, drawn in proportion to ``rate f64[B, K] >= 0``.

    ``(k i32[B], factor f64[B])``: with the weight ``w`` a random partner would have, the chosen
    one gets ``factor * w``, ``factor = mean(rate) / rate[k]``; 0 where no candidate can react.
    ``rate`` must be positive wherever the reacting part or a wanted derivative is not zero
    (:func:`reaction_rate` is, but for the threshold kernel of ``Ea`` very close to the edge)."""
    running = jnp.cumsum(rate, axis=-1)
    total = running[..., -1]
    k = jnp.sum(running <= (u * total)[..., None], axis=-1)
    k = jnp.minimum(k, rate.shape[-1] - 1).astype(jnp.int32)
    drawn = at_column(rate, k)
    some = drawn > 0.0
    mean = total / rate.shape[-1]
    return k, jnp.where(some, mean / jnp.where(some, drawn, 1.0), 0.0)


def reaction_rate(t, rx, cfg, pairs):
    """``f64[B]``: cross-section rate times the size of the reaction probabilities of ordered
    pairs, plus a hundredth for every open reaction so that weak ones are met too."""
    one, two = pairs.one, pairs.two
    q = collision_rate(one.v, two.v, one.species, two.species, t.vss)
    p = chances(t, rx, cfg, pairs)
    size = p.two + jnp.abs(p.three)
    return q * jnp.sum(size + 0.01 * (size > 0.0), axis=-1)


# --- the pair ---------------------------------------------------------------


def _none_like(points):
    return points._replace(species=jnp.full_like(points.species, NONE))


def ordered(pairs: Pairs, u: Uniforms) -> Pairs:
    """The pair with ``one`` as the forward's particle I or, half of the time, J; the third body
    filled in, and removed where the pair itself is missing."""
    swap = u.order < 0.5
    here = (pairs.one.species >= 0) & (pairs.two.species >= 0)
    third = _none_like(pairs.one) if pairs.third is None else pairs.third
    third = third._replace(species=jnp.where(here, third.species, NONE))
    one = collide._where(swap, pairs.two, pairs.one)
    two = collide._where(swap, pairs.one, pairs.two)
    return Pairs(one, two, third, pairs.density)


def relative_energy(t, pairs):
    """``f64[B]`` relative translational energy of the two reactants."""
    one, two = pairs.one, pairs.two
    return collide._relative_energy(t, one.species, two.species, one.v, two.v)


def raw_probabilities(t, rx, cfg, pairs, etrans):
    """TCE probabilities ``(without, with)`` the third body, ``f64[..., L]``.

    ``etrans`` may have leading axes in front of the batch."""
    shape = jnp.shape(etrans)
    fit = functools.partial(jnp.broadcast_to, shape=shape)
    s1, s2, s3 = (fit(p.species) for p in (pairs.one, pairs.two, pairs.third))
    internal = [jax.tree.map(functools.partial(_lead, shape), p.internal)
                for p in (pairs.one, pairs.two)]  # fmt: skip
    ask = functools.partial(tce.probabilities, t, rx, cfg, s1, s2, etrans, *internal)
    here = ((s1 >= 0) & (s2 >= 0))[..., None]
    alone = jnp.where(here, ask(jnp.full_like(s3, NONE), fit(pairs.density)), 0.0)
    if not recombines(rx):
        return alone, alone
    return alone, jnp.where(here, ask(s3, fit(pairs.density)), 0.0)


def _lead(shape, a):
    return jnp.broadcast_to(a, shape + a.shape[1:])


def total_chance(cfg, alone, offered):
    """Effective probabilities from the raw ones: the forward offers a third body with
    probability ``1 / recomb_boost`` (eq. boost)."""
    p = tce.selection_probabilities(alone, cfg)
    return p + (tce.selection_probabilities(offered, cfg) - p) / cfg.recomb_boost


def chances(t, rx, cfg, pairs) -> Chances:
    """:class:`Chances` of ordered pairs."""
    alone, offered = raw_probabilities(t, rx, cfg, pairs, relative_energy(t, pairs))
    two = tce.selection_probabilities(alone, cfg)
    if not recombines(rx):
        return Chances(two, jnp.zeros_like(two), jnp.zeros_like(two))
    select = functools.partial(tce.selection_probabilities, cfg=cfg)
    boosted, slope = jax.jvp(select, (offered,), (offered - alone,))
    return Chances(two, (boosted - two) / cfg.recomb_boost, slope / cfg.recomb_boost)


def draw_branch(rx, pairs, p: Chances, u) -> Branch:
    """Draw one reaction per row, mostly in proportion to its probability."""
    size = p.two + jnp.abs(p.three)
    open_ = size > 0.0
    any_open = jnp.any(open_, axis=-1)
    total = jnp.where(any_open, jnp.sum(size, axis=-1), 1.0)[..., None]
    count = jnp.maximum(jnp.sum(open_, axis=-1), 1)[..., None]
    pi = (1.0 - EVEN_SHARE) * size / total + EVEN_SHARE * open_ / count
    running = jnp.cumsum(pi, axis=-1)
    # the last open column catches a sum that rounding left below 1
    last = pi.shape[-1] - 1 - jnp.argmax(open_[..., ::-1], axis=-1)
    column = jnp.minimum(jnp.sum(running <= u[..., None], axis=-1), last).astype(jnp.int32)
    listed = jnp.asarray(rx.pair_array())[pairs.one.species, pairs.two.species]
    reaction = jnp.where(any_open, at_column(listed, column), NONE)
    return Branch(column, reaction, jnp.where(any_open, at_column(pi, column), 1.0))


def at_column(a, column):
    return jnp.take_along_axis(a, column[..., None], axis=-1)[..., 0]


# --- states after -----------------------------------------------------------


def _collide(t, rx, cfg, pairs, reaction, u):
    who = (pairs.one, pairs.two, pairs.third)
    states = ([getattr(p, f) for p in who] for f in ("species", "v", "internal"))
    return collide.collide_pair(t, rx, cfg, reaction, *states, u)


def _placed(like, out, k, here):
    """Product ``k`` of an outcome at the position of ``like``."""
    species = jnp.where(here, out.species[k], NONE)
    return like._replace(species=species, v=out.v[k], internal=out.internal[k])


def elastic_products(t, cfg, pairs, u, floor=None):
    """``(two Points, energy.Trace)`` of a collision without reaction.

    As ``collide.collide_pair`` without reaction, plus the trace of its exchange."""
    one, two = pairs.one, pairs.two
    s1, s2 = one.species, two.species
    width = energy.n_uniforms_exchange(t, cfg)
    pool, int_1, int_2, trace = energy.exchange_traced(
        t, cfg, s1, s2, relative_energy(t, pairs), one.internal, two.internal,
        u.energy[..., :width], floor=floor,
    )  # fmt: skip
    vcm = collide._centre(t, s1, s2, one.v, two.v)
    v1, v2 = collide.scatter_two(t, s1, s2, one.v - two.v, vcm, pool, u.chi, u.eps)
    here = (s1 >= 0) & (s2 >= 0)
    after = [p._replace(species=jnp.where(here, p.species, NONE), v=v, internal=e)
             for p, v, e in ((one, v1, int_1), (two, v2, int_2))]  # fmt: skip
    return tuple(after), trace


def reacting_products(t, rx, cfg, pairs, reaction, u):
    """Three :class:`Points` after ``reaction``; species -1 where absent, all three where it is
    -1.  A dissociation's third product starts at I, a third body stays where it is."""
    out = _collide(t, rx, cfg, pairs, reaction, u)
    reacts = reaction >= 0
    merged = merging(rx, reaction)
    where_third = collide._where(merged, pairs.third, pairs.one)
    places = (pairs.one, pairs.two, where_third)
    return tuple(_placed(p, out, k, reacts) for k, p in enumerate(places))


def merging(rx, reaction):
    """``bool``: the reaction is a recombination."""
    kinds = jnp.asarray(np.array([k == RECOMBINATION for k in rx.kind]))
    return (reaction >= 0) & kinds[jnp.maximum(reaction, 0)]


def ask(field, points):
    """Values of a list of :class:`Points` in one call of the field: a list of ``f64[B, R]``."""
    if not points:
        return []
    joined = jax.tree.map(_join, *points)
    return jnp.split(field.value(joined), len(points))


def _join(*parts):
    return jnp.concatenate(parts)


# --- the increment ----------------------------------------------------------


def per_row(a):
    return a[..., None]


def combine(p: Chances, branch: Branch, merges, before, elastic, reacting, weight):
    """:class:`Increment` from the values of the branches.

    ``before`` three, ``elastic`` two and ``reacting`` three arrays ``f64[B, R]``; ``weight`` of
    the elastic branch's decisions.  Returns ``(increment, elastic bracket, D)``."""
    pair = before[0] + before[1]
    plain = per_row(weight) * (elastic[0] + elastic[1] - pair)
    change = sum(reacting) - pair - jnp.where(per_row(merges), before[2], 0.0)
    difference = jnp.where(per_row(branch.reaction >= 0), change - plain, 0.0)
    share = [per_row(at_column(c, branch.column) / branch.pi) * difference for c in p]
    return Increment(plain + share[0], share[1], share[2]), plain, difference


def _own_values(own, u, pairs, merges):
    """``(values, points to ask for)``: the values before, given or to be queried."""
    if own is None:
        third = pairs.third._replace(species=jnp.where(merges, pairs.third.species, NONE))
        return None, [pairs.one, pairs.two, third]
    swap = per_row(u.order < 0.5)
    first, second = own[0], own[1]
    third = jnp.zeros_like(first) if len(own) < 3 or own[2] is None else own[2]
    return [jnp.where(swap, second, first), jnp.where(swap, first, second), third], []


def branches(t, rx, cfg, pairs, u):
    """``(Chances, Branch, merges)`` of ordered pairs."""
    p = chances(t, rx, cfg, pairs)
    branch = draw_branch(rx, pairs, p, u.channel)
    return p, branch, merging(rx, branch.reaction)


def increment(field, t, rx, cfg, pairs, u, own=None, floor=None, query=ask, parts="both"):
    """:class:`Increment` of ``B`` virtual pairs (module docstring).

    Args:
        field: anything with ``value(points) -> f64[B, R]``.
        t, rx, cfg: ``SpeciesTable``, ``ReactionData`` or ``None``, ``ChemStatic``.
        pairs, u: :class:`Pairs`, :class:`Uniforms`.
        own: ``(f64[B, R],) * 3`` or fewer, the values of ``one``, ``two``, ``third`` before, if
            known; queried otherwise.
        floor: smallest probability with which an exchange is tried (importance sampling).
        query: ``(field, list of Points) -> list of values``, e.g. one that skips absent rows.
        parts: ``"both"``, or one of ``"elastic"``, ``"reactions"`` (module docstring)."""
    pairs = ordered(pairs, u)
    after, trace = elastic_products(t, cfg, pairs, u, floor)
    if parts == "elastic" or not has_reactions(rx, cfg):
        before, todo = _own_values(own, u, pairs, jnp.zeros(u.chi.shape, bool))
        values = query(field, [*after, *todo[:2]])
        first, second = before[:2] if before else values[2:]
        plain = per_row(trace.weight) * (values[0] + values[1] - first - second)
        here = (pairs.one.species >= 0) & (pairs.two.species >= 0)
        plain = jnp.where(per_row(here), plain, 0.0)
        return Increment(plain, jnp.zeros_like(plain), jnp.zeros_like(plain))
    p, branch, merges = branches(t, rx, cfg, pairs, u)
    new = reacting_products(t, rx, cfg, pairs, branch.reaction, u)
    before, todo = _own_values(own, u, pairs, merges)
    values = query(field, [*after, *new, *todo])
    out, plain, _ = combine(
        p, branch, merges, before or values[5:], values[:2], values[2:5], trace.weight
    )
    if parts == "reactions":
        out = out._replace(two=out.two - plain)
    here = per_row((pairs.one.species >= 0) & (pairs.two.species >= 0))
    return Increment(*(jnp.where(here, a, 0.0) for a in out))
