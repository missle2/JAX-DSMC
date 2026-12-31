"""``surf_react adsorb``: gas-surface (GS) and pure-surface (PS) reactions on a surface that
stores adsorbed particles, and the ``td`` / ``cll`` scatter models.

SPARTA: ``surf_react_adsorb.cpp`` (Swaminathan Gopalan et al. 2018), ``surf_collide_td.cpp``,
``surf_collide_cll.cpp``.  Pure batched kernels, uniforms come in.

**One step.**  Each wall hit: :func:`gs_probabilities` from the counts of the *last sync*,
:func:`gs_react`, :func:`gs_scatter`, :func:`record` (adds to ``Coverage.delta``).  At the end of
every ``nsync``-th step, after collisions: :func:`sync` = commit the deltas, run the PS reactions,
commit again; then :func:`ps_emit` gives the desorbed particles, which fly for ``left`` seconds
(not ``dt``) in the next step.  (SPARTA draws that time and then overwrites it with ``dt`` in the
move, because ``add_particle`` leaves the particle marked as resident: :mod:`.adsorb_wall` does
the same by default.)

**Reproduced from SPARTA.**  The counts lag by up to ``nsync`` steps; coverage is clamped at 1 in
the adsorption factors but the count itself may exceed the sites (:func:`over_capacity`);
negative counts are clamped to 0; probabilities summing to more than 1 are divided by their sum;
in one PS call neither the rates nor the "enough reactants" test see the reactions of that call,
so several can take the same last adsorbate (:func:`commit` returns how many were invented).

**Different.**  Arrhenius factors are evaluated where they are used, so the wall temperature and
the constants are differentiable.  The PS loop has a static trip count; what is left over stays
in the clocks for the next sync and is counted.  Reactions whose type creates another number of
gas particles than their formula states are refused (SPARTA runs them).

**Gradients.**  :func:`gs_probabilities` and :func:`ps_rates` take the counts as floats and are
differentiable in them, in the constants, the wall temperature, the site density and the area.
Counts are integers: ``P(n + 1) - P(n)`` is the exact effect of one adsorbate, the derivative its
linearisation.  They differ most for second order, ``n (n - 1) / 2``, at small ``n``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.tree_util import register_dataclass

from jax_dsmc.chem import energy
from jax_dsmc.chem.energy import ChemStatic, Internal
from jax_dsmc.chem.sparta_files import _lines
from jax_dsmc.chem.surface import (
    NONE,
    U_MIN,
    Outgoing,
    choose,
    half_maxwellian,
    in_frame,
    present,
    reaction_array,
    reaction_of,
    specular,
)
from jax_dsmc.chem.surface import _pick as pick
from jax_dsmc.chem.tables import SpeciesTable
from jax_dsmc.constants import K_BOLTZ
from jax_dsmc.safe import safe_div, safe_pow, safe_sqrt
from jax_dsmc.state import static_field

jax.config.update("jax_enable_x64", True)

GS_KINDS = ("D", "E", "R", "AA", "DA", "LH1", "LH3", "CD", "ER", "CI")
PS_KINDS = ("DS", "LH2", "LH4", "SB")
ADSORBING = ("AA", "DA", "LH1", "LH3", "CD")
"""Kinds whose rate constant is multiplied by the free-site factor."""
_FIRST_PRODUCT = {"AA": "s", "DA": "sb", "LH1": "g", "LH3": "s", "CD": "b", "ER": "g", "CI": "g"}
_FIRST_PRODUCT |= {"DS": "g", "LH2": "g", "LH4": "s", "SB": "g"}
MAX_STOICH = 6
"""Largest coefficient ``SurfReactAdsorb::stoich_pow`` knows."""

NOMODEL, SPECULAR, DIFFUSE, CLL, TD = range(5)
_MODELS = {"none": NOMODEL, "specular": SPECULAR, "diffuse": DIFFUSE, "cll": CLL, "td": TD}
N_COEFF = 8
"""Scatter coefficients: ``temp`` and then ``acc`` (diffuse); ``acc_n acc_t acc_rot acc_vib``
(cll); ``barrier``, ``initenergy`` trans/rot/vib, ``bond`` trans/rot/vib (td; 0 when not given,
which is the same as SPARTA's flags)."""


class Term(NamedTuple):
    """One reactant or product of a formula, e.g. ``2O(s)``."""

    species: int
    state: str
    """``g`` gas, ``s`` adsorbed, ``b`` bulk."""
    count: int
    consumed: bool
    """``False`` for a catalytic ``(sc)`` term: its count does not change, and a rate uses the
    total coverage for it (SPARTA)."""
    column: int
    """Index into the surface species for state ``s``, else ``-1``."""


@register_dataclass
@dataclass(frozen=True)
class AdsorbReactions:
    """The active reactions of one GS or PS file, in file order."""

    a: jax.Array  # f64[R]: k = a T^b exp(-ea / T); style S has b = ea = 0
    b: jax.Array
    ea: jax.Array  # K
    order: jax.Array  # f64[R], exponent of the free-site factor (GS adsorption kinds)
    kisliuk: jax.Array  # f64[R, 3]
    energy: jax.Array  # f64[R, 2], exponents of energy (J) and cos(incidence) (CI)
    scatter: jax.Array  # f64[R, 2, N_COEFF], for the outgoing particles I and J
    formula: tuple = static_field()
    kind: tuple = static_field()
    reactants: tuple = static_field()  # ((Term, ...), ...)
    products: tuple = static_field()
    has_kisliuk: tuple = static_field()
    has_energy: tuple = static_field()
    gas: tuple = static_field()
    """``((s_i, s_j), ...)``: gas particles leaving the surface, ``-1`` for none."""
    model: tuple = static_field()
    """``((m_i, m_j), ...)``: their scatter models; ``NOMODEL``: the surface's own."""
    of_species: tuple = static_field()
    """GS: the reactions of each hitting species, in file order.  PS: empty."""
    surface_species: tuple = static_field()
    """Species index of each column of the counts."""

    @property
    def n_reactions(self):
        return len(self.kind)


@register_dataclass
@dataclass(frozen=True)
class Sites:
    """The surface the counts live on (``surf_react adsorb ... nsync N surf T max_cover``)."""

    area: jax.Array  # f64[E], m^2 (2-D: m per unit depth)
    max_cover: jax.Array  # sites per area
    temp: jax.Array  # K, of the reaction constants
    fnum: jax.Array
    nsync: int = static_field(default=1)


class Coverage(NamedTuple):
    """The surface state.  ``count`` is what probabilities see; ``delta`` waits for the sync."""

    count: jax.Array  # i32[E, A]
    delta: jax.Array  # i32[E, A]
    clock: jax.Array  # f64[E, P], s: SPARTA's tau


# --- reading the files --------------------------------------------------------------


def _term(word, names, surface_names):
    """``2O(s)`` -> :class:`Term`, or ``None`` if the species is not in the run."""
    head, bracket, phase = word.partition("(")
    if not bracket or phase not in ("g)", "s)", "b)", "sc)"):
        raise ValueError(f"a term needs its phase, (g), (s), (b) or (sc): {word!r}")
    digits = head[: len(head) - len(head.lstrip("0123456789"))]
    name, state = head[len(digits) :], phase[0]
    if not 0 < int(digits or 1) <= MAX_STOICH:
        raise ValueError(f"coefficients of 1 to {MAX_STOICH} only: {word!r}")
    if name not in names or (state == "s" and name not in surface_names):
        return None
    column = surface_names.index(name) if state == "s" else NONE
    return Term(names.index(name), state, int(digits or 1), phase != "sc)", column)


def _sides(line, names, surface_names):
    """The two sides as terms (``None``: absent species) and the number of gas product terms."""
    left, arrow, right = line.partition("-->")
    words = [side.replace(" + ", " ").split() for side in (left, right)]
    if not arrow or not words[0] or not words[1]:
        raise ValueError(f"invalid reaction formula {line!r}")
    if words[1] == ["NULL"]:
        words[1] = []
    n_gas = sum(w.endswith("(g)") for w in words[1])
    return *([_term(w, names, surface_names) for w in side] for side in words), n_gas


def _scatter_line(line):
    """``(model, coefficients)`` of a scatter line."""
    word, *args = line.split()
    if word in ("adiabatic", "impulsive"):
        raise NotImplementedError(f"scatter model {word!r}")
    if word not in _MODELS:
        raise ValueError(f"invalid scatter model line {line!r}")
    out = np.zeros(N_COEFF)
    n_plain = {"none": 0, "specular": 0, "diffuse": 2, "cll": 5, "td": 1}[word]
    out[:n_plain] = [float(q) for q in args[:n_plain]]
    rest = args[n_plain:]
    slots = {"barrier": (1, 2), "initenergy": (2, 5), "bond": (5, 8)}
    while rest:
        if word != "td" or rest[0] not in slots:
            raise NotImplementedError(f"scatter option {rest[0]!r} in {line!r}")
        lo, hi = slots[rest[0]]
        out[lo:hi] = [float(q) for q in rest[1 : 1 + hi - lo]]
        rest = rest[1 + hi - lo :]
    if word in ("diffuse", "cll") and not np.all((out[1:5] >= 0) & (out[1:5] <= 1)):
        raise ValueError(f"accommodation coefficients must be in [0, 1]: {line!r}")
    return _MODELS[word], out


def _coefficients(line, kinds):
    """``(kind, [a, b, ea], order, kisliuk or None, energy or None)`` of the second line."""
    kind, style, *words = line.split()
    kind, style = kind.upper(), style[0].upper()
    if kind not in kinds or style not in ("A", "S"):
        raise ValueError(f"invalid reaction type or style {line!r}")
    n = 3 if style == "A" else 1
    rate = [float(q) for q in words[:n]]
    if len(rate) != n:
        raise ValueError(f"missing coefficients {line!r}")
    words, order = words[n:], 0.0
    if kind in ADSORBING:
        order, words = float(words[0]), words[1:]
    extra = {"kisliuk": None, "energy": None}
    allowed = {"kisliuk": kind in ADSORBING, "energy": kind == "CI"}
    while words:
        size = {"kisliuk": 3, "energy": 2}.get(words[0], 0)
        if not allowed.get(words[0], False) or len(words) < 1 + size:
            raise ValueError(f"invalid option {words[0]!r} in {line!r}")
        extra[words[0]] = [float(q) for q in words[1 : 1 + size]]
        words = words[1 + size :]
    return kind, rate + [0.0] * (3 - n), order, extra["kisliuk"], extra["energy"]


def _gas_products(kind, products):
    """``((s_i, line_i), (s_j, line_j))``: the particles ``SurfReactAdsorb::react`` makes for
    this kind, with the index of the scatter line each one uses."""
    none = (NONE, 0)
    if not products or kind in ("R", "AA", "LH3", "CD", "LH4"):
        return none, none
    if kind in ("LH1", "ER", "E", "DS", "LH2", "SB"):
        return (products[0].species, 0), none
    gas = [p for p in products[kind == "DA" :] if kind == "D" or p.state == "g"]
    out = [(p.species, k) for k, p in enumerate(gas) for _ in range(p.count)]
    return (*out, none, none)[:2]


def _check_formula(head, kind, left, right, gas):
    first = "g" if kind in GS_KINDS else ("b" if kind == "SB" else "s")
    if left[0].state != first or any(q.state == "g" for q in left[1:]):
        raise ValueError(f"wrong phase of the reactants: {head!r}")
    if right and right[0].state not in _FIRST_PRODUCT.get(kind, "gsb"):
        raise ValueError(f"wrong phase of the first product: {head!r}")
    if not right and kind != "R":
        raise ValueError(f"products are missing: {head!r}")
    if any(not q.consumed for q in left + right if q.state != "s"):
        raise ValueError(f"only surface terms can be catalytic: {head!r}")
    made = sum(s != NONE for s, _ in gas)
    if made != sum(q.count for q in right if q.state == "g"):
        raise ValueError(f"type {kind} makes {made} gas particle(s), unlike {head!r}")


def read_reactions(path, species, surface_names, kinds) -> AdsorbReactions:
    """The active reactions of a GS (``kinds = GS_KINDS``) or PS (``PS_KINDS``) file.

    ``species``: ``SpeciesData``; ``surface_names``: the species that can be adsorbed, as listed
    at the end of ``surf_react adsorb``.
    """
    names, surface_names = species.names, tuple(surface_names)
    rows, kept, at = _lines(path), [], 0
    while at < len(rows):
        if at + 1 >= len(rows):
            raise ValueError(f"{path}: {rows[at]!r} has no coefficient line")
        left, right, n_gas = _sides(rows[at], names, surface_names)
        head, coeff = rows[at], _coefficients(rows[at + 1], kinds)
        extra = rows[at + 2 : at + 2 + n_gas]
        if len(extra) != n_gas:
            raise ValueError(f"{head!r} needs {n_gas} scatter line(s)")
        lines = [_scatter_line(q) for q in extra]
        at += 2 + n_gas
        if None in left or None in right:
            continue
        if len(lines) == 2 and (lines[0][0] == NOMODEL) != (lines[1][0] == NOMODEL):
            raise ValueError(f"both or neither scatter model must be none: {head!r}")
        gas = _gas_products(coeff[0], right)
        _check_formula(head, coeff[0], left, right, gas)
        if coeff[0] in ("D", "E"):  # SPARTA reads their scatter lines and never uses them
            lines = []
        kept.append((head, coeff, tuple(left), tuple(right), gas, lines))
    return _build(kept, len(names), tuple(names.index(q) for q in surface_names))


def _build(kept, n_species, surface_species):
    scatter = np.zeros((len(kept), 2, N_COEFF))
    model = np.zeros((len(kept), 2), int)
    for r, (_, _, _, _, gas, lines) in enumerate(kept):
        for m, (s, line) in enumerate(gas):
            if s != NONE and lines:
                model[r, m], scatter[r, m] = lines[line]
    coeff = [row[1] for row in kept]
    rate = np.array([c[1] for c in coeff], float).reshape(-1, 3)
    gs = all(c[0] in GS_KINDS for c in coeff)
    return AdsorbReactions(
        *(jnp.asarray(rate[:, m]) for m in range(3)),
        order=jnp.asarray([c[2] for c in coeff], float),
        kisliuk=jnp.asarray(np.array([c[3] or [0.0] * 3 for c in coeff], float).reshape(-1, 3)),
        energy=jnp.asarray(np.array([c[4] or [0.0] * 2 for c in coeff], float).reshape(-1, 2)),
        scatter=jnp.asarray(scatter),
        formula=tuple(row[0] for row in kept),
        kind=tuple(c[0] for c in coeff),
        reactants=tuple(row[2] for row in kept),
        products=tuple(row[3] for row in kept),
        has_kisliuk=tuple(c[3] is not None for c in coeff),
        has_energy=tuple(c[4] is not None for c in coeff),
        gas=tuple(tuple(s for s, _ in row[4]) for row in kept),
        model=tuple(tuple(int(m) for m in row) for row in model),
        of_species=tuple(
            tuple(r for r, row in enumerate(kept) if gs and row[2][0].species == s)
            for s in range(n_species)
        ),
        surface_species=surface_species,
    )


# --- static tables --------------------------------------------------------------------


def delta_table(rx: AdsorbReactions) -> np.ndarray:
    """``i32[R + 1, A]``: change of the counts by each reaction; the last row (id ``-1``) is 0."""
    out = np.zeros((rx.n_reactions + 1, len(rx.surface_species)), np.int32)
    for r in range(rx.n_reactions):
        for sign, side in ((-1, rx.reactants[r]), (1, rx.products[r])):
            for q in side:
                if q.state == "s" and q.consumed:
                    out[r, q.column] += sign * q.count
    return out


def _surface_terms(rx: AdsorbReactions, first: int):
    """``(column, count)``, ``i32[R, J]``: the adsorbed reactants from position ``first``.

    A catalytic one reads the total, stored after the species columns.  Padding has count 0.
    """
    total = len(rx.surface_species)
    rows = [
        [(q.column if q.consumed else total, q.count) for q in side[first:] if q.state == "s"]
        for side in rx.reactants
    ]
    width = max(1, max((len(r) for r in rows), default=0))
    out = np.array([r + [(total, 0)] * (width - len(r)) for r in rows], np.int32)
    out = out.reshape(len(rows), width, 2)
    return out[..., 0], out[..., 1]


def _flags(rx, kinds):
    return jnp.asarray(np.array([k in kinds for k in rx.kind], bool))


# --- rates ---------------------------------------------------------------------------


def rate_constants(rx: AdsorbReactions, temp):
    """``f64[R]``: ``a T^b exp(-ea / T)``."""
    return rx.a * temp**rx.b * jnp.exp(-rx.ea / temp)


def stoich_pow(base, k):
    """Number of ways to take ``k`` of ``base``, ``base (base - 1) ... / k!``.

    0 for the integers below ``k``, as in SPARTA.  Between integers it is the polynomial, not
    clamped: a clamp would hide the effect of the first adsorbate from the derivative at 0.
    """
    base, k = jnp.asarray(base, float), jnp.asarray(k)
    out = jnp.ones(jnp.broadcast_shapes(base.shape, k.shape))
    for j in range(MAX_STOICH):
        out = out * jnp.where(j < k, (base - j) / (j + 1.0), 1.0)
    return out


def _with_total(count):
    """``f64[..., A + 1]``: the counts and, last, their sum."""
    count = jnp.asarray(count, float)
    return jnp.concatenate([count, jnp.sum(count, axis=-1, keepdims=True)], axis=-1)


def coverage_per_count(sites: Sites, area):
    """Coverage of one adsorbed simulated particle, ``fnum / (area max_cover)``."""
    return sites.fnum / (area * sites.max_cover)


def capacity(sites: Sites, area):
    """``ceil`` of the number of simulated particles the sites hold.

    The derivative is that of the number itself: ``ceil`` alone has none, which would turn
    around the sign of the site-density gradient of a rate per empty site.
    """
    n = sites.max_cover * area / sites.fnum
    return n + lax.stop_gradient(jnp.ceil(n) - n)


def free_site_factor(rx: AdsorbReactions, r, theta, temp):
    """``(1 - theta)^order``, or Kisliuk's ``((1 - theta) / (1 - theta + K theta))^order``.

    ``r`` ``[B, L]`` reaction ids, ``theta`` ``[B, 1]`` already clamped at 1.
    """
    c = rx.kisliuk[r]
    k_ads = c[..., 0] * temp ** c[..., 1] * jnp.exp(-c[..., 2] / temp)
    free = 1.0 - theta
    kisliuk = jnp.asarray(np.array(rx.has_kisliuk, bool))[r]
    base = jnp.where(kisliuk, safe_div(free, free + k_ads * theta), free)
    factor = safe_pow(base, rx.order[r], 0.0)
    return jnp.where(kisliuk & (theta >= 1.0), 0.0, factor)


def _energy_factor(rx, r, t, s, v, normal):
    """``E^m cos^n`` of the ``energy`` option, ``E`` the incident translational energy in J."""
    v2 = jnp.sum(v * v, axis=-1)
    e = 0.5 * t.vss.mass[s] * v2
    cos = jnp.abs(jnp.sum(v * normal, axis=-1)) / safe_sqrt(v2)
    c = rx.energy[r]
    factor = safe_pow(e[:, None], c[..., 0], 0.0) * safe_pow(cos[:, None], c[..., 1], 0.0)
    return jnp.where(jnp.asarray(np.array(rx.has_energy, bool))[r], factor, 1.0)


def gs_probabilities(rx: AdsorbReactions, sites: Sites, t: SpeciesTable, s, count, area, v, normal):
    """``f64[B, L]``: raw probability of each reaction of species ``s``, in file order.

    ``count`` ``[B, A]`` (at the last sync) and ``area`` ``[B]`` of the element that is hit.  The
    sum can exceed 1: see :func:`gs_branches`.
    """
    if rx.n_reactions == 0:
        return jnp.zeros((*jnp.shape(s), 1))
    ids = jnp.asarray(reaction_array(rx.of_species))[s]
    r = jnp.maximum(ids, 0)
    n = _with_total(count)
    per = coverage_per_count(sites, area)[:, None]
    total = n[:, -1:]
    theta = jnp.minimum(total * per, 1.0)
    p = rate_constants(rx, sites.temp)[r]
    p = p * jnp.where(_flags(rx, ADSORBING)[r], free_site_factor(rx, r, theta, sites.temp), 1.0)
    # Eley-Rideal on empty sites: no other reactant is listed
    alone = np.array(
        [k == "ER" and len(q) == 1 for k, q in zip(rx.kind, rx.reactants, strict=True)]
    )
    empty = jnp.maximum(capacity(sites, area)[:, None] - total, 0.0) * per
    p = p * jnp.where(jnp.asarray(alone)[r], empty, 1.0)
    if any(rx.has_energy):
        p = p * _energy_factor(rx, r, t, s, v, normal)
    column, stoich = (jnp.asarray(q) for q in _surface_terms(rx, 1))
    for j in range(column.shape[1]):
        have = jnp.take_along_axis(n, column[r, j], axis=1)
        p = p * stoich_pow(have, stoich[r, j]) * per ** stoich[r, j]
    return jnp.where(ids >= 0, p, 0.0)


def gs_branches(p):
    """``(p', p_none)``: the probabilities used, renormalised if they sum to more than 1."""
    total = jnp.sum(p, axis=-1)
    over = total > 1.0
    scale = jnp.where(over, 1.0 / jnp.where(over, total, 1.0), 1.0)
    return p * scale[..., None], jnp.where(over, 0.0, 1.0 - total)


def gs_react(rx: AdsorbReactions, s, p, u):
    """``i32[B]``: the reaction of each hit from the raw probabilities ``p``; ``-1`` for none.

    The no-reaction branch comes first in the cumulative test.
    """
    p, p_none = gs_branches(p)
    column = jnp.where(p_none > u, NONE, choose(p, u, p_none))
    return reaction_of(rx.of_species, s, column)


# --- scatter models -------------------------------------------------------------------


def n_uniforms_scatter(t: SpeciesTable, cfg: ChemStatic) -> int:
    """Length of the last axis of ``u`` in :func:`scatter` (static)."""
    return max(4 + energy.n_uniforms_sample(t, cfg), 12)


def check(t: SpeciesTable, cfg: ChemStatic, models):
    """Host-side check that the scatter ``models`` can run with these species."""
    if CLL in models and cfg.vibrate == "discrete" and max(t.vibdof) > 2:
        raise NotImplementedError("cll with discrete vibration of polyatomic species")


def td_scatter(t: SpeciesTable, cfg: ChemStatic, c, s, v, normal, u):
    """``SurfCollideTD::td``: ``(v, internal)``, thermal desorption with an energy barrier along
    the normal and shares of the incident energy (``initenergy``) and of a ``bond`` temperature.
    ``c`` ``[B, N_COEFF]``."""
    mass = t.vss.mass[s]
    incident = 0.5 * mass * jnp.sum(v * v, axis=-1) / K_BOLTZ  # K
    trans, rot, vib = (c[:, 0] + c[:, 5 + m] + c[:, 2 + m] * incident for m in range(3))
    scale_n = jnp.sqrt(2.0 * K_BOLTZ * (trans + c[:, 1]) / mass)
    scale_t = jnp.sqrt(2.0 * K_BOLTZ * trans / mass)
    v_out = half_maxwellian(v, normal, scale_n, scale_t, u[:, 1:4])
    u_int = u[:, 4 : 4 + energy.n_uniforms_sample(t, cfg)]  # it reads its length
    return v_out, energy.sample_internal(t, cfg, s, rot, u_int, temp_vib=vib)


def _cll_energy(e_in, dof, acc, kt, u):
    """CLL update of an internal energy: a 2-D (``dof = 2``) or 3-D (more) vector of squared
    length ``e / kt`` is shrunk by ``sqrt(1 - acc)`` and gets thermal noise.  ``u`` ``[B, 4]``.

    SPARTA draws the 3-D noise by rejection on ``X < 4``; here it is the exact Gamma(3/2).
    """
    e = -jnp.log(jnp.maximum(u, U_MIN))
    three = dof > 2
    r2 = e[:, 0] + jnp.where(three, e[:, 1] * jnp.cos(2.0 * jnp.pi * u[:, 2]) ** 2, 0.0)
    cos = jnp.where(three, 2.0 * u[:, 3] - 1.0, jnp.cos(2.0 * jnp.pi * u[:, 3]))
    r2, m2 = acc * r2, (1.0 - acc) * e_in / kt
    out = kt * (r2 + m2 + 2.0 * safe_sqrt(r2) * safe_sqrt(m2) * cos)
    return jnp.where(dof >= 2, out, 0.0)


def cll_scatter(t: SpeciesTable, cfg: ChemStatic, c, s, v, internal, normal, u):
    """``SurfCollideCLL::cll`` without ``partial`` and wall motion: ``(v, internal)``."""
    kt = K_BOLTZ * c[:, 0]
    vrm = jnp.sqrt(2.0 * kt / t.vss.mass[s])
    acc_n, acc_t = c[:, 1], c[:, 2]
    e = -jnp.log(jnp.maximum(u[:, :4], U_MIN))
    vn = jnp.sum(v * normal, axis=-1)
    tangential = safe_sqrt(jnp.sum((v - vn[:, None] * normal) ** 2, axis=-1))
    r_n, angle_n = safe_sqrt(acc_n * e[:, 0]), 2.0 * jnp.pi * u[:, 1]
    r_t, angle_t = safe_sqrt(acc_t * e[:, 2]), 2.0 * jnp.pi * u[:, 3]
    mean_n = vn / vrm * safe_sqrt(1.0 - acc_n)
    # |mean + r e^(i angle)|: written as a sum of squares, it cannot go negative
    perp = safe_sqrt((mean_n + r_n * jnp.cos(angle_n)) ** 2 + (r_n * jnp.sin(angle_n)) ** 2)
    tan1 = tangential * safe_sqrt(1.0 - acc_t) + vrm * r_t * jnp.cos(angle_t)
    v_out = in_frame(v, normal, vrm * perp, tan1, vrm * r_t * jnp.sin(angle_t))
    out = energy.no_internal(t, cfg, s.shape)
    if cfg.rotate != "no":
        dof = jnp.asarray(t.rotdof)[s]
        out = out._replace(erot=_cll_energy(internal.erot, dof, c[:, 3], kt, u[:, 4:8]))
    if cfg.vibrate != "no":
        dof = jnp.asarray(t.vibdof)[s]
        evib = _cll_energy(internal.evib, dof, c[:, 4], kt, u[:, 8:12])
        out = out._replace(evib=evib) if cfg.vibrate == "smooth" else _to_level(t, s, out, evib)
    return v_out, out


def _to_level(t, s, out, evib):
    """The level below ``evib`` (diatomics).  The tolerance keeps an energy that is a level up
    to round-off: SPARTA's truncation can lose it one quantum."""
    theta = t.vibtemp[s, 0]
    on = jnp.asarray(t.vibdof)[s] == 2
    quantum = K_BOLTZ * jnp.where(on, theta, 1.0)
    n = jnp.where(on, jnp.floor(lax.stop_gradient(evib) / quantum + 1e-9), 0.0).astype(jnp.int32)
    return out._replace(evib=n * quantum, vlevel=out.vlevel.at[:, 0].set(n))


def scatter(t: SpeciesTable, cfg: ChemStatic, models, model, c, s, v, internal, normal, u):
    """Outgoing particles of species ``s`` (``-1``: none) by scatter model ``model`` ``i32[B]``.

    ``models``: the codes that can occur (static; only these are computed).  ``c`` is
    ``[B, N_COEFF]``.  ``diffuse`` and ``specular`` are those of :mod:`.surface`.
    """
    i = jnp.maximum(s, 0)
    mirror = (specular(v, normal), internal)
    out = mirror
    for code in models:
        if code == TD:
            new = td_scatter(t, cfg, c, i, v, normal, u)
        elif code == CLL:
            new = cll_scatter(t, cfg, c, i, v, internal, normal, u)
        elif code == DIFFUSE:
            plain = c.at[:, 1:].set(0.0)  # td without options is the diffuse branch
            fresh = td_scatter(t, cfg, plain, i, v, normal, u)
            new = jax.tree.map(partial(pick, u[:, 0] <= c[:, 1]), fresh, mirror)
        else:
            new = mirror
        out = jax.tree.map(partial(pick, model == code), new, out)
    return present(s, *out)


class WallModel(NamedTuple):
    """The surface's own ``surf_collide``: for hits without reaction and for ``none``."""

    model: int
    """Static: ``SPECULAR``, ``DIFFUSE``, ``CLL`` or ``TD``."""
    coeff: jax.Array
    """``f64[N_COEFF]`` or ``[B, N_COEFF]``."""


def _models_of(rx, wall, which):
    """``(static set, i32[R + 1])``: the scatter models of outgoing particle ``which``."""
    codes = [m[which] or wall.model for m in rx.model] + [wall.model]
    return tuple(sorted(set(codes))), jnp.asarray(np.array(codes, np.int32))


def _coeff_of(rx, wall, which, reaction):
    own = jnp.asarray(np.array([m[which] == NOMODEL for m in rx.model] + [True]))[reaction]
    table = jnp.concatenate([rx.scatter[:, which], jnp.zeros((1, N_COEFF))])[reaction]
    return jnp.where(own[:, None], wall.coeff, table)


def gs_products(rx: AdsorbReactions, s, reaction):
    """``(s_i, s_j)``: gas species leaving after ``reaction``; the hitting one if there is none."""
    gas = jnp.asarray(np.array([*rx.gas, (NONE, NONE)], np.int32))[reaction]
    return jnp.where(reaction >= 0, gas[..., 0], s), gas[..., 1]


def gs_scatter(
    t: SpeciesTable, cfg: ChemStatic, rx, wall: WallModel, s, v, internal, normal, reaction, u
):
    """``(out_i, out_j)`` of each hit.  ``u`` ``[B, 2, n_uniforms_scatter]``.

    With a scatter model of its own, a reaction's second particle starts from the *outgoing*
    velocity of the first (SPARTA copies it after the first is scattered), without internal
    energy; under the surface's model both start from the incident velocity.
    """
    s_i, s_j = gs_products(rx, s, reaction)
    models, code = _models_of(rx, wall, 0)
    c = _coeff_of(rx, wall, 0, reaction)
    out_i = scatter(t, cfg, models, code[reaction], c, s_i, v, internal, normal, u[:, 0])
    own = jnp.asarray(np.array([m[0] != NOMODEL for m in rx.model] + [False]))[reaction]
    start = jnp.where(own[:, None], out_i.v, v)
    models, code = _models_of(rx, wall, 1)
    c = _coeff_of(rx, wall, 1, reaction)
    cold = energy.no_internal(t, cfg, s.shape)
    out_j = scatter(t, cfg, models, code[reaction], c, s_j, start, cold, normal, u[:, 1])
    return out_i, out_j


# --- surface state --------------------------------------------------------------------


def empty_coverage(n_elements: int, n_surface_species: int, n_ps: int = 0) -> Coverage:
    zero = jnp.zeros((n_elements, n_surface_species), jnp.int32)
    return Coverage(zero, zero, jnp.zeros((n_elements, n_ps)))


def record(rx: AdsorbReactions, coverage: Coverage, element, reaction, on) -> Coverage:
    """Add the hits' reactions to ``delta``; rows with ``on`` false are ignored."""
    on = on & (reaction >= 0)
    change = jnp.asarray(delta_table(rx))[reaction]
    element = jnp.where(on, element, coverage.delta.shape[0])  # out of range: dropped
    return coverage._replace(delta=coverage.delta.at[element].add(change, mode="drop"))


def commit(coverage: Coverage):
    """``update_state``: ``(coverage', invented)``.

    Counts become ``max(0, count + delta)`` and the deltas 0.  ``invented`` ``i32[E, A]`` is what
    the clamp added: adsorbates that left the surface but were not there.
    """
    new = coverage.count + coverage.delta
    clamped = jnp.maximum(new, 0)
    return coverage._replace(count=clamped, delta=jnp.zeros_like(new)), clamped - new


def over_capacity(sites: Sites, count):
    """``bool[E]``: more adsorbates than sites (SPARTA warns once)."""
    return jnp.sum(count, axis=-1) > jnp.ceil(sites.max_cover * sites.area / sites.fnum)


# --- pure-surface reactions ------------------------------------------------------------


def ps_available(rx: AdsorbReactions, count, catalytic_only=False):
    """``bool[E, P]``: the counts hold every surface reactant (or every catalytic one)."""
    n = _with_total(count)[:, :-1]
    out = np.zeros((rx.n_reactions, len(rx.surface_species)), int)
    for r, side in enumerate(rx.reactants):
        for q in side:
            if q.state == "s" and not (
                catalytic_only and q.consumed
            ):  # also a catalytic one: SPARTA tests its own species here
                out[r, q.column] = max(out[r, q.column], q.count)
    return jnp.all(n[:, None, :] >= jnp.asarray(out), axis=-1)


def ps_rates(rx: AdsorbReactions, sites: Sites, count):
    """``f64[E, P]``, 1/s: events per element of each reaction at the given counts.

    ``k prod(ways to pick the reactants) (coverage per count)^(order - 1)``; sublimation:
    ``k (1 - coverage)^stoichiometry``, per element whatever its area (SPARTA).  A
    missing reactant gives 0 ways; a missing catalytic one, whose factor is the total, a cut.
    """
    if rx.n_reactions == 0:
        return jnp.zeros((sites.area.shape[0], 0))
    n = _with_total(count)
    per = coverage_per_count(sites, sites.area)[:, None]
    column, stoich = _surface_terms(rx, 0)
    ways = jnp.prod(stoich_pow(n[:, column], jnp.asarray(stoich)), axis=-1)
    ways = ways * per ** jnp.asarray(stoich.sum(axis=1) - 1)
    bulk = jnp.asarray(np.array([side[0].count for side in rx.reactants]))
    free = (1.0 - n[:, -1:] * per) ** bulk
    rate = rate_constants(rx, sites.temp) * jnp.where(_flags(rx, ("SB",)), free, ways)
    return jnp.where(ps_available(rx, count, catalytic_only=True), rate, 0.0)


def _pending(rate, clock):
    """``max(floor(rate clock), 0)``: how many times each reaction is due."""
    return jnp.maximum(jnp.floor(rate * clock), 0.0)


def _ps_trip(clock, u, rate):
    """One reaction per element (``-1``: none is due); its clock pays ``-ln U / rate``."""
    due = _pending(rate, clock)
    total = jnp.sum(due, axis=1, keepdims=True)
    r = choose(due / jnp.maximum(total, 1.0), u[:, 0])
    chosen = jax.nn.one_hot(r, rate.shape[1])  # -1: a row of zeros
    wait = -jnp.log(jnp.maximum(u[:, 1:], U_MIN)) / jnp.where(rate > 0.0, rate, 1.0)
    return clock - chosen * wait, r


def ps_react(rx: AdsorbReactions, sites: Sites, coverage: Coverage, dt, u):
    """``SurfReactAdsorb::PS_react``: ``(coverage', reactions, left_over)``.

    ``u`` ``[K, E, 2]`` allows ``K`` reactions per element and call; ``reactions`` is
    ``i32[K, E]``, ``-1`` padded.  ``left_over`` ``[E]``: events still due after ``K`` (0 in
    SPARTA).  They stay in the clocks and happen at the next sync.  ``coverage`` must be
    committed; its deltas come back filled.
    """
    n_trips, n_elements = u.shape[:2]
    if rx.n_reactions == 0:
        none = jnp.full((n_trips, n_elements), NONE, jnp.int32)
        return coverage, none, jnp.zeros(n_elements)
    rate = lax.stop_gradient(ps_rates(rx, sites, coverage.count))
    clock = coverage.clock + jnp.where(ps_available(rx, coverage.count), dt * sites.nsync, 0.0)
    clock, reactions = lax.scan(partial(_ps_trip, rate=rate), clock, u)
    delta = coverage.delta + jnp.sum(
        jnp.asarray(delta_table(rx))[reactions], axis=0, dtype=jnp.int32
    )
    left_over = jnp.sum(_pending(rate, clock), axis=1)
    return Coverage(coverage.count, delta, clock), reactions, left_over


def ps_counts(rx: AdsorbReactions, sites: Sites, coverage: Coverage, dt, key):
    """:func:`ps_react` in closed form: ``(coverage', n)``, ``n`` ``i32[E, P]`` events.

    The rates are fixed during a call, so a reaction with ``c = rate clock >= 1`` happens
    ``1 + Poisson(c - 1)`` times and leaves ``rate clock' = 1 - Exp(1)``.  Same distribution as
    SPARTA's loop of one event at a time, for any number of events.
    """
    rate = lax.stop_gradient(ps_rates(rx, sites, coverage.count))
    clock = coverage.clock + jnp.where(ps_available(rx, coverage.count), dt * sites.nsync, 0.0)
    c = rate * clock
    due = c >= 1.0
    k_count, k_wait = jax.random.split(key)
    extra = jax.random.poisson(k_count, jnp.where(due, c - 1.0, 0.0), dtype=jnp.int32)
    n = jnp.where(due, 1 + extra, 0)
    wait = jax.random.exponential(k_wait, c.shape, dtype=jnp.float64)
    clock = jnp.where(due, (1.0 - wait) / jnp.where(due, rate, 1.0), clock)
    delta = coverage.delta + n @ jnp.asarray(delta_table(rx))[:-1]
    return Coverage(coverage.count, delta.astype(jnp.int32), clock), n


def ps_counts_poisson(rx: AdsorbReactions, sites: Sites, coverage: Coverage, dt, key):
    """:func:`ps_counts` without SPARTA's clocks: ``Poisson(rate nsync dt)`` events, the process
    the rates describe.  SPARTA's clock multiplies all the time since the last event by the rate of
    now, and one event changes a rate by 1 / count: the two differ by that much."""
    rate = lax.stop_gradient(ps_rates(rx, sites, coverage.count))
    due = ps_available(rx, coverage.count)
    mean = jnp.where(due, jnp.maximum(rate, 0.0) * dt * sites.nsync, 0.0)
    n = jax.random.poisson(key, mean, dtype=jnp.int32)
    delta = coverage.delta + n @ jnp.asarray(delta_table(rx))[:-1]
    return coverage._replace(delta=delta.astype(jnp.int32)), n


def sync(rx: AdsorbReactions | None, sites: Sites, coverage: Coverage, dt, u):
    """End of an ``nsync`` window: ``(coverage', reactions, left_over, invented)``.

    ``rx``: the PS reactions, ``None`` for a GS-only surface (``reactions`` is then ``None``).
    """
    coverage, invented = commit(coverage)
    if rx is None:
        return coverage, None, jnp.zeros(sites.area.shape[0]), invented
    coverage, reactions, left_over = ps_react(rx, sites, coverage, dt, u)
    coverage, more = commit(coverage)
    return coverage, reactions, left_over, invented + more


def random_point(corners, u):
    """``SurfReactAdsorb::random_point``: uniform on a segment or triangle.

    ``corners`` ``[B, 2 or 3, D]``, ``u`` ``[B, 2]``.
    """
    if corners.shape[1] == 2:
        return corners[:, 0] + u[:, :1] * (corners[:, 1] - corners[:, 0])
    root, b = safe_sqrt(u[:, 0]), u[:, 1]
    weight = jnp.stack([1.0 - root, root * (1.0 - b), root * b], axis=1)
    return jnp.sum(weight[:, :, None] * corners, axis=1)


def n_uniforms_emit(t: SpeciesTable, cfg: ChemStatic) -> int:
    """Length of the last axis of ``u`` in :func:`ps_emit` (static)."""
    return 3 + n_uniforms_scatter(t, cfg)


def ps_emit(
    t: SpeciesTable, cfg: ChemStatic, rx, wall: WallModel, reactions, corners, normal, dt, u
):
    """``(out, x, left)``: the gas particle of each PS event, ``B = K E`` rows (``K`` major).

    ``corners`` ``[E, 2 or 3, D]``, ``normal`` ``[E, 3]``, ``u`` ``[B, n_uniforms_emit]``.
    ``out.species = -1`` where nothing is released.  ``left = dt U`` is the flight time in the
    next step.  ``wall.coeff``: ``[N_COEFF]``, or one row per event.
    """
    trips = reactions.shape[0]
    reaction = reactions.reshape(-1)
    x = random_point(jnp.tile(corners, (trips, 1, 1)), u[:, :2])
    s, _ = gs_products(rx, jnp.full(reaction.shape, NONE), reaction)
    models, code = _models_of(rx, wall, 0)
    cold: Internal = energy.no_internal(t, cfg, reaction.shape)
    out: Outgoing = scatter(
        t,
        cfg,
        models,
        code[reaction],
        _coeff_of(rx, wall, 0, reaction),
        s,
        jnp.zeros((reaction.size, 3)),
        cold,
        jnp.tile(normal, (trips, 1)),
        u[:, 3:],
    )
    return out, x, jnp.where(s >= 0, dt * u[:, 2], 0.0)
