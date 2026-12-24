"""Readers of SPARTA's species, VSS, gas-reaction and surface-reaction files (host side).

They follow ``Particle::read_species_file``, ``CollideVSS::read_param_file``,
``ReactBird::readfile`` / ``init`` and ``SurfReactProb::readfile`` / ``init_reactions``: a
reaction naming a species that is not in the run is inactive (dropped), file order is kept.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from jax_dsmc.chem.tables import (
    ANY_ATOM,
    ANY_MOLECULE,
    DISSOCIATION,
    EXCHANGE,
    NONE,
    RECOMBINATION,
    ReactionData,
    SpeciesData,
    SurfReactionData,
)

MAX_VIB_MODES = 4
"""SPARTA's ``MAXVIBMODE``."""


def _lines(path):
    with open(path) as f:
        rows = [line.strip() for line in f]
    return [line for line in rows if line and not line.startswith("#")]


def _is_number(word):
    try:
        float(word)
    except ValueError:
        return False
    return True


def _read_vibration(path):
    """``{id: [(vibtemp, vibrel), ...]}``: a mode of degeneracy g becomes g oscillators."""
    out = {}
    for line in _lines(path):
        w = line.split()
        total, rest = int(w[1]), w[2:]
        if len(rest) % 3:
            raise ValueError(f"{path}: modes need (vibtemp vibrel degeneracy): {line!r}")
        modes = []
        for theta, rel, g in zip(rest[::3], rest[1::3], rest[2::3], strict=True):
            if int(g) < 1:
                raise ValueError(f"{path}: invalid degeneracy: {line!r}")
            modes += [(float(theta), float(rel))] * int(g)
        if not 1 <= total <= MAX_VIB_MODES or len(modes) != total:
            raise ValueError(f"{path}: the degeneracies must sum to N <= 4: {line!r}")
        out.setdefault(w[0], modes)
    return out


def _vibration_table(rows, names, vibdof, vib_path):
    """``(vibrel, vibtemp)``, ``[S, M]``, from the species file and an optional vibfile.

    Without a vibfile a polyatomic species has only its first mode set, which is enough for
    the smooth style; :func:`jax_dsmc.chem.energy.check` rejects it for the discrete one.
    """
    vibrel, vibtemp = np.zeros((2, len(names), max(1, max(vibdof) // 2)))
    listed = _read_vibration(vib_path) if vib_path else {}
    for s, n in enumerate(names):
        vibrel[s, 0], vibtemp[s, 0] = float(rows[n][6]), float(rows[n][7])
        if n in listed:
            if len(listed[n]) != vibdof[s] // 2:
                raise ValueError(f"{vib_path}: {n} has vibdof {vibdof[s]} in the species file")
            for m, (theta, rel) in enumerate(listed[n]):
                vibtemp[s, m], vibrel[s, m] = theta, rel
        elif vib_path and vibdof[s] > 2:
            raise ValueError(f"{vib_path} has no line for {n}")
    return vibrel, vibtemp


def read_species(species_path, vss_path, names, vib_path=None) -> SpeciesData:
    """The species ``names`` (their order is the species index) from SPARTA's files."""
    names = tuple(names)
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate species in {names}")
    rows = {}
    for line in _lines(species_path):
        w = line.split()
        if len(w) != 10:
            raise ValueError(f"{species_path}: a species line needs 10 words: {line!r}")
        rows[w[0]] = w
    missing = [n for n in names if n not in rows]
    if missing:
        raise ValueError(f"{species_path} has no species {missing}")
    if any(float(rows[n][9]) != 0.0 for n in names):
        raise ValueError("charged species are out of scope")
    rotdof = tuple(int(rows[n][3]) for n in names)
    vibdof = tuple(int(rows[n][5]) for n in names)
    if any(d not in (0, 2, 3) for d in rotdof) or any(d < 0 or d % 2 for d in vibdof):
        raise ValueError(f"invalid rotational/vibrational dof {rotdof} / {vibdof}")
    vibrel, vibtemp = _vibration_table(rows, names, vibdof, vib_path)

    s_count = len(names)
    own = np.full((8, s_count), np.nan)
    value = np.zeros((4, s_count, s_count))
    given = set()
    for line in _lines(vss_path):
        w = line.split()
        if w[0] not in names:
            continue
        i = names.index(w[0])
        if w[1] in names:
            j = names.index(w[1])
            value[:, i, j] = value[:, j, i] = [float(q) for q in w[2:6]]
            if i == j:
                raise ValueError(f"{vss_path}: like pair given as a cross pair: {line!r}")
            given.add((min(i, j), max(i, j)))
        elif _is_number(w[1]):
            numbers = [float(q) for q in w[1:9]]
            own[:, i] = numbers + [0.0] * (8 - len(numbers))
    if np.isnan(own).any():
        lost = [n for s, n in enumerate(names) if np.isnan(own[:, s]).any()]
        raise ValueError(f"{vss_path} has no line for {lost}")
    return SpeciesData(
        mass=jnp.array([float(rows[n][2]) for n in names]),
        diam=jnp.array(own[0]),
        omega=jnp.array(own[1]),
        tref=jnp.array(own[2]),
        alpha=jnp.array(own[3]),
        rotrel=jnp.array([float(rows[n][4]) for n in names]),
        vibrel=jnp.array(vibrel),
        vibtemp=jnp.array(vibtemp),
        zrot_inf=jnp.array(own[4]),
        tstar=jnp.array(own[5]),
        vibc1=jnp.array(own[6]),
        vibc2=jnp.array(own[7]),
        pair_value=jnp.array(value),
        names=names,
        rotdof=rotdof,
        vibdof=vibdof,
        pair_given=tuple(sorted(given)),
    )


def _formula(line):
    left, arrow, right = line.partition("-->")
    if not arrow:
        raise ValueError(f"no --> in reaction {line!r}")
    return [q.split() for q in (left.replace(" + ", " "), right.replace(" + ", " "))]


def _read_reactions(path):
    rows = _lines(path)
    if len(rows) % 2:
        raise ValueError(f"{path}: reactions come in pairs of lines")
    for head, tail in zip(rows[::2], rows[1::2], strict=True):
        w = tail.split()
        yield head, *_formula(head), w[0][0].upper(), w[1][0].upper(), [float(q) for q in w[2:]]


def _third_body(ids, names):
    """The third-body code of a recombination's products, or ``False`` if it is absent."""
    if len(ids) == 1:
        return None
    special = {"atom": ANY_ATOM, "mol": ANY_MOLECULE}
    if ids[1] in names:
        return names.index(ids[1])
    return special.get(ids[1], False)


def _most_specific(ids, k, kind, third, vibdof):
    """``ReactBird::init``: explicit third body, then atom/mol, then any; first in the file."""
    wild = ANY_MOLECULE if vibdof[k] > 0 else ANY_ATOM
    for wanted in (k, wild, None):
        for r in ids:
            if kind[r] == RECOMBINATION and third[r] == wanted:
                return r
    return NONE


def read_reactions(path, species: SpeciesData, recombination=True) -> ReactionData:
    """The active reactions of a ``.tce`` file for the species of ``species``."""
    names = species.names
    counts = {DISSOCIATION: (2, (3,)), EXCHANGE: (2, (2,)), RECOMBINATION: (2, (1, 2))}
    formula, kind, reactants, products, third, coeff = [], [], [], [], [], []
    for head, left, right, k, style, c in _read_reactions(path):
        body = _third_body(right, names) if k == RECOMBINATION else None
        known = right[:1] if k == RECOMBINATION else right
        if body is False or any(q not in names for q in left + known):
            continue
        if k == RECOMBINATION and not recombination:
            continue
        if k not in counts:
            raise ValueError(f"reaction type {k!r} is not supported: {head!r}")
        if style != "A" or len(c) != 5:
            raise ValueError(f"only Arrhenius reactions with 5 coefficients: {head!r}")
        if len(left) != counts[k][0] or len(right) not in counts[k][1]:
            raise ValueError(f"wrong number of reactants/products: {head!r}")
        ids = [names.index(q) for q in known]
        formula.append(head)
        kind.append(k)
        reactants.append(tuple(names.index(q) for q in left))
        products.append(tuple(ids + [NONE] * (3 - len(ids))))
        third.append(body)
        coeff.append(c)
    s = len(names)
    pairs = tuple(
        tuple(
            tuple(r for r, pq in enumerate(reactants) if pq in ((i, j), (j, i))) for j in range(s)
        )
        for i in range(s)
    )
    recomb_of = tuple(
        tuple(
            tuple(_most_specific(pairs[i][j], k, kind, third, species.vibdof) for k in range(s))
            for j in range(s)
        )
        for i in range(s)
    )
    c = jnp.array(np.array(coeff, float).reshape(-1, 5))
    return ReactionData(
        *(c[:, m] for m in range(5)),
        formula=tuple(formula),
        kind=tuple(kind),
        reactants=tuple(reactants),
        products=tuple(products),
        third=tuple(third),
        pairs=pairs,
        recomb_of=recomb_of,
    )


def read_surface_reactions(path, species: SpeciesData) -> SurfReactionData:
    """The active reactions of a ``surf_react prob`` file."""
    names = species.names
    n_products = {DISSOCIATION: 2, EXCHANGE: 1, RECOMBINATION: 0}
    formula, kind, reactant, products, coeff = [], [], [], [], []
    for head, left, listed, k, style, c in _read_reactions(path):
        right = [] if listed == ["NULL"] else listed
        if any(q not in names for q in left + right):
            continue
        if style != "S" or len(left) != 1 or n_products.get(k) != len(right):
            raise ValueError(f"invalid surface reaction {head!r}")
        ids = [names.index(q) for q in right]
        formula.append(head)
        kind.append(k)
        reactant.append(names.index(left[0]))
        products.append(tuple(ids + [NONE] * (2 - len(ids))))
        coeff.append([c[0], c[1] if len(c) > 1 else 0.0])
    of_species = tuple(
        tuple(r for r, q in enumerate(reactant) if q == s) for s in range(len(names))
    )
    c = np.array(coeff, float).reshape(-1, 2)
    for s, ids in enumerate(of_species):
        if c[list(ids), 0].sum() > 1.0 + 1e-12:
            raise ValueError(f"surface reaction probabilities of {names[s]} exceed 1")
    return SurfReactionData(
        prob=jnp.array(c[:, 0]),
        heat=jnp.array(c[:, 1]),
        formula=tuple(formula),
        kind=tuple(kind),
        reactant=tuple(reactant),
        products=tuple(products),
        of_species=of_species,
    )
