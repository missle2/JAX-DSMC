"""A 0-D reacting gas whose value function is known, and a small backward to test value fields on.

**The gas.**  Atoms ``B`` (bulk), ``A`` (fuel), ``X`` (radical), ``Y``, ``D``, ``W`` with ``omega = 1``
(collision rate independent of the speed) and thermoneutral reactions without threshold, whose TCE
probability is then a constant:

    branching    X + A -> X + X + Y      termination  X + B -> D + D      X + X -> W + W

The mean numbers and energies of the species obey closed ordinary differential equations
(:func:`rates`), so the value of a particle is ``mu_s(t) + c_s(t) m_s |v|^2 / 2`` exactly, up to
``O(1/N)``.  Every cell is an independent box; time is counted in steps.

**The backward** (:func:`backward`) is the virtual pull-back of chem_adjoint.tex for this gas, run for
several formulations (:class:`Mode`) at once on the same forward and the same random numbers.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random

from jax_dsmc.chem import collide as C
from jax_dsmc.chem import energy, fields, tce
from jax_dsmc.chem.energy import ChemStatic, Internal
from jax_dsmc.chem.tables import ReactionData, SpeciesData, build_species
from jax_dsmc.chem.value import Points
from jax_dsmc.collide.vss import collision_rate
from jax_dsmc.constants import K_BOLTZ
from jax_dsmc.sort import build_table
from jax_dsmc.state import CollideState, GridSpec, ParticleState, SimParams, SimStatic

jax.config.update("jax_enable_x64", True)

NAMES = ("B", "A", "X", "Y", "D", "W")
B, A, X, Y, D, W = range(6)
MASS = np.array([28.0, 32.0, 2.0, 30.0, 15.0, 2.0]) * 1.66054e-27
TEMP, HOT = 1000.0, 2.0
"""Initial temperature, and that of ``X`` over it."""
REACTIONS = (((X, A), (X, X, Y), "D"), ((X, B), (D, D, -1), "E"), ((X, X), (W, W, -1), "E"))
KT = K_BOLTZ * TEMP
N_REWARD = 4
REWARDS = ("number of X", "number of Y", "energy of X", "energy of B")
PARAMETERS = ("X at t=0", "T of X", "branching", "termination", "X + X", "X-B rate", "A at t=0")


class Case(NamedTuple):
    """Static description of a box."""

    x: float = 0.01  # fraction of X
    nu: float = 0.5  # collisions per particle and step
    steps: int = 20
    prob: tuple = (0.3, 0.02, 0.5)  # reaction probabilities per collision
    n_cell: int = 200
    cells: int = 64
    noise: float = 1.0  # standard deviation added to the rewards of the particles
    substeps: int = 2
    partners: int = 4
    probes: int = 0  # per cell


class Mode(NamedTuple):
    """One formulation for the scarce species, as arrays so that several run at once."""

    refer: jax.Array  # f64, 1: subtract the majority reference
    own: jax.Array  # bool, scarce particles keep their own history
    probe: jax.Array  # bool, probes are nodes of the fit
    reset: jax.Array  # bool, a changed state takes the field's value, without the old residual
    gamma: jax.Array  # f64, part of the normal equations kept from the step after


MODES = {
    "F": (0.0, False, False), "R": (1.0, False, False), "HF": (0.0, True, False),
    "HR": (1.0, True, False), "P": (0.0, False, True), "PR": (1.0, False, True),
}  # fmt: skip
"""Suffixes: ``-`` main's boundary move (no reset), ``m`` memory of the normal equations over one
collision time (``gamma = exp(-nu)`` per step)."""


# --- the exact answer ---------------------------------------------------------


def rates(state, prob, scale_xb):
    """``d(n, n e)/d(tau)`` per species, ``tau`` in collisions per particle of a gas of density 1;
    ``e`` is the mean energy.  From the collision invariants of isotropic scattering at a constant
    collision rate; the gas has no mean velocity."""
    n, ne = state
    e = ne / jnp.where(n > 0.0, n, 1.0)
    m = jnp.asarray(MASS)
    total = m[:, None] + m
    rate = n[:, None] * n * jnp.ones((6, 6)).at[X, B].set(scale_xb).at[B, X].set(scale_xb)
    after = ((m[:, None] ** 2 + m**2) * e[:, None] + 2 * m[:, None] * m * e) / total**2
    centre, inner = _shares(m[:, None], m, e[:, None], e)
    dn, dne = jnp.zeros(6), jnp.sum(rate * (after - e[:, None]), axis=1)
    for ((i, j), products, _), p in zip(REACTIONS, prob, strict=True):
        r = p * rate[i, j] * (0.5 if i == j else 1.0)
        dn = dn.at[i].add(-r).at[j].add(-r)
        # what the elastic sum above gave the pair is taken back
        dne = dne.at[i].add(-r * after[i, j]).at[j].add(-r * after[j, i])
        for s, share in _product_energies(products, centre[i, j], inner[i, j]):
            dn, dne = dn.at[s].add(r), dne.at[s].add(r * share)
    return dn, dne


def _shares(m1, m2, e1, e2):
    """Mean energy of the centre of mass and of the relative motion."""
    return (m1 * e1 + m2 * e2) / (m1 + m2), (m2 * e1 + m1 * e2) / (m1 + m2)


def _product_energies(products, centre, inner):
    present = [s for s in products if s >= 0]
    m = [MASS[s] for s in present]
    total = sum(m)
    if len(m) == 2:
        inside = [m[1] / total, m[0] / total]
    else:  # 1 and 2 leave together, opposite to 3
        pair = m[0] + m[1]
        inside = [m[0] * m[2] / (total * pair), m[1] * m[2] / (total * pair), pair / total]
    return [(s, a / total * centre + b * inner) for s, a, b in zip(present, m, inside, strict=True)]


def _runge_kutta(state, h, args):
    k1 = rates(state, *args)
    k2 = rates(jax.tree.map(functools.partial(_axpy, 0.5 * h), state, k1), *args)
    k3 = rates(jax.tree.map(functools.partial(_axpy, 0.5 * h), state, k2), *args)
    k4 = rates(jax.tree.map(functools.partial(_axpy, h), state, k3), *args)
    out = state
    for k, weight in zip((k1, k2, k3, k4), (1, 2, 2, 1), strict=True):
        out = jax.tree.map(functools.partial(_axpy, h * weight / 6.0), out, k)
    return out


def _axpy(h, a, b):
    return a + h * b


def _one_step(state, nu, args, inner=4):
    for _ in range(inner):
        state = _runge_kutta(state, nu / inner, args)
    return state


def initial_moments(case: Case):
    n = np.zeros(6)
    n[X] = case.x
    n[A] = 0.25 * (1 - case.x)
    n[B] = 1 - n[A] - n[X]
    e = np.full(6, 1.5)
    e[X] *= HOT
    return jnp.asarray(n), jnp.asarray(n * e)


def rewards_of(state):
    n, ne = state
    return jnp.stack((n[X], n[Y], ne[X], ne[B]))


def _final(state, prob, scale_xb, nu, steps):
    body = functools.partial(_scan_step, nu=nu, args=(prob, scale_xb))
    return rewards_of(lax.scan(body, state, None, length=steps)[0])


def _scan_step(state, _, nu, args):
    return _one_step(state, nu, args), None


def exact(case: Case):
    """``(gradients f64[P, R], values (mu, c) f64[steps + 1, 6, R] each)``; energies in ``k T``."""
    late, d_prob, d_rate = jax.device_get(_exact(case))
    values = [np.swapaxes(v, 1, 2) for v in late]
    mu, c = values[0][0], values[1][0]
    d_prob = (d_prob * np.array(case.prob)).T / case.x
    rows = [mu[X] + 1.5 * HOT * c[X], 1.5 * HOT * c[X], *d_prob, d_rate / case.x]
    return np.stack([*rows, mu[A] + 1.5 * c[A]]), values


@functools.partial(jax.jit, static_argnums=0)
def _exact(case: Case):
    state, prob, one = initial_moments(case), jnp.asarray(case.prob), jnp.float64(1.0)
    step = functools.partial(_path_step, nu=case.nu, args=(prob, one))
    end, path = lax.scan(step, state, None, length=case.steps)
    last = jax.jacrev(rewards_of)(end)
    pull = functools.partial(_pull_step, nu=case.nu, args=(prob, one))
    _, late = lax.scan(pull, last, path, reverse=True)
    late = jax.tree.map(_append, late, last)
    final = functools.partial(_final, nu=case.nu, steps=case.steps)
    _, d_prob, d_rate = jax.jacrev(final, argnums=(0, 1, 2))(state, prob, one)
    return late, d_prob, d_rate


def _append(rows, last):
    return jnp.concatenate((rows, last[None]))


def _path_step(state, _, nu, args):
    return _one_step(state, nu, args), state


def _pull_step(late, state, nu, args):
    pulled = jax.vmap(functools.partial(_pull, nu=nu, args=args), (None, 0))(state, late)
    return pulled, pulled


def _pull(state, cotangent, nu, args):
    return jax.vjp(functools.partial(_one_step, nu=nu, args=args), state)[1](cotangent)[0]


# --- the box ------------------------------------------------------------------


class Box(NamedTuple):
    grid: GridSpec
    chem: tuple
    cfg: ChemStatic
    params: SimParams
    static: SimStatic


def make_box(case: Case) -> Box:
    """The box with concrete arrays, also inside a traced function."""
    with jax.ensure_compile_time_eval():
        return _make_box(case)


def _make_box(case: Case) -> Box:
    """Diameters are chosen so that every pair has the same collision rate ``q``."""
    mr = MASS[:, None] * MASS / (MASS[:, None] + MASS)
    diam = 4e-10 * (mr / mr[B, B]) ** 0.25
    one, none = jnp.ones(6), jnp.zeros((6, 1))
    ones = np.ones((6, 6))
    given = tuple((i, j) for i in range(6) for j in range(i + 1, 6))
    data = SpeciesData(
        jnp.asarray(MASS), jnp.asarray(np.diag(diam)), one, 273.0 * one, one, 0.0 * one, none, none,
        *(0.0 * one,) * 4, jnp.asarray(np.stack([diam, ones, 273.0 * ones, ones])), NAMES, (0,) * 6,
        (0,) * 6, given,
    )  # fmt: skip
    t = build_species(data)
    q = float(collision_rate(jnp.ones(3), jnp.zeros(3), 0, 0, t.vss))
    side, headroom = 1e-4, 1 + 0.5 * case.x * case.steps * case.nu
    fnum = case.nu * side**3 / (q * 1e-9 * (case.n_cell - 1))
    size = int(case.cells * case.n_cell * min(1.3, headroom) + 64)
    return Box(
        GridSpec(jnp.zeros(1), jnp.array([case.cells * side]), (case.cells,), jnp.float64(side**2)),
        (t, _reactions(q * np.array(case.prob) * np.array([1.0, 1.0, 0.5]))),
        ChemStatic(rotate="no", cap_margin=1.001, spare_rows=16),
        SimParams(jnp.float64(1e-9), jnp.full(case.cells, fnum), jnp.float64(0.0)),
        SimStatic(size, 1, 6, 1, int(0.55 * case.n_cell * case.nu * 1.3 + 12), 4, 1),
    )


def _reactions(rate):
    pairs = [[() for _ in range(6)] for _ in range(6)]
    for r, ((i, j), _, _) in enumerate(REACTIONS):
        pairs[i][j] = pairs[j][i] = (r,)
    zero = jnp.zeros(3)
    return ReactionData(
        zero, zero, jnp.asarray(rate), zero, zero, ("branch", "end", "pair"),
        tuple(k for *_, k in REACTIONS), tuple(p for p, *_ in REACTIONS),
        tuple(p for _, p, _ in REACTIONS), (None,) * 3, tuple(map(tuple, pairs)),
        tuple(tuple((-1,) * 6 for _ in range(6)) for _ in range(6)),
    )  # fmt: skip


def start(key, case: Case, box: Box) -> ParticleState:
    """The same number of particles in every cell; species at random, so that the mean number of
    pairs of a scarce species in a cell is that of the rate equations."""
    n_total, size = case.cells * case.n_cell, box.static.N
    k_v, k_s, k_x = random.split(key, 3)
    n_x = max(1, round(case.x * n_total))
    n_a = round(0.25 * (n_total - n_x))
    slot = jnp.arange(size)
    cell = _first_cell(slot, case)
    order = random.permutation(k_s, n_total)
    drawn = jnp.where(order < n_x, X, jnp.where(order < n_x + n_a, A, B))
    species = jnp.full(size, B).at[:n_total].set(drawn).astype(jnp.int32)
    temp = TEMP * jnp.where(species == X, HOT, 1.0)
    v = (
        random.normal(k_v, (size, 3))
        * jnp.sqrt(K_BOLTZ * temp / jnp.asarray(MASS)[species])[:, None]
    )
    x = (cell + random.uniform(k_x, (size,)))[:, None] / case.cells * box.grid.hi
    none = energy.no_internal(box.chem[0], box.cfg, (size,))
    return ParticleState(x, v, species, slot < n_total, jnp.zeros(size), none.erot, none.evib)


def _first_cell(slot, case: Case):
    return slot % case.cells


def collide_step(state, step, key, box: Box, capture):
    table = build_table(state, box.grid)
    n_cells = table.counts.shape[0]
    cstate = CollideState(jnp.zeros((n_cells, 1, 1)), jnp.zeros((n_cells, 1, 1)))
    out = C.collide(
        state, table, cstate, box.grid, None, box.params, box.static, None, step, key, box.chem,
        box.cfg, capture,
    )  # fmt: skip
    return out[0], out[2], out[3:]


# --- the backward -------------------------------------------------------------


class Members(NamedTuple):
    order: jax.Array
    starts: jax.Array
    counts: jax.Array
    rank: jax.Array


def _members(points: Points, cells) -> Members:
    key = jnp.where(points.species >= 0, points.cell, cells)
    order = jnp.argsort(key)
    counts = jnp.zeros(cells + 1, jnp.int32).at[key].add(1)[:-1]
    starts = jnp.cumsum(counts) - counts
    rank = jnp.zeros(key.shape[0], jnp.int32).at[order].set(jnp.arange(key.shape[0]))
    return Members(order, starts, counts, rank - starts[jnp.minimum(key, cells - 1)])


def staged(before: ParticleState, cell, pairs: C.ReactPairs, substeps):
    """``(points [S + 1, N], inside bool[S, A, C])``: the states at the substep boundaries."""
    rows, cells = pairs.pi.shape
    n = before.x.shape[0]
    made = jnp.sum(pairs.pi < n, axis=0)
    part = jnp.arange(rows)[:, None] * substeps // jnp.maximum(made, 1)
    slot = jnp.stack((pairs.pi, pairs.pj, pairs.pk), axis=-1)
    v = jnp.stack((pairs.vi_post, pairs.vj_post, pairs.vk_post), axis=2)
    gone = pairs.species_post < 0
    # a role without a state after is written only where it had one before (a merged particle)
    written = pairs.accept[..., None] & (~gone | (pairs.species >= 0)) & (slot < n)
    code = jnp.arange(rows * cells * 3).reshape(rows, cells, 3)
    first = jnp.where(before.alive, before.species, -1)
    stages = [(first, before.v)]
    for b in range(1, substeps + 1):
        now = jnp.where(written & (part < b)[..., None], code, -1)
        last = jnp.full(n, -1).at[slot].max(now, mode="drop")
        pick = jnp.maximum(last, 0)
        s = jnp.where(last >= 0, pairs.species_post.reshape(-1)[pick], first)
        stages.append((s, jnp.where((last >= 0)[:, None], v.reshape(-1, 3)[pick], before.v)))
    x = _positions(before, cell, pairs, slot)
    where = _final_cells(cell, slot, written, cells)
    zero = jnp.zeros(n)
    points = [Points(where, s, x, u, Internal(zero, zero)) for s, u in stages]
    inside = jnp.stack([part == b for b in range(substeps)])
    return points, inside


def _positions(before, cell, pairs, slot):
    """New particles are where their parent is."""
    n = before.x.shape[0]
    new = jnp.where(pairs.species[..., 2] < 0, slot[..., 2], n)
    parent = before.x[jnp.minimum(slot[..., 0], n - 1)]
    return before.x.at[new].set(parent, mode="drop")


def _final_cells(cell, slot, written, cells):
    here = jnp.broadcast_to(jnp.arange(cells, dtype=jnp.int32)[None, :, None], slot.shape)
    at = jnp.where(written, slot, cell.shape[0])
    return cell.at[at].set(here, mode="drop")


class Virtual(NamedTuple):
    """Virtual pairs of every node, with the states after the elastic and the reacting branch."""

    j: jax.Array
    weight: jax.Array
    total: jax.Array  # total reaction probability
    reaction: jax.Array
    elastic: tuple  # Points of the two particles
    reacted: tuple  # Points of up to three products


def virtual_pairs(key, points: Points, m: Members, attempts, sigma, case: Case, box: Box, n_part):
    """One partner per node, drawn from the *particles* of its cell other than itself."""
    n = points.cell.shape[0]
    k_j, k_u = random.split(key)
    real = jnp.arange(n) < n_part
    others = jnp.maximum(m.counts[points.cell] - real, 1)
    shift = random.randint(k_j, (n,), 0, others) + 1
    count = jnp.maximum(m.counts[points.cell], 1)
    rank = jnp.where(real, m.rank, 0)
    j = m.order[m.starts[points.cell] + (rank + shift) % count]
    s = (jnp.maximum(points.species, 0), jnp.maximum(points.species[j], 0))
    v = (points.v, points.v[j])
    q = collision_rate(*v, *s, box.chem[0].vss)
    per = 2.0 * attempts[points.cell] / count / sigma[points.cell]
    weight = jnp.where(points.species >= 0, per * q / (case.substeps * case.partners), 0.0)
    u = random.uniform(k_u, (n, 5))
    none = jnp.full(n, -1, jnp.int32)
    draws = C.Draws(None, None, None, None, None, u[:, 0], u[:, 1], jnp.zeros((n, 0)), None)
    empty = Internal(jnp.zeros(n), jnp.zeros(n))
    triple = ((*s, none), (*v, points.v), (empty,) * 3)
    out = C.collide_pair(*box.chem, box.cfg, none, *triple, draws)
    p = tce.probabilities(
        *box.chem, box.cfg, *s, C._relative_energy(box.chem[0], *s, *v), empty, empty, none, 0.0
    )
    p = tce.selection_probabilities(p, box.cfg)
    total = jnp.sum(p, axis=1)
    column = tce.choose(p / jnp.maximum(total, 1e-300)[:, None], u[:, 2] * (1 - 1e-12), box.cfg)
    listed = jnp.asarray(box.chem[1].pair_array())[s]
    reaction = jnp.where(
        total > 0, jnp.take_along_axis(listed, jnp.maximum(column, 0)[:, None], 1)[:, 0], -1
    )
    draws = draws._replace(chi=u[:, 3], eps=u[:, 4])
    new = C.collide_pair(*box.chem, box.cfg, reaction, *triple, draws)
    return Virtual(j, weight, total, reaction, _outcome(points, j, out, 2, none >= -1),
                   _outcome(points, j, new, 3, reaction >= 0))  # fmt: skip


def _outcome(points, j, out, size, on):
    where = (points.x, points.x[j], points.x)  # nobody moves in a collision
    return tuple(
        Points(points.cell, jnp.where(on, out.species[i], -1), where[i], out.v[i], out.internal[i])
        for i in range(size)
    )


class Shared(NamedTuple):
    """What all formulations use of one substep."""

    here: Points  # stage s + 1
    back: Points  # stage s
    events: fields.OwnEvents
    pairs: Virtual  # [K, ...]
    real: jax.Array  # bool, a particle of the forward
    group: jax.Array


def substep(carry, mode: Mode, lay: fields.Layout, d: Shared, box: Box, fcfg, scarce, static):
    """One formulation back over one substep: ``(lam, gradient [P, R])``."""
    lam, grad, memory = carry
    lay = lay._replace(
        refer=lay.refer * mode.refer, own=mode.own & jnp.broadcast_to(scarce, lay.own.shape)
    )
    use = (d.here.species >= 0) & (d.real | mode.probe)
    field = functools.partial(
        _field, mode=mode, memory=memory, lay=lay, nodes=d.here, use=use, fcfg=fcfg, box=box
    )
    f, _ = field(lam)
    body = functools.partial(_partner, f=f, f_i=f.value(d.here), d=d)
    (delta, grad), _ = lax.scan(body, (jnp.zeros_like(lam), grad), d.pairs)
    pulled, lost = fields.own_history(lay, f, d.events, lam, **static)
    lam = lam + delta
    f, sums = field(lam)
    f_back = f.value(d.back)
    same = d.back.species == d.here.species
    moved = jnp.any(d.back.v != d.here.v, axis=1) | ~same
    old = jnp.where(mode.reset, 0.0, lam - f.value(d.here))
    stay = jnp.where(moved[:, None], f_back + old, lam)
    out = jnp.where(same[:, None], stay, f_back)
    mine = fields.is_own(lay, d.back.cell, d.back.species) & d.real
    return (jnp.where(mine[:, None], pulled, out), grad, memory), (lost, sums)


def _field(lam, mode: Mode, memory, lay, nodes, use, fcfg, box: Box):
    new = fields.gather(fcfg, box.chem[0], box.grid, lay, nodes, use, lam)
    all_sums = fields.remember(new, memory, mode.gamma)
    return fields.solve(fcfg, box.chem[0], box.grid, lay, all_sums), all_sums


def _partner(carry, pair, f, f_i, d: Shared):
    delta, grad = carry
    every = jax.tree.map(_concatenate, *pair.elastic, *pair.reacted)
    a, b, c, e, g = f.value(every).reshape(5, *f_i.shape)
    change = (c + e + g - a - b) * pair.total[:, None]
    phi = a + b - f_i - f_i[pair.j] + change
    return (delta + pair.weight[:, None] * phi, _add_gradient(grad, d, pair, phi, change)), None


def _add_gradient(grad, d: Shared, pair: Virtual, phi, change):
    """Rows: the three reactions, then the collision rate of X with B, summed over groups of cells."""
    half = 0.5 * (pair.weight * d.real)[:, None]
    si, sj = d.here.species, d.here.species[pair.j]
    grad = grad.at[jnp.where(pair.reaction >= 0, pair.reaction, 4), :, d.group].add(
        half * change, mode="drop"
    )
    xb = ((si == X) & (sj == B)) | ((si == B) & (sj == X))
    return grad.at[3, :, d.group].add(half * phi * xb[:, None])


GROUPS = 8
"""Blocks of cells over which errors are estimated (pooling ties neighbouring cells)."""


class Plan(NamedTuple):
    """Everything static of a run."""

    case: Case
    fcfg: fields.FieldConfig
    scarce: tuple = (X, Y, D, W)


def _probe_points(key, stage, plan: Plan, box: Box) -> Points:
    """Probes of every scarce species: Maxwellian, half as hot again as the gas."""
    case = plan.case
    species = np.tile(np.repeat(plan.scarce, case.probes), case.cells).astype(np.int32)
    per = case.probes * len(plan.scarce)
    cell = np.repeat(np.arange(case.cells, dtype=np.int32), per)
    n = species.size
    k_v, k_x = random.split(random.fold_in(key, stage))
    v = random.normal(k_v, (n, 3)) * np.sqrt(1.5 * KT / MASS[species])[:, None]
    x = (cell + random.uniform(k_x, (n,)))[:, None] / case.cells * box.grid.hi
    zero = jnp.zeros(n)
    return Points(jnp.asarray(cell), jnp.asarray(species), x, v, Internal(zero, zero))


def _join(a: Points, b: Points) -> Points:
    return jax.tree.map(_concatenate, a, b)


def _stack(*a):
    return jnp.stack(a)


def _concatenate(*a):
    return jnp.concatenate(a)


def _phi(points: Points):
    """The reward of every particle, summed over the last step's end."""
    s, e = points.species, _energy(points)
    return jnp.stack(((s == X) * 1.0, (s == Y) * 1.0, (s == X) * e, (s == B) * e), axis=1)


def _energy(points):
    mass = jnp.asarray(MASS)[jnp.maximum(points.species, 0)]
    return 0.5 * mass * jnp.sum(points.v**2, axis=1) / KT


def forward(key, plan: Plan, box: Box):
    """``(states at the start of every step, end state, checks)``."""
    state = start(key, plan.case, box)
    body = functools.partial(_forward_step, key=random.fold_in(key, 1), box=box)
    end, (states, bad) = lax.scan(body, state, jnp.arange(plan.case.steps))
    return states, end, jnp.sum(bad, axis=0)


def _forward_step(state, step, key, box):
    new, diag, _ = collide_step(state, step, key, box, capture=False)
    bad = (diag.attempts_clipped, diag.majorant_violations, diag.chem["slot_overflow"],
           diag.chem["list_overflow"])  # fmt: skip
    return new, (state, jnp.stack([jnp.asarray(b, jnp.int32) for b in bad]))


def backward(key, modes: Mode, plan: Plan, box: Box, states, end, values):
    """``(gradients [mode, P, R, G], rms errors [mode, 2, step, R], lost)`` of one run."""
    case = plan.case
    k_forward, k_noise, k_probe, k_pair = (random.fold_in(key, i) for i in (1, 2, 3, 4))
    cell = build_table(end, box.grid).cell
    zero = jnp.zeros(cell.shape[0])
    last = Points(jnp.minimum(cell, case.cells - 1), jnp.where(end.alive, end.species, -1), end.x,
                  end.v, Internal(zero, zero))  # fmt: skip
    probes = _probe_points(k_probe, case.steps * case.substeps, plan, box)
    lam = _phi(_join(last, probes))
    lam = lam + case.noise * random.normal(k_noise, lam.shape)
    n_mode = modes.refer.shape[0]
    p, rows = fields.level_of_column(1, plan.fcfg.levels).size, 6 * case.cells
    empty = fields.Sums(
        jnp.zeros((n_mode, rows, p, p)), jnp.zeros((n_mode, rows, p, N_REWARD)),
        jnp.zeros((n_mode, rows)),
    )  # fmt: skip
    lam = jnp.broadcast_to(lam, (n_mode, *lam.shape))
    carry = (lam, jnp.zeros((n_mode, 4, N_REWARD, GROUPS)), empty)
    body = functools.partial(
        _back_step, modes=modes, plan=plan, box=box, keys=(k_forward, k_probe, k_pair)
    )
    xs = (jnp.arange(case.steps), states, *(jnp.asarray(v[:-1]) for v in values))
    (lam, grad, _), (rms, lost) = lax.scan(body, carry, xs, reverse=True)
    first = jax.tree.map(functools.partial(_at, 0), states)
    return _collect(lam, grad, first, plan), jnp.moveaxis(rms, 0, 2), jnp.sum(lost)


def _at(i, a):
    return a[i]


def _collect(lam, grad, first, plan: Plan):
    """All gradients per particle of X, ``[mode, P, R, G]``."""
    case = plan.case
    n = first.x.shape[0]
    group = _group(_first_cell(jnp.arange(n), case), case)
    e = 0.5 * jnp.asarray(MASS)[first.species] * jnp.sum(first.v**2, axis=1) / KT
    is_x, is_a = first.alive & (first.species == X), first.alive & (first.species == A)
    n_x = jnp.zeros(GROUPS).at[group].add(is_x)
    mean = functools.partial(_group_mean, lam=lam[:, :n], group=group)
    rows = [mean(weight=is_x * 1.0), mean(weight=is_x * (e / HOT - 1.5)),
            *jnp.moveaxis(grad / n_x, 1, 0), mean(weight=is_a * 1.0)]  # fmt: skip
    return jnp.stack(rows, axis=1)


def _group_mean(lam, group, weight):
    number = jnp.zeros(GROUPS).at[group].add(weight != 0.0)
    total = jnp.zeros((lam.shape[0], lam.shape[2], GROUPS))
    return total.at[:, :, group].add(jnp.moveaxis(lam, 1, 2) * weight) / number


def _group(cell, case: Case):
    return cell * GROUPS // case.cells


def _all_modes(carry, xs, step, pairs, modes, lay, real, sigma, group, k_pair, plan: Plan, box):
    """One substep of every formulation, on the same virtual pairs."""
    b, here, back, inside = xs
    case, n_part = plan.case, box.static.N
    counted = here._replace(species=jnp.where(real, here.species, -1))
    virtual = functools.partial(
        virtual_pairs, points=here, m=_members(counted, case.cells),
        attempts=jnp.sum(pairs.pi < n_part, axis=0), sigma=sigma, case=case, box=box, n_part=n_part,
    )  # fmt: skip
    keys = random.split(random.fold_in(k_pair, step * case.substeps + b), case.partners)
    events = fields.events_of_pairs(pairs, here.x[:n_part], inside)
    d = Shared(here, back, events, lax.map(virtual, keys), real, group)
    scarce = jnp.isin(jnp.arange(6), jnp.asarray(plan.scarce))
    static = {"attempts": box.static.A_max, "capacity": _capacity(case)}
    body = functools.partial(
        substep, lay=lay, d=d, box=box, fcfg=plan.fcfg, scarce=scarce, static=static
    )
    # the memory stays that of the step after; ``latest`` becomes it once this step is done
    (lam, grad, memory), (lost, latest) = jax.vmap(body)(carry[:3], modes)
    return (lam, grad, memory, latest), jnp.sum(lost)


def _back_step(carry, xs, modes, plan: Plan, box: Box, keys):
    step, state, mu, c = xs
    case = plan.case
    k_forward, k_probe, k_pair = keys
    _, _, (pairs, sigma) = collide_step(state, step, k_forward, box, capture=True)
    cell = build_table(state, box.grid).cell
    stages, inside = staged(state, cell, pairs, case.substeps)
    n_part = state.x.shape[0]
    stages = [
        _join(_clip_cells(p, case), _probe_points(k_probe, step * case.substeps + b, plan, box))
        for b, p in enumerate(stages)
    ]
    real = jnp.arange(stages[0].cell.shape[0]) < n_part
    begin = stages[0]
    lay = fields.plan(plan.fcfg, box.chem[0], box.grid, begin, real & (begin.species >= 0))
    late = jax.tree.map(_stack, *stages[1:])
    early = jax.tree.map(_stack, *stages[:-1])
    body = functools.partial(
        _all_modes, step=step, pairs=pairs, modes=modes, lay=lay, real=real, sigma=sigma,
        group=_group(begin.cell, case), k_pair=k_pair, plan=plan, box=box,
    )  # fmt: skip
    xs = (jnp.arange(case.substeps), late, early, inside)
    (lam, grad, _, latest), lost = lax.scan(body, (*carry, carry[2]), xs, reverse=True)
    carry = (lam, grad, latest)
    truth = mu[jnp.maximum(begin.species, 0)]
    truth = truth + c[jnp.maximum(begin.species, 0)] * _energy(begin)[:, None]
    wrong = (carry[0] - truth) ** 2
    rms = jnp.stack([_rms(wrong, real & (begin.species == s)) for s in (X, B)], axis=1)
    return carry, (rms, jnp.sum(lost))


def _rms(wrong, on):
    return jnp.sqrt(jnp.sum(wrong * on[:, None], axis=1) / jnp.maximum(jnp.sum(on), 1))


def _clip_cells(p: Points, case):
    return p._replace(cell=jnp.minimum(p.cell, case.cells - 1))


def _capacity(case: Case):
    """Events with a scarce particle in one step: generous; ``lost`` says whether it held."""
    scarce = case.x * (1 + 0.3 * case.nu * case.steps) + 0.002
    return int(min(1.0, 4 * scarce) * case.cells * case.n_cell * case.nu + 64)


@functools.partial(jax.jit, static_argnums=2)
def run(key, modes: Mode, plan: Plan, values):
    """One forward and all its backwards: ``(gradients, rms, checks, rewards per X [R])``."""
    box = make_box(plan.case)
    states, end, bad = forward(key, plan, box)
    grad, rms, lost = backward(key, modes, plan, box, states, end, values)
    zero = jnp.zeros(end.x.shape[0])
    points = Points(None, jnp.where(end.alive, end.species, -1), end.x, end.v, Internal(zero, zero))
    n = plan.case.cells * plan.case.n_cell
    return grad, rms, jnp.append(bad, lost), jnp.sum(_phi(points), axis=0) / n


def modes_of(names, nu) -> Mode:
    rows = [(*MODES[n.rstrip("-m")], "-" not in n, np.exp(-nu) * ("m" in n)) for n in names]
    return Mode(*(jnp.asarray(column) for column in zip(*rows, strict=True)))
