"""Discrete vibration in the adjoint against exact sums (chem/level_adjoint.py).

Criteria, fixed before the runs: tables of ``dp_n`` against a finite difference of the exact sum to
1e-6; sampled estimators within 4 s.e. (3 rewards at a time) with s.e. below 2 % of the gradient;
every test also shows that dropping the level term misses by more than 10 s.e.
"""

import dataclasses
import functools
import os
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_dsmc.chem import energy as en
from jax_dsmc.chem import increments, levels, value
from jax_dsmc.chem import level_adjoint as la
from jax_dsmc.chem import sparta_files as sf
from jax_dsmc.chem.tables import build_species
from jax_dsmc.constants import K_BOLTZ as KB

DATA = os.path.join(os.path.dirname(__file__), "..", "examples", "chem", "data")
NAMES = ("O2", "N2", "O", "CO2")
E_REF = KB * 5000.0
N = 200_000


def table(rate=0.4, omega=None, diatoms=False):
    """O2, N2, O of air and CO2 (4 modes: 1919, 3382, 2 x 959 K) in the place of NO; ``diatoms``:
    CO2 cut to its first mode, so that the arrays hold one."""
    data = sf.read_species(
        os.path.join(DATA, "air.species"), os.path.join(DATA, "air.vss"), ("O2", "N2", "O", "NO")
    )
    theta = jnp.zeros((4, 4)).at[:, 0].set(data.vibtemp[:, 0])
    theta = theta.at[3].set(jnp.array([1918.6, 3382.0, 959.0, 959.0]))
    new = {"vibtemp": theta, "names": NAMES, "vibdof": (2, 2, 0, 8), "rotdof": (2, 2, 0, 2)}
    if diatoms:
        new |= {"vibtemp": theta[:, :1], "vibdof": (2, 2, 0, 2)}
    new |= {"rotrel": jnp.full(4, 0.3), "vibrel": jnp.full_like(new["vibtemp"], rate)}
    if omega is not None:
        new["omega"] = jnp.full(4, omega)
    t = build_species(dataclasses.replace(data, **new))
    return dataclasses.replace(
        t, zrot_inf=jnp.full(4, 18.1), tstar=jnp.full(4, 91.5),
        vibc1=jnp.full(4, 9.1e3), vibc2=jnp.full(4, 20.0),
    )  # fmt: skip


def discrete(**kw):
    return en.ChemStatic(vibrate="discrete", **kw)


# --- a known value of the outgoing state: 3 rewards, not additive between particles ------------


def reward(xp, e, *levels_and_rot):
    """``e``: translational energy; then ``(levels [.., M], erot)`` per particle."""
    y, mix, rot = e / E_REF, 0.0, 0.0
    for q, (n, erot) in enumerate(levels_and_rot):
        w = xp.asarray([1.0, 0.6, 0.3, 0.45][: np.shape(n)[-1]]) * (1.0 + 0.5 * q)
        mix = mix + xp.sum(n * w, axis=-1)
        rot = rot + (1.0 + 0.3 * q) * erot / E_REF
    out = (xp.sqrt(1.0 + y) + 0.3 * mix, xp.exp(-0.3 * mix) * (1.0 + y), (mix + rot) * y + rot**2)
    return xp.stack(xp.broadcast_arrays(*out), axis=-1)


def jax_reward(e, *internals):
    return reward(jnp, e, *[(x.vlevel, x.erot) for x in internals])


# --- the exact sums, in numpy, one energy at a time -------------------------------------------


def law(x, a):
    left = x - np.arange(int(np.floor(x)) + 1)
    p = left**a if a != 0 else np.ones_like(left)
    return p / p.sum()


def exact_exchange(theta, e, n0, rate, a, modes=(1, 1), phi=None):
    """Mean reward of a pair without rotation, ``theta``, ``n0``: ``[2, M]``."""

    def side(q, e, lev):
        if q == 2:
            return reward(np, e, (lev[0], 0.0), (lev[1], 0.0))
        ec = e + KB * np.dot(theta[q, : modes[q]], lev[q, : modes[q]])
        p = rate if phi is None else phi(ec)
        return (1 - p) * side(q + 1, e, lev) + (p * mode(q, 0, e, lev) if p > 0 else 0.0)

    def mode(q, m, e, lev):
        if m == modes[q]:
            return side(q + 1, e, lev)
        quantum, total = KB * theta[q, m], 0.0
        ec = e + lev[q, m] * quantum
        for n, p in enumerate(law(ec / quantum, a)):
            new = lev.copy()
            new[q, m] = n
            total = total + p * mode(q, m + 1, ec - n * quantum, new)
        return total

    return side(0, e, np.asarray(n0, float))


def pool_temperature(shape, thetas, energy):
    lo, hi = 0.0, energy / (KB * shape)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        f = shape * mid + sum(x / np.expm1(min(x / mid, 700.0)) for x in thetas) - energy / KB
        lo, hi = (lo, mid) if f > 0 else (mid, hi)
    return hi


def exact_dispose(theta, etot, omega, modes, rotdof, nodes=2000):
    """Mean reward over the products of a pool; only the first product may rotate (2 dof)."""
    count = len(modes)
    active = [theta[q, m] for q in range(count) for m in range(modes[q])]
    b, rot = 2.5 - omega, 0.5 * rotdof
    temp = pool_temperature(b + rot, active, etot)
    zeta = 2 * (theta / temp) / np.expm1(np.maximum(theta, 1e-9) / temp)
    left = [(q, m) for q in range(count) for m in range(modes[q])]

    def draw(k, e, lev, erot):
        if k == len(left):
            return reward(np, e, *[(lev[q], erot * (q == 0)) for q in range(count)])
        q, m = left[k]
        a = b - 1 + 0.5 * sum(zeta[s] for s in left[k + 1 :])
        quantum, total = KB * theta[q, m], 0.0
        for n, p in enumerate(law(e / quantum, a)):
            new = lev.copy()
            new[q, m] = n
            total = total + p * draw(k + 1, e - n * quantum, new, erot)
        return total

    zero = np.zeros((count, 4))
    if not rotdof:
        return draw(0, etot, zero, 0.0)
    rest = b + 0.5 * sum(zeta[s] for s in left)
    u = (np.arange(nodes) + 0.5) / nodes
    erot = etot * (1.0 - u ** (1.0 / rest))
    return np.mean([draw(0, etot - x, zero, x) for x in erot], axis=0)


def slope(f, x, h):
    """Central difference with its next order removed."""
    d1 = (f(x + h) - f(x - h)) / (2 * h)
    d2 = (f(x + 2 * h) - f(x - 2 * h)) / (4 * h)
    return (4 * d1 - d2) / 3


def bump(theta, q, m, x):
    out = np.array(theta, float)
    out[q, m] = x
    return out


def check(sample, exact, without):
    """The pass criterion, and that the level term matters."""
    sample = np.asarray(sample)
    mean, se = sample.mean(0), sample.std(0) / np.sqrt(len(sample))
    assert np.all(np.abs(mean - exact) < 4 * se), (mean, exact, se)
    assert np.all(se < 0.02 * np.abs(exact)), (se / exact,)
    miss = np.abs(np.asarray(without).mean(0) - exact) / se
    assert miss.max() > 10, miss


TABLE = jax.jit(functools.partial(la.level_derivative, max_level=80))
JUMP = jax.jit(la.level_jump)


def uniform(seed, k, n=N):
    return jax.random.uniform(jax.random.key(seed), (n, k))


def rows(x, n=N):
    return jnp.broadcast_to(jnp.asarray(x), (n, *np.shape(x)))


# --- one level ------------------------------------------------------------------


@pytest.mark.parametrize("a", [0.05, 0.4, 0.73, 1.5, 4.2])
@pytest.mark.parametrize("x", [0.7, 1.3, 5.02, 17.6, 60.4])
def test_level_table_and_jump(a, x):
    f_x, f_a = (lambda s: law(s, a)), (lambda s: law(x, s))
    got = {}
    for name, dx, da, f, at in (("x", 1.0, 0.0, f_x, x), ("a", 0.0, 1.0, f_a, a)):
        args = [jnp.array([z]) for z in (x, dx, a, da)]
        got[name] = np.asarray(TABLE(*args))[0]
        want = np.zeros(81)
        d = slope(f, at, 1e-4 * at)
        want[: len(d)] = d
        np.testing.assert_allclose(got[name], want, atol=1e-6 * max(1.0, np.abs(want).max()))
        assert abs(got[name].sum()) < 1e-10
    args = [rows(z) for z in (x, 0.8, a, 0.3)]
    n, weight = JUMP(*args, uniform(1, 2))
    g = np.cos(0.4 * np.arange(82)) + 0.05 * np.arange(82)
    sample = np.asarray(weight) * (g[np.asarray(n)] - g[np.asarray(n) - 1])
    want = (0.8 * got["x"] + 0.3 * got["a"]) @ g[:81]
    assert abs(sample.mean() - want) <= 4 * sample.std() / np.sqrt(N) + 1e-12
    if x > 1:
        assert np.all((np.asarray(n) >= 1) & (np.asarray(n) <= np.floor(x)))
        forced = levels.level_invert(args[0], args[2], la.forced_uniform(args[0], args[2], n))
        np.testing.assert_array_equal(forced, n)


# --- exchange -------------------------------------------------------------------


def phi_vib(t, ec):
    temp = ec / (KB * 2.76)
    return min(1.0, temp**0.74 / 9.1e3 * np.exp(-20.0 * temp ** (-1 / 3)))


EXCHANGE = {
    "N2-O2": (1, 0, "constant", (1, 0), 3.3e-19),
    "N2-O2 variable": (1, 0, "variable", (1, 0), 3.3e-19),
    "N2-N2": (1, 1, "constant", (1, 0), 2.1e-19),
    "CO2-O": (3, 2, "constant", (3, 0), 1.4e-19),
    "CO2-O bend": (3, 2, "constant", (3, 2), 1.4e-19),
}


@pytest.mark.parametrize("case", EXCHANGE)
def test_exchange_derivative(case):
    isp, jsp, relax, (s, m), e = EXCHANGE[case]
    omega = 0.74
    t = table(omega=omega, diatoms=isp != 3)
    cfg, width = discrete(rotate="no", relax=relax), t.vibtemp.shape[1]
    n0 = np.zeros((2, 4), int)
    n0[0, 0], n0[1, 0] = 2, (1 if t.vibdof[jsp] else 0)
    if isp == 3:
        n0[0, 2] = 3
    pair = np.asarray(t.vibtemp)[np.array([isp, jsp])]
    modes = (t.vibdof[isp] // 2, t.vibdof[jsp] // 2)
    phi = functools.partial(phi_vib, t) if relax == "variable" else None
    exact = 0.0
    for q, sp in enumerate((isp, jsp)):
        if sp == s:
            f = lambda x, q=q: exact_exchange(  # noqa: E731
                bump(pair, q, m, x), e, n0, 0.4, 1.5 - omega, modes, phi
            )
            exact = exact + slope(f, pair[q, m], 0.02)
    ints = [en.Internal(jnp.zeros(N), jnp.zeros(N), rows(n0[q, :width])) for q in range(2)]
    u, w = uniform(2, en.n_uniforms_exchange(t, cfg)), uniform(3, la.n_jump_uniforms(t, cfg, 2))
    base = rows(np.array([1.0, 1.0, 1.0]))
    run = jax.jit(functools.partial(
        la.exchange_derivative, t, la.vibtemp_direction(t, s, m), cfg, rows(isp), rows(jsp),
        rows(e), jnp.zeros(N), *ints, u, value=jax_reward, base=base,
    ))  # fmt: skip
    sample = np.concatenate([run(x) for x in (w, *(uniform(q, w.shape[1]) for q in range(30, 41)))])
    # without the level term: the tangent of the kernel at fixed uniforms alone
    path = jax.jit(functools.partial(_pathwise, t, s, m, cfg, isp, jsp, e, ints, u))()
    check(sample, exact, path)


def _pathwise(t, s, m, cfg, isp, jsp, e, ints, u):
    run = functools.partial(_forward, cfg=cfg, isp=isp, jsp=jsp, e=e, ints=ints, u=u)
    return jax.jvp(run, (t,), (la.vibtemp_direction(t, s, m),))[1]


def _forward(t, cfg, isp, jsp, e, ints, u):
    ints = [
        x._replace(evib=la.level_energy(t, rows(s), x.vlevel))
        for s, x in zip((isp, jsp), ints, strict=True)
    ]
    out = en.exchange(t, cfg, rows(isp), rows(jsp), rows(e), *ints, u)
    return jax_reward(*out)


def test_exchange_with_rotation_matches_a_common_number_difference():
    """With rotation (variable numbers): against the forward at theta +- h with common uniforms,
    averaged over a spread of energies."""
    t = table(omega=0.74, diatoms=True)
    cfg, n = discrete(relax="variable"), 2 * N
    rng = np.random.default_rng(5)
    e = jnp.asarray(rng.gamma(1.76, KB * 8000.0, n))
    lev = [
        jnp.zeros((n, 1), jnp.int32).at[:, 0].set(jnp.asarray(rng.integers(0, 4, n))) for _ in "ab"
    ]
    ints = [en.Internal(jnp.asarray(rng.exponential(KB * 8000.0, n)), jnp.zeros(n), x) for x in lev]
    isp, jsp = rows(1, n), rows(0, n)
    u = uniform(6, en.n_uniforms_exchange(t, cfg), n)
    run = functools.partial(_spread, cfg=cfg, isp=isp, jsp=jsp, e=e, ints=ints, u=u)
    direction = la.vibtemp_direction(t, 1, 0)
    sample = jax.jit(functools.partial(
        la.exchange_derivative, t, direction, cfg, isp, jsp, e, jnp.zeros(n), *ints, u,
        value=jax_reward, base=run(t),
    ))(uniform(7, la.n_jump_uniforms(t, cfg, 2), n))  # fmt: skip
    for h in (150.0, 300.0):
        ends = [run(dataclasses.replace(t, vibtemp=t.vibtemp.at[1, 0].add(s))) for s in (h, -h)]
        fd = np.asarray((ends[0] - ends[1]) / (2 * h))
        gap = np.asarray(sample) - fd
        se = gap.std(0) / np.sqrt(n)
        assert np.all(np.abs(gap.mean(0)) < 4 * se), (np.asarray(sample).mean(0), fd.mean(0), se)
        # the finite difference is the noisy side: ask for 5 % of the gradient in the best reward
        assert np.min(se / np.abs(fd.mean(0))) < 0.05


def _spread(t, cfg, isp, jsp, e, ints, u):
    ints = [
        x._replace(evib=la.level_energy(t, s, x.vlevel))
        for s, x in zip((isp, jsp), ints, strict=True)
    ]
    return jax_reward(*en.exchange(t, cfg, isp, jsp, e, *ints, u))


# --- disposal -------------------------------------------------------------------

DISPOSE = {
    "N2+O": ((1, 2, -1), (1, 0), 4.3e-19, True),
    "N2+O2": ((1, 0, -1), (0, 0), 4.3e-19, False),
    "CO2+O": ((3, 2, -1), (3, 1), 1.9e-19, False),
    "O2+N2+O": ((0, 1, 2), (0, 0), 3.7e-19, False),
}


@pytest.mark.parametrize("case", DISPOSE)
@pytest.mark.parametrize("which", ["theta", "heat"])
def test_dispose_derivative(case, which):
    species, (s, m), etot, rotate = DISPOSE[case]
    omega = 0.74
    t = table(omega=omega, diatoms=3 not in species)
    cfg = discrete(rotate="smooth" if rotate else "no")
    real = [x for x in species if x >= 0]
    theta = np.asarray(t.vibtemp)[np.array(real)]
    modes = [t.vibdof[x] // 2 for x in real]
    q = real.index(s)
    n0 = 2  # the reactants held two quanta of the mode: the pool moves with theta
    rot = 2 if rotate else 0
    if which == "theta":
        f = lambda x: exact_dispose(  # noqa: E731
            bump(theta, q, m, x), etot + n0 * KB * (x - theta[q, m]), omega, modes, rot
        )
        exact, unit = slope(f, theta[q, m], 0.02), 1.0
        direction, e_dot = la.vibtemp_direction(t, s, m), n0 * KB
    else:
        f = lambda x: exact_dispose(theta, x * E_REF, omega, modes, rot)  # noqa: E731
        exact, unit = slope(f, etot / E_REF, 1e-5), 1.0
        direction, e_dot = jax.tree.map(jnp.zeros_like, t), E_REF
    u, w = uniform(8, en.n_uniforms_dispose(t, cfg)), uniform(9, la.n_jump_uniforms(t, cfg, 3))
    run = jax.jit(functools.partial(
        la.dispose_derivative, t, direction, cfg, *[rows(x) for x in species], rows(etot),
        rows(e_dot * unit), u, value=jax_reward,
    ))  # fmt: skip
    # an absent third product contributes nothing to `reward`: levels and rotation 0
    path = jax.jit(functools.partial(_dispose_path, t, direction, e_dot, cfg, species, etot, u))()
    sample = np.concatenate([run(x) for x in (w, uniform(30, w.shape[1]), uniform(31, w.shape[1]))])
    check(sample, exact, path)


def _dispose_path(t, direction, e_dot, cfg, species, etot, u):
    run = functools.partial(_dispose, cfg=cfg, species=species, u=u)
    return jax.jvp(run, (t, rows(etot)), (direction, rows(float(e_dot))))[1]


def _dispose(t, etot, cfg, species, u):
    return jax_reward(*en.dispose(t, cfg, *[rows(x) for x in species], etot, u))


# --- whole virtual pairs --------------------------------------------------------------


class ByLevel(NamedTuple):
    """A field of the level: the energy it sees is that of the unperturbed temperatures."""

    field: object
    vibtemp: jax.Array

    def value(self, points):
        s = jnp.maximum(points.species, 0)
        evib = KB * jnp.sum(points.internal.vlevel * self.vibtemp[s], axis=-1)
        return self.field.value(points._replace(internal=points.internal._replace(evib=evib)))


HOT = 12000.0


def air_pairs(key, t, n):
    """Hot pairs of all species combinations, with levels 0 to 5, and a third body."""
    points = []
    for one in jax.random.split(key, 3):
        k = jax.random.split(one, 5)
        s = jax.random.randint(k[0], (n,), 0, t.n_species, jnp.int32)
        v = jax.random.normal(k[1], (n, 3)) * jnp.sqrt(KB * HOT / t.vss.mass[s])[:, None]
        molecule = jnp.asarray(t.rotdof)[s] > 0
        level = jnp.where(molecule, jax.random.randint(k[2], (n,), 0, 6, jnp.int32), 0)
        erot = jax.random.exponential(k[3], (n,)) * KB * HOT * molecule
        internal = en.Internal(erot, jnp.zeros(n), level[:, None])
        zero = jnp.zeros(n, jnp.int32)
        points.append(value.Points(zero, s, jax.random.uniform(k[4], (n, 2)), v, internal))
    return increments.Pairs(*points, jnp.full(n, 1e25))


def _with_energies(t, pairs):
    out = []
    for p in pairs[:3]:
        evib = la.level_energy(t, p.species, p.internal.vlevel)
        out.append(p._replace(internal=p.internal._replace(evib=evib)))
    return increments.Pairs(*out, pairs.density)


def _whole_increment(t, field, rx, cfg, pairs, u):
    out = increments.increment(field, t, rx, cfg, _with_energies(t, pairs), u)
    return out.two + out.three


def _vibtemp_batch(key, field, t, rx, cfg, n, steps):
    """``(estimate, finite differences at every step)`` on the same pairs and uniforms, and the
    mean reaction probability."""
    k_u, k_jump, k_pairs = jax.random.split(key, 3)
    pairs = air_pairs(k_pairs, t, n)
    u, w = increments.uniforms(k_u, n, t, rx, cfg), jnp.full(n, 1.0 / n)
    at = jnp.array([[1, 0], [0, 0]])
    ready = _with_energies(t, pairs)
    got = la.pair_vibtemp(field, t, rx, cfg, ready, u, w, k_jump, at, jnp.full(n, HOT))
    run = functools.partial(_whole_increment, field=field, rx=rx, cfg=cfg, pairs=pairs, u=u)
    fd = []
    for h in steps:
        for s in (1, 0):
            ends = [run(dataclasses.replace(t, vibtemp=t.vibtemp.at[s, 0].add(d))) for d in (h, -h)]
            fd.append(w @ (ends[0] - ends[1]) / (2 * h))
    chance = 0.0
    if rx is not None:
        ordered = increments.ordered(ready, u)
        chance = jnp.mean(jnp.sum(increments.chances(t, rx, cfg, ordered).total, axis=-1))
    return got, jnp.stack(fd).reshape(len(steps), 2, -1).swapaxes(1, 2), chance


def vibtemp_check(kind, batches=60, n=20_000, steps=(100.0, 200.0), seed=5):
    data = sf.read_species(
        os.path.join(DATA, "air.species"),
        os.path.join(DATA, "air.vss"),
        ("O2", "N2", "O", "N", "NO"),
    )
    data = dataclasses.replace(data, vibrel=jnp.full_like(data.vibrel, 0.3))
    t, cfg = build_species(data), discrete(partial_energy=kind in ("inert", "reacting"))
    rx = None if kind == "inert" else sf.read_reactions(os.path.join(DATA, "air.tce"), data)
    if rx is not None:  # half as fast again, so that reactions weigh in
        rx = dataclasses.replace(rx, a=1.5 * rx.a)
    if kind == "sharp":  # powers of E - Ea near or below 0 for excited pairs: the boundary term
        scale = 3e4 ** (rx.b + 2.4)
        rx = dataclasses.replace(rx, a=rx.a * scale, b=jnp.full_like(rx.b, -2.4))
    field = value.smooth_field(jax.random.key(4), t.vss.mass, HOT, 2, 1.0, columns=2)
    field = ByLevel(field, t.vibtemp)
    run = functools.partial(_vibtemp_batch, field=field, t=t, rx=rx, cfg=cfg, n=n, steps=steps)
    return jax.lax.map(jax.jit(run), jax.random.split(jax.random.key(seed), batches))


@pytest.mark.parametrize("kind", ["inert", "reacting", "all energy", "sharp"])
def test_pair_vibtemp_against_the_increments(kind):
    """The whole derivative of ``increments.increment``: exchange, reactions, scattering, field,
    and (``all energy``, ``sharp``: levels count towards the threshold) reaction probabilities."""
    got, fd, chance = (np.asarray(a) for a in vibtemp_check(kind))
    assert kind == "inert" or chance.mean() > 0.03
    for step in range(2):
        gap = got - fd[:, step]
        se = gap.std(0) / np.sqrt(len(gap))
        size = np.abs(fd[:, step].mean(0))
        assert np.all(np.abs(gap.mean(0)) < 4 * se), (got.mean(0), fd[:, step].mean(0), se)
        assert np.min(se / size) < 0.05, se / size


# --- the boundary term --------------------------------------------------------------


def opening_terms(omega, extra=0.0):
    """Mean over the pair energy (density ``E^b exp(-E / k T)``) of a level draw with exponent
    ``3/2 - omega + extra``: ``(FD in theta, sum of dp_n and dG terms, boundary term)``.

    ``E = theta (N + s^p)`` between openings: the substitution removes the end singularity."""
    a, theta, temp, shape = 1.5 - omega + extra, 3371.0, 9000.0, 1.2
    s, ws = np.polynomial.legendre.leggauss(400)
    s, ws, power = 0.5 * (s + 1), 0.5 * ws, 1.0 if a == 0 else max(4.0, 4.0 / abs(a))

    def density(e):
        return e**shape * np.exp(-e / temp) / temp ** (1 + shape)

    def g(n, e):
        return np.exp(-0.2 * n) * (1.0 + e / 5000.0) + 0.1 * n

    def moments(theta):
        total = inner = edge = 0.0
        for top in range(60):
            y = s**power  # E / theta - top
            w = ws * power * s ** (power - 1) * theta
            n = np.arange(top + 1)[:, None]
            left = top - n + y
            law = left**a if a != 0 else np.ones_like(left)
            total_law = law.sum(0)
            p = law / total_law
            e = theta * (top + y)
            rho = density(e) * w
            value = g(n, theta * left)
            total += np.sum(rho * (p * value).sum(0))
            # d/dtheta at fixed E: d(E/theta) = -E/theta^2, dE' = -n
            score = a / left * (-e / theta**2)
            dp = p * (score - (p * score).sum(0))
            slope_g = np.exp(-0.2 * n) / 5000.0
            inner += np.sum(rho * (dp * value - p * n * slope_g).sum(0))
            if top:
                # jump of the mean value where level `top` opens, E = top theta
                old = np.arange(top)
                before = (top - old.astype(float)) ** a
                before = np.sum(before * g(old, theta * (top - old))) / before.sum()
                if a > 0:
                    jump = 0.0
                elif a == 0:
                    jump = (g(top, 0.0) - before) / (top + 1)
                else:
                    jump = g(top, 0.0) - before  # the new level takes everything
                edge -= density(top * theta) * jump * top
        return total, inner, edge

    h = 2.0
    fd = slope(lambda x: moments(x)[0], theta, h)
    return fd, moments(theta)[1], moments(theta)[2]


@pytest.mark.parametrize("omega, extra, edge", [
    (0.74, 0.0, False), (1.2, 0.0, False), (1.4, 0.0, False),
    (1.5, 0.0, True), (1.7, 0.0, True), (1.7, 0.45, False),
])  # fmt: skip
def test_boundary_term_only_from_omega_three_halves(omega, extra, edge):
    """Zero below 3/2; needed from 3/2 on, unless dof still to draw lift the exponent above 0."""
    fd, inner, boundary = opening_terms(omega, extra)
    assert inner + boundary == pytest.approx(fd, rel=1e-5)
    assert (abs(inner / fd - 1) > 0.05) == edge
    assert (boundary != 0.0) == edge


def test_large_omega_is_refused():
    assert la.check_levels(table()) < 1.0
    with pytest.raises(ValueError, match="3/2"):
        la.check_levels(table(omega=1.5))


# --- equilibrium -------------------------------------------------------------------


def test_equilibrium_energy_and_derivative():
    """``e_v(T; theta) = k theta / (exp(theta / T) - 1)`` and its derivatives, for N2 and CO2, and
    a value that is no energy against the exact sum."""
    t, cfg, temp = table(), discrete(), 2500.0
    for s, m in ((1, 0), (0, 0), (3, 2)):
        th = float(t.vibtemp[s, m])
        n = np.arange(400)

        def mean(theta, temp, n=n):
            p = np.exp(-n * theta / temp) * -np.expm1(-theta / temp)
            return np.array([p @ (KB * n * theta) / E_REF, p @ np.exp(-0.3 * n)])

        value = functools.partial(_mode_value, theta_ref=th, m=m)
        for name in ("theta", "temp"):
            at = th if name == "theta" else temp
            f = (lambda x: mean(x, temp)) if name == "theta" else (lambda x: mean(th, x))
            exact = slope(f, at, 1e-3 * at)
            d = (
                la.vibtemp_direction(t, s, m)
                if name == "theta"
                else jax.tree.map(jnp.zeros_like, t)
            )
            sample = np.asarray(la.equilibrium_derivative(
                t, d, cfg, rows(s), rows(temp), rows(float(name == "temp")),
                uniform(11, en.n_uniforms_sample(t, cfg)), uniform(12, la.n_jump_uniforms(t, cfg, 1)),
                value,
            ))  # fmt: skip
            if name == "theta":  # the reward tallies e_v: its own derivative
                got = en.sample_internal(
                    t, cfg, rows(s), rows(temp), uniform(13, en.n_uniforms_sample(t, cfg))
                )
                own = la.level_energy_dot(d, rows(s), got.vlevel) / E_REF
                sample = sample + np.asarray(own)[:, None] * np.array([1.0, 0.0])
            se = sample.std(0) / np.sqrt(N)
            # the exact side is a difference quotient, good to 1e-9
            assert np.all(np.abs(sample.mean(0) - exact) < 4 * se + 1e-9 * np.abs(exact))
            assert np.all(se < 0.02 * np.abs(exact))


def _mode_value(internal, theta_ref, m):
    n = internal.vlevel[:, m]
    return jnp.stack([KB * n * theta_ref / E_REF, jnp.exp(-0.3 * n)], axis=-1)


def test_equilibrium_rotation_is_pathwise():
    t, cfg = table(), discrete()
    zero = jax.tree.map(jnp.zeros_like, t)
    got = la.equilibrium_derivative(
        t, zero, cfg, rows(1), rows(1000.0), rows(1.0), uniform(1, en.n_uniforms_sample(t, cfg)),
        uniform(2, la.n_jump_uniforms(t, cfg, 1)), _rotation_value,
    )  # fmt: skip
    # E[e^2] = 2 (k T)^2: derivative 4 k^2 T
    assert float(got.mean()) == pytest.approx(4 * KB**2 * 1000.0 / E_REF**2, rel=0.02)


def _rotation_value(internal):
    return (internal.erot[:, None] / E_REF) ** 2


# --- the fit's columns ----------------------------------------------------------------


def test_level_features_fit_a_kinked_value():
    """A value with a bump on the first levels and a smooth tail: per-level columns get it, a
    quadratic in the level does not."""
    n = jnp.asarray(np.random.default_rng(0).geometric(0.3, 20_000) - 1)
    want = np.asarray(1.0 / (1.0 + 0.2 * n) + (n == 1) - 0.5 * (n == 0))
    columns = np.asarray(la.level_features(n, 3371.0, 9000.0, 3))
    np.testing.assert_allclose(columns[:, :4].sum(1), 1.0)
    quadratic = np.stack([np.ones(n.size), n, n**2], axis=1)
    errors = []
    for design in (columns, quadratic):
        fit = design @ np.linalg.lstsq(design, want, rcond=None)[0]
        errors.append(np.sqrt(np.mean((fit - want) ** 2)) / want.std())
    assert errors[0] < 0.02 and errors[1] > 0.2


def test_score_variance_is_infinite_where_the_jump_form_is_not():
    """Second moments over the pair energy near an opening, ``y`` its distance: the score's grows
    as ``y^(a - 1)`` (a = 0.76: without bound), the jump estimator's as ``y^(2 a - 1)``."""
    a, size = 0.76, 4000
    grow = []
    for y in (1e-2, 1e-6):
        x, one = rows(4.0 + y, size), rows(1.0, size)
        n = levels.level_invert(x, rows(a, size), uniform(1, 1, size)[:, 0])
        p = np.asarray(law(4.0 + y, a))
        score = np.asarray(la.level_derivative(x[:1], one[:1], rows(a, 1), rows(0.0, 1), 4))[0] / p
        weight = np.asarray(
            la.level_jump(x, one, rows(a, size), rows(0.0, size), uniform(2, 2, size))[1]
        )
        grow.append((y * p @ score**2, y * np.mean(weight**2)))
        assert n.shape == (size,)
    assert grow[1][0] > 5 * grow[0][0]  # not integrable: y E[score^2] grows as y -> 0
    assert grow[1][1] < 0.1 * grow[0][1]
