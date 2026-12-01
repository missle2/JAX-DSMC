"""Toy A (2026-11-30): is the virtual collision increment attenuated in sparse cells?

volo put the cut-volume route at -0.087 against the adjoint's -0.077 (the cut cells' share of
the pattern ~28 % low), while every uniform volume gate (all / near1 / near2: weights dominated
by full cells) closed.  The volume weight of a cell is -C_c / V_c, C_c its collision increments
sum_pairs q [F(v_i') + F(v_j') - F(v_i) - F(v_j)] with F the PER-CELL FIT of the carried value.
A collision conserves momentum and energy, so a fit linear in v (or isotropic quadratic) gives
exactly zero increment: only the fit's anisotropic-quadratic and cubic parts carry collisions.
``adapt1.5`` caps the order by the cell's node count, ``guard32`` lowers it per query at
high leverage (a post-collision velocity far from the nodes) -- both shrink C_c in sparse cells.

Here, with the production code (cell_fit.fit / evaluate, the VSS kernel): a known value field
Lambda(x, v), nodes per cell N from a Maxwellian, node values Lambda + noise, the production
basis and its variants; the expected increment E[q four] from the fitted field over the exact
one, per N.

    PYTHONPATH=. python3 scratch/volfit/toy_fit.py
"""

import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "scratch/fitgate")
import variant_gate as V  # noqa: E402

from examples import ensemble_mesh as EM  # noqa: E402
from jax_dsmc import cell_fit  # noqa: E402
from jax_dsmc.ensemble_device import _pair_kernel  # noqa: E402

jax.config.update("jax_enable_x64", True)
V_REF = 238.49840532777446
DX = 0.5
SCALE = jnp.asarray([DX, DX, V_REF, V_REF, V_REF])
SCALE3 = jnp.asarray([DX, DX, DX, V_REF, V_REF, V_REF])
SCALES = {2: SCALE, 3: SCALE3}
def guard_levels(field, basis, c, x, v, scale):
    """The order the guard picks at each query (``cell_fit._guard_level``)."""
    spec = cell_fit.parse(basis)
    o = jnp.concatenate((x, v), axis=-1) / scale - field.centre[c]
    f = cell_fit.features(o.astype(jnp.float32), spec.poly)
    sizes = cell_fit._prefix_sizes(spec.poly, x.shape[-1])
    return cell_fit._guard_level(field, c, f, spec.guard, jnp.ones(c.shape, bool), sizes)


def at_level(field, basis, c, x, v, scale, level):
    """The guard fit's value at the queries under a GIVEN order per query."""
    spec = cell_fit.parse(basis)
    o = jnp.concatenate((x, v), axis=-1) / scale - field.centre[c]
    flat = field.levels.reshape((-1, *field.levels.shape[2:]))
    beta = flat[c * field.levels.shape[1] + level]
    return jnp.sum(cell_fit.features(o, spec.poly) * beta, axis=-1)


PAIRED = {"production": "cell:cubicv:adapt1.5:guard32:align0.9:both"}
BASES = {
    "production": "cell:cubicv:adapt1.5:guard32:align0.9:both",
    "prod+pair": "cell:cubicv:adapt1.5:guard32:align0.9:both:pair",
    "cubicv": "cell:cubicv",
    "cubicv+adapt": "cell:cubicv:adapt1.5",
    "cubicv+guard": "cell:cubicv:guard32",
    "quad": "cell:quad",
}


def lam_true(x, v, form):
    """A smooth value field: linear (carries nothing), anisotropic quadratic, cubic parts."""
    w = v / V_REF
    lin = 0.3 * w[:, 0] - 0.2 * w[:, 1] + 0.5 * x[:, 0]
    quad = 0.05 * (w[:, 0] ** 2 - w[:, 1] ** 2) + 0.04 * w[:, 0] * w[:, 1]
    cub = 0.004 * w[:, 0] ** 3 + 0.003 * w[:, 0] * jnp.sum(w * w, axis=1)
    return {"quad": lin + quad, "cubic": lin + quad + cub, "cubiconly": lin + cub}[form]


def increments(field, basis, x, v, cells, n_per, sp, key, partners, form, scale=SCALE):
    """``(fitted, exact)`` mean ``q four`` over every node and ``partners`` virtual partners."""
    n = x.shape[0]
    rank = jnp.arange(n) % n_per
    fit_sum = exact_sum = 0.0
    plain = basis.removesuffix(":pair")
    f_node = cell_fit.evaluate(field, cells, x, v, scale, plain)
    l_node = lam_true(x, v, form)
    for k in jax.random.split(key, partners):
        kj, kc, ke = jax.random.split(k, 3)
        u = jax.random.randint(kj, (n,), 0, n_per - 1)
        j = cells * n_per + (rank + 1 + u) % n_per
        q, vi_n, vj_n = jax.vmap(_pair_kernel, in_axes=(0, 0, 0, 0, None))(
            v, v[j], jax.random.uniform(kc, (n,)), jax.random.uniform(ke, (n,)), sp
        )
        fi = cell_fit.evaluate(field, cells, x, vi_n, scale, plain)
        fj = cell_fit.evaluate(field, cells, x[j], vj_n, scale, plain)
        if basis.endswith(":pair"):
            # one order per PAIR: the lowest any of its four queries allows
            b = basis.removesuffix(":pair")
            lv = jnp.minimum(
                jnp.minimum(guard_levels(field, b, cells, x, vi_n, scale),
                            guard_levels(field, b, cells, x[j], vj_n, scale)),
                jnp.minimum(guard_levels(field, b, cells, x, v, scale),
                            guard_levels(field, b, cells, x[j], v[j], scale)))  # fmt: skip
            fi, fj = at_level(field, b, cells, x, vi_n, scale, lv), at_level(
                field, b, cells, x[j], vj_n, scale, lv)
            f0i, f0j = at_level(field, b, cells, x, v, scale, lv), at_level(
                field, b, cells, x[j], v[j], scale, lv)
            fit_sum += float(jnp.sum(q * (fi + fj - f0i - f0j)))
        else:
            fit_sum += float(jnp.sum(q * (fi + fj - f_node - f_node[j])))
        li, lj = lam_true(x, vi_n, form), lam_true(x[j], vj_n, form)
        exact_sum += float(jnp.sum(q * (li + lj - l_node - l_node[j])))
    return fit_sum, exact_sum


def run(n_per, basis, sp, form, noise, thermal, n_cells=1024, partners=8, seed=0, dim=2):
    key = jax.random.key(seed)
    kx, kv, kn, kp = jax.random.split(key, 4)
    n = n_cells * n_per
    x = jax.random.uniform(kx, (n, dim)) * DX
    # non-equilibrium (anisotropic, drifting): an isotropic Maxwellian has zero expected increment
    v = (jax.random.normal(kv, (n, 3)) * jnp.asarray([1.0, 0.45, 0.65]) * thermal
         + jnp.asarray([-4.0, 1.0, 0.0])) * V_REF  # fmt: skip
    cells = jnp.arange(n) // n_per
    val = lam_true(x, v, form) + noise * jax.random.normal(kn, (n,))
    tab = lambda a: a.reshape(n_cells, n_per, *a.shape[1:])  # noqa: E731
    sc = SCALES[dim]
    field = cell_fit.fit(tab(x), tab(v), jnp.ones((n_cells, n_per), bool), tab(val), sc,
                         basis.removesuffix(":pair"))  # fmt: skip
    return increments(field, basis, x, v, cells, n_per, sp, kp, partners, form, sc)


def main():
    cfg, parameter, *_ = V.gate_config("c10_spec")
    sp = EM.build(cfg, parameter, EM.nominal(cfg, parameter), 1)[2]
    if "--3d" in sys.argv:
        print("--- 3-D positions, Lambda cubic, noise 0.0 (4096 cells): fitted / exact")
        print("   N  " + "  ".join(f"{b:>13s}" for b in BASES))
        for n_per in (8, 16, 24, 32, 48, 64, 96, 160):
            cols = [run(n_per, b, sp, "cubic", 0.0, 3.0, n_cells=4096, dim=3) for b in BASES.values()]
            print(f"  {n_per:3d} " + "  ".join(f"{f / e:13.3f}" for f, e in cols), flush=True)
        return
    for form, thermal, noise in (("cubic", 3.0, 0.0), ("cubic", 3.0, 0.3), ("quad", 3.0, 0.3),
                                 ("cubiconly", 3.0, 0.3)):  # fmt: skip
        print(f"--- Lambda {form}, thermal speed {thermal} V_REF, node noise {noise}: "
              f"fitted / exact collision increment")  # fmt: skip
        print("   N  " + "  ".join(f"{b:>13s}" for b in BASES))
        for n_per in (6, 10, 16, 24, 40, 64, 128):
            cols = []
            for b in BASES.values():
                f, e = run(n_per, b, sp, form, noise, thermal)
                cols.append(f / e)
            print(f"  {n_per:3d} " + "  ".join(f"{c:13.3f}" for c in cols), flush=True)


if __name__ == "__main__":
    main()
