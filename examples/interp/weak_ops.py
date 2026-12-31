"""Closed-form collision increments of a cell's polynomial value field.

For equal masses and VSS scattering a pair ``(v_i, v_j)`` leaves with ``V +- |g| n / 2``,
``V = (v_i + v_j) / 2``, ``g = v_i - v_j``.  In the sum over the two particles odd powers of ``n``
cancel, so for a polynomial of degree three in ``v`` only ``E[n n]`` enters:

    E[psi(v_i') + psi(v_j') - psi(v_i) - psi(v_j)] = kappa (|g|^2 tr M - 3 g.M g),
    M = B + 3 C.V,   kappa = alpha / ((alpha + 1)(alpha + 2)),

``B`` and ``C`` the symmetric tensors of the quadratic and cubic coefficients.  The value's offset,
its dependence on position, its linear terms and ``|v|^2`` drop out exactly.  Summed over ALL
partners of the cell this needs, per particle, the ``q``-weighted moments of the partners up to
degree three (:func:`increment_rows`): no virtual partner, no angle, no post-collision query.

Next to a surface the field is two polynomials, ahead / behind ``v.n = 0``.  For isotropic
scattering the average over the sphere of radius ``|g|/2`` cut by that plane is closed too
(:func:`split_gain`: moments of a spherical cap).

Arrays are per cell: ``C`` cells, ``P`` places, velocities in the fit's scaled units.
"""

from __future__ import annotations

import functools

import jax.numpy as jnp
import numpy as np

from jax_dsmc import cell_fit


def kappa(alpha):
    """``(1 - E[cos^2 chi]) / 4`` of the VSS law."""
    return alpha / ((alpha + 1.0) * (alpha + 2.0))


@functools.cache
def velocity_terms(poly, dim):
    """Columns of ``poly`` that are velocity monomials of degree 2 and 3, with their variables
    (0..2); refuses a basis with position-velocity products."""
    two, three = [], []
    for k, t in enumerate(cell_fit.monomials(poly, dim)):
        vel = [i - dim for i in t if i >= dim]
        if vel and len(vel) < len(t):
            raise ValueError(f"{poly}: products of position and velocity have no closed form here")
        if len(vel) == 2:
            two.append((k, *vel))
        elif len(vel) == 3:
            three.append((k, *vel))
        elif len(vel) > 3:
            raise ValueError(f"{poly}: velocity degree {len(vel)}")
    return np.array(two, int).reshape(-1, 3), np.array(three, int).reshape(-1, 4)


def partner_moments(o, w):
    """``sum_j w_ij (1, o_j, o_j o_j, o_j o_j o_j)`` for ``w f64[C, P, P]``, ``o f64[C, P, 3]``."""
    c, p, _ = o.shape
    o2 = (o[..., :, None] * o[..., None, :]).reshape(c, p, 9)
    o3 = (o2[..., :, None] * o[..., None, :]).reshape(c, p, 27)
    table = jnp.concatenate((jnp.ones((c, p, 1)), o, o2, o3), axis=-1)
    m = w @ table
    shape = (c, p)
    return (m[..., 0], m[..., 1:4], m[..., 4:13].reshape(*shape, 3, 3),
            m[..., 13:].reshape(*shape, 3, 3, 3))  # fmt: skip


def increment_rows(o, w, kap, poly, dim):
    """``A f64[C, P, p]``: ``A[c, i, k] = sum_j w_ij E[increment of column k in pair (i, j)]``;
    the particles' increments of a field ``beta`` are ``A beta``."""
    m0, m1, m2, m3 = partner_moments(o, w)
    outer = o[..., :, None] * o[..., None, :]
    # sum_j w g_b g_c and sum_j w o_ja g_b g_c
    cross = o[..., :, None] * m1[..., None, :]
    gg = outer * m0[..., None, None] - cross - jnp.swapaxes(cross, -1, -2) + m2
    c3 = o[..., None, :, None] * m2[..., :, None, :]  # [a, b, c] = o_b m2_ac
    ogg = outer[..., None, :, :] * m1[..., :, None, None] - c3 - jnp.swapaxes(c3, -1, -2) + m3
    vgg = 0.5 * (o[..., :, None, None] * gg[..., None, :, :] + ogg)
    eye = jnp.eye(3)
    d2 = eye * jnp.trace(gg, axis1=-2, axis2=-1)[..., None, None] - 3.0 * gg
    d3 = eye * jnp.trace(vgg, axis1=-2, axis2=-1)[..., None, None] - 3.0 * vgg
    two, three = velocity_terms(poly, dim)
    rows = jnp.zeros((*o.shape[:2], len(cell_fit.monomials(poly, dim))))
    rows = rows.at[..., two[:, 0]].set(d2[..., two[:, 1], two[:, 2]])
    if len(three):
        k, a, b, c = three.T
        rows = rows.at[..., k].set(d3[..., a, b, c] + d3[..., b, a, c] + d3[..., c, a, b])
    return kap * rows


def tensors(beta, poly, dim):
    """``(b1 [.., 3], B [.., 3, 3], C [.., 3, 3, 3])`` symmetric tensors of the velocity
    coefficients of ``beta [..., p]`` (one value column)."""
    two, three = velocity_terms(poly, dim)
    b1 = beta[..., 1 + dim : 4 + dim]
    b2 = jnp.zeros((*beta.shape[:-1], 3, 3))
    b3 = jnp.zeros((*beta.shape[:-1], 3, 3, 3))
    for k, a, b in two:
        for s, t in {(a, b), (b, a)}:
            b2 = b2.at[..., s, t].add(beta[..., k] * (1.0 if a == b else 0.5))
    for k, a, b, c in three:
        perms = {(a, b, c), (a, c, b), (b, a, c), (b, c, a), (c, a, b), (c, b, a)}
        for s, t, u in perms:
            b3 = b3.at[..., s, t, u].add(beta[..., k] / len(perms))
    return b1, b2, b3


def cap_moments(mu0):
    """``(above, below)``: ``E[mu^k; mu > mu0]`` and ``E[mu^k; mu < mu0]``, ``k = 0..3``, for a
    direction uniform on the sphere (``mu`` uniform on ``[-1, 1]``)."""
    m = jnp.clip(mu0, -1.0, 1.0)
    above = tuple((1.0 - m ** (k + 1)) / (2.0 * (k + 1)) for k in range(4))
    below = tuple((m ** (k + 1) - (-1.0) ** (k + 1)) / (2.0 * (k + 1)) for k in range(4))
    return above, below


def _cap_value(v_mid, r, normal, coef, moments):
    """Average of one polynomial (``coef = (b0, b1, B, C)``, broadcast over the pairs) over its
    part of the sphere ``v_mid + r n``."""
    b0, b1, b2, b3 = coef
    m0, m1, m2, m3 = moments
    cv = jnp.einsum("...abc,...c->...ab", b3, v_mid)
    cvv = jnp.einsum("...ab,...b->...a", cv, v_mid)
    bv = jnp.einsum("...ab,...b->...a", b2, v_mid)
    value = b0 + jnp.sum((b1 + bv + cvv) * v_mid, axis=-1)
    grad_n = jnp.sum((b1 + 2.0 * bv + 3.0 * cvv) * normal, axis=-1)
    h = b2 + 3.0 * cv
    h_nn = jnp.einsum("...a,...ab,...b->...", normal, h, normal)
    c_n = jnp.einsum("...a,...abc->...bc", normal, b3)
    c_nnn = jnp.einsum("...a,...ab,...b->...", normal, c_n, normal)
    side_h = jnp.trace(h, axis1=-2, axis2=-1) - h_nn
    side_c = jnp.trace(c_n, axis1=-2, axis2=-1) - c_nnn
    return (value * m0 + r * grad_n * m1 + r**2 * (h_nn * m2 + side_h * (m0 - m2) / 2.0)
            + r**3 * (c_nnn * m3 + 3.0 * side_c * (m1 - m3) / 2.0))  # fmt: skip


def split_gain(vi, vj, normal, ahead, behind, chi):
    """``E[f(v_i') + f(v_j')]`` over isotropic scattering for a field that is the polynomial
    ``ahead`` where ``v.n > 0`` and ``behind`` elsewhere: each ``(centre, b0, b1, B, C)`` in the
    pairs' leading shape; ``chi = (ahead, behind)`` the two particles' summed position parts."""
    mid = 0.5 * (vi + vj)
    r = 0.5 * jnp.sqrt(jnp.sum((vi - vj) ** 2, axis=-1))
    mu0 = -jnp.sum(mid * normal, axis=-1) / jnp.maximum(r, 1e-12)
    above, below = cap_moments(mu0)
    out = chi[0] * above[0] + chi[1] * below[0]
    for (centre, *coef), moments in ((ahead, above), (behind, below)):
        out = out + 2.0 * _cap_value(mid - centre, r, normal, coef, moments)
    return out


def cosine_moments(alpha):
    """``E[cos chi], E[cos^2 chi], E[cos^3 chi]`` of the VSS law, ``cos chi = 2 U^(1/alpha) - 1``."""
    a, b, c = (alpha / (alpha + k) for k in (1.0, 2.0, 3.0))
    return 2.0 * a - 1.0, 4.0 * b - 4.0 * a + 1.0, 8.0 * c - 12.0 * b + 6.0 * a - 1.0


def scattered_mean(mid, step, coef, cosines):
    """``E[p(mid + |step| n)]`` of ONE outgoing particle's cubic ``p`` over the VSS angle about
    ``step`` (= its velocity in the centre-of-mass frame before the collision, scaled to its speed
    after): unlike masses, unlike species, and one side of an exchange or reaction."""
    b0, b1, b2, b3 = coef
    m1, m2, m3 = cosines
    cv = jnp.einsum("...abc,...c->...ab", b3, mid)
    cvv = jnp.einsum("...ab,...b->...a", cv, mid)
    bv = jnp.einsum("...ab,...b->...a", b2, mid)
    grad = b1 + 2.0 * bv + 3.0 * cvv
    h = b2 + 3.0 * cv
    s2 = jnp.sum(step**2, axis=-1)
    shs = jnp.einsum("...a,...ab,...b->...", step, h, step)
    c_s = jnp.einsum("...a,...abc->...bc", step, b3)
    sss = jnp.einsum("...a,...ab,...b->...", step, c_s, step)
    return (b0 + jnp.sum((b1 + bv + cvv) * mid, axis=-1) + m1 * jnp.sum(grad * step, axis=-1)
            + 0.5 * ((3.0 * m2 - 1.0) * shs + (1.0 - m2) * s2 * jnp.trace(h, axis1=-2, axis2=-1))
            + 0.5 * ((5.0 * m3 - 3.0 * m1) * sss
                     + 3.0 * (m1 - m3) * s2 * jnp.trace(c_s, axis1=-2, axis2=-1)))  # fmt: skip
