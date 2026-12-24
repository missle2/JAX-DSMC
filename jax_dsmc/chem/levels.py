"""O(1) discrete vibrational level sampling: p_n ~ (1 - n / x)^a, n = 0 .. floor(x), a > 0.

``x = E / (k theta)``, ``a`` the Larsen-Borgnakke exponent.  :func:`level_invert` draws a level
from a closed-form sum: the level that summing the whole table would give for the same uniform
(``energy.level_log_probabilities``, kept as the test reference), with no highest level.
:func:`log_p_level` is its differentiable log probability.  The sum's relative error is below
6e-11 for ``a <= 7`` and 1e-6 up to 12.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

J_DIRECT = 6  # terms summed directly before the Euler-Maclaurin tail


# --- the sum S(x) = sum_{m=0}^{floor x} (x - m)^a ---------------------------


def _pow(t, a):
    """``t^a`` with 0 (and zero derivative) at ``t <= 0``."""
    ok = t > 0.0
    return jnp.where(ok, jnp.exp(a * jnp.log(jnp.where(ok, t, 1.0))), 0.0)


def power_sum(x, a, j_direct=J_DIRECT):
    """``sum_{m=0}^{floor x} (x - m)^a`` for ``x >= 0``, ``a > 0``; 0 for ``x <= 0``.

    With ``f = x - floor x``: the terms ``(f + j)^a``, ``j < j_direct``, one by one, the rest by
    Euler-Maclaurin from ``t0 = f + j_direct`` to ``t1 = x``."""
    whole = jnp.floor(x)
    f = x - whole
    j = jnp.arange(j_direct, dtype=jnp.float64)
    head = _pow(f[..., None] + j, a[..., None])
    head = jnp.sum(jnp.where(j <= whole[..., None], head, 0.0), axis=-1)
    long = whole >= j_direct
    t1 = jnp.where(long, x, j_direct + 1.0)
    t0 = jnp.where(long, f + j_direct, j_direct + 1.0)
    l0, l1 = jnp.log(t0), jnp.log(t1)
    p0, p1 = jnp.exp(a * l0), jnp.exp(a * l1)
    r0, r1 = 1.0 / t0, 1.0 / t1
    s0, s1 = r0 * r0, r1 * r1
    d1 = p1 * r1 - p0 * r0
    d3 = p1 * r1 * s1 - p0 * r0 * s0
    d5 = p1 * r1 * s1 * s1 - p0 * r0 * s0 * s0
    c1 = a
    c3 = c1 * (a - 1.0) * (a - 2.0)
    c5 = c3 * (a - 3.0) * (a - 4.0)
    tail = (p1 * t1 - p0 * t0) / (a + 1.0) + 0.5 * (p0 + p1)
    tail = tail + c1 * d1 / 12.0 - c3 * d3 / 720.0 + c5 * d5 / 30240.0
    return head + jnp.where(long & (x > 0.0), tail, 0.0)


def log_p_level(n, x, a, j_direct=J_DIRECT):
    """``log p_n``: differentiable in ``x`` and ``a``.  ``x <= 0``: the ground level, 0."""
    ok = x > 0.0
    xs = jnp.where(ok, x, 1.5)
    nf = n.astype(jnp.float64)
    left = xs - nf
    inside = left > 0.0
    lp = a * jnp.log(jnp.where(inside, left, 1.0)) - jnp.log(power_sum(xs, a, j_direct))
    lp = jnp.where(inside, lp, -jnp.inf)
    return jnp.where(ok, lp, jnp.where(n == 0, 0.0, -jnp.inf))


# --- inverse CDF ------------------------------------------------------------


def level_invert(x, a, u, j_direct=J_DIRECT):
    """``i32``: the smallest ``n`` with ``sum_{m<=n} p_m > u``.

    ``T(k) = sum_{m>=k} (x - m)^a = power_sum(x - k)``.  A continuous guess (``S(y) ~
    (y + 1/2)^(a+1) / (a+1)``) within one level of the answer, then ``T`` once at the guess."""
    x0 = jnp.maximum(x, 0.0)
    total = power_sum(x0, a, j_direct)
    want = (1.0 - u) * total  # n is the largest k with T(k) > want
    half = x0 + 0.5
    guess = half - _pow((1.0 - u), 1.0 / (a + 1.0)) * half
    g = jnp.clip(jnp.floor(guess), 0.0, jnp.floor(x0))
    after = power_sum(x0 - g - 1.0, a, j_direct)  # T(g + 1); 0 when empty
    at = after + _pow(x0 - g, a)  # T(g)
    after2 = after - _pow(x0 - g - 1.0, a)  # T(g + 2)
    up2 = after2 >= want
    up1 = after >= want
    down = at < want
    n = g + jnp.where(up2, 2.0, jnp.where(up1, 1.0, jnp.where(down, -1.0, 0.0)))
    n = jnp.clip(n, 0.0, jnp.floor(x0)).astype(jnp.int32)
    return jnp.where(x > 0.0, n, 0)
