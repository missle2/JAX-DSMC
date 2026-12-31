"""Independence of a remembered field from the outcome it is compared with (chem_adjoint.tex eq:own).

n scarce particles share a cell.  One of them collides at step 0, v -> v'; the derivative with
respect to a parameter of the scattering law is E[S (lambda(v') - ghost)], S the score of the
outcome.  The ghost is the mean of the values of the last ``steps`` steps (all of them later in
time), so it holds the particle's own values after the event.  Each of them repeats a part of the
outcome: the estimator keeps only the share

    1 - (1 / (n T)) sum_m (stay * (1 - p / 2))^m,     m = 0 .. T - 1

(the degree-2 value relaxes by 1 - p / 2 per step, p the collision probability; ``stay``: the
probability to remain in the cell).  Closed cell, slow collisions: 1 - 1/n, however long the
memory; flow through the cell: 1 - residence / (n T).
"""

import numpy as np


def kept_share(n, steps, stay, p, samples, rng):
    """``(share of the derivative kept, s.e.)`` by simulation; without own nodes it is 1."""
    v, w = rng.normal(size=(2, samples))
    th = 2 * np.pi * rng.random(samples)
    out = v * np.cos(th) - w * np.sin(th)
    weight = np.cos(2 * th) * (v * v - 1) / 0.5  # score, times a function of v that sees it
    own, u, here = np.zeros(samples), out.copy(), np.ones(samples, bool)
    for _ in range(steps):
        own += np.where(here, u * u - 1, rng.normal(size=samples) ** 2 - 1)
        hit = rng.random(samples) < p
        th = 2 * np.pi * rng.random(samples)
        u = np.where(hit, u * np.cos(th) - rng.normal(size=samples) * np.sin(th), u)
        here &= rng.random(samples) < stay
    others = rng.normal(size=samples) * np.sqrt(2.0 * (n - 1))  # their mean values, independent
    ghost = (own / steps + others) / n
    e = weight * (out * out - 1 - ghost)
    return e.mean(), e.std() / np.sqrt(samples)


def main():
    rng = np.random.default_rng(3)
    print("  n   T  stay    p   kept (s.e.)      formula")
    for n, steps, stay, p in ((2, 1, 1.0, 0.05), (2, 20, 1.0, 0.05), (2, 20, 0.7, 0.05),
                              (5, 1, 0.7, 0.05), (5, 20, 0.7, 0.05), (2, 100, 1.0, 0.0)):  # fmt: skip
        got, se = kept_share(n, steps, stay, p, 1_000_000, rng)
        want = 1 - np.sum((stay * (1 - p / 2)) ** np.arange(steps)) / (n * steps)
        print(f"{n:3d} {steps:3d}  {stay:.1f}  {p:.2f}   {got:.4f} ({se:.4f})  {want:.4f}")


if __name__ == "__main__":
    main()
