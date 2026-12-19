"""Use a common local wall slope fit to read out both collision responses."""

from functools import partial
import jax
import numpy as np
from m10_tree import BASIS, run, tree

compiled = jax.jit(partial(tree, wall=True), static_argnames=("basis",))


def report(a):
    means = a.mean(1)
    delta = means[:, 2] - means[:, 1]
    print("flight direct fit mapped-error post-error analytic-loss delta")
    x = np.column_stack([means, delta])
    print(x.mean(0), x.std(0, ddof=1) / len(x) ** 0.5, flush=True)


if __name__ == "__main__":
    for d in [0, 40, 100]:
        a = []
        for seed in range(8):
            a.append(run(seed, 512, 8, 8, 12, BASIS, d, operator=compiled))
            np.save(f"/tmp/walltree{d}", np.array(a))
        print("delay", d)
        report(np.array(a))
