"""Discrete partner recurrence and an independent finite-difference check.

Each collision row is an unordered incoming pair with one possible outgoing
pair. Rates include the time step and angular weights. The state index covers
both position and velocity. Streaming rows map a post-collision state to
a distribution over states at the next collision.
"""

from itertools import permutations
import numpy as np
from scipy.sparse import csr_matrix


def pair_source(value, population, pairs, rate, *, partners=True):
    i, j, a, b = pairs.T
    tagged = value[a] - value[i]
    other = value[b] - value[j]
    out = np.zeros_like(value)
    np.add.at(out, i, rate * population[j] * (tagged + other if partners else tagged))
    np.add.at(out, j, rate * population[i] * (other + tagged if partners else other))
    return out


def backward(history, stream, reward, pairs, rate, *, partners=True):
    """Return pre-collision values and collision increments at every move."""
    values = np.zeros((len(history) + 1, history.shape[1]))
    sources = np.zeros_like(history)
    for s in reversed(range(len(history))):
        flight = reward[s] + stream @ values[s + 1]
        sources[s] = pair_source(flight, history[s], pairs, rate, partners=partners)
        values[s] = flight + sources[s]
    return values, sources


def slab(width=12, steps=300):
    # Fixed speed with opposite velocities colliding into a new opposite pair.
    # Diffuse reflection samples the outgoing half-range with cosine weights.
    v = np.array([[1, 2], [1, -2], [2, 1], [2, -1]])
    v = np.vstack((v, -v))
    stream = np.zeros((8 * width, 8 * width))
    drag = np.zeros(8 * width)
    pairs = []
    for x in range(width):
        for i, j in permutations(range(4), 2):
            pairs.append(8 * x + np.array([i, i + 4, j, j + 4]))
        for k, (u, _) in enumerate(v):
            row = 8 * x + k
            if 0 <= x + u < width:
                stream[row, 8 * (x + u) + k] = 1
            else:
                wall = 0 if u < 0 else width - 1
                p = np.maximum(-np.sign(u) * v[:, 0], 0)
                stream[row, 8 * wall : 8 * wall + 8] = p / p.sum()
                if wall == 0:
                    drag[row] = u - p @ v[:, 0] / p.sum()
    reward = np.zeros((steps, len(stream)))
    reward[steps // 3 :] = drag
    return csr_matrix(stream), reward, np.asarray(pairs), np.tile(v, (width, 1))


def forward(f, stream, reward, pairs, rate):
    i, j, a, b = pairs.T
    history = np.empty_like(reward)
    objective = 0.0
    for s, r in enumerate(reward):
        history[s] = f
        flux = rate * f[i] * f[j]
        g = f.copy()
        for index, amount in [(i, -flux), (j, -flux), (a, flux), (b, flux)]:
            np.add.at(g, index, amount)
        assert g.min() >= 0
        objective += r @ g
        f = stream.T @ g
    return objective, history


def check():
    stream, reward, pairs, v = slab()
    rng = np.random.default_rng(91)
    f = rng.uniform(0.05, 0.2, len(v))
    rate = 0.08
    for q in [np.ones(len(v)), *v.T, (v * v).sum(1)]:
        assert not pair_source(q.astype(float), f, pairs, rate).any()
    assert np.linalg.norm(pair_source(v[:, 0].astype(float), f, pairs, rate, partners=False)) > 0
    args = (stream, reward, pairs, rate)
    _, history = forward(f, *args)
    value, source = backward(history, *args)
    swapped = backward(history, stream, reward, pairs[:, [1, 0, 3, 2]], rate)[0]
    np.testing.assert_allclose(swapped, value, atol=1e-12)
    # Unroll the measured-source representation independently of pair evaluation.
    y = np.zeros_like(f)
    for s in reversed(range(len(history))):
        y = stream @ y + source[s] + reward[s]
    np.testing.assert_allclose(y, value[0], atol=1e-12)
    tagged = backward(history, *args, partners=False)[0]
    directions = rng.normal(size=(6, len(f)))
    directions -= directions.mean(1, keepdims=True)
    eps = 1e-5
    fd = np.array(
        [
            (forward(f + eps * d, *args)[0] - forward(f - eps * d, *args)[0]) / (2 * eps)
            for d in directions
        ]
    )
    errors = [np.linalg.norm(directions @ z[0] - fd) / np.linalg.norm(fd) for z in (value, tagged)]
    print("relative directional error (full, tagged)", errors)
    assert errors[0] < 1e-6 and errors[1] > 0.01


if __name__ == "__main__":
    check()
