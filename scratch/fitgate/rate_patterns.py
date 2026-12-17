"""Rate directions for the two geometry-volume adjoints on the nominal disk."""

import numpy as np


def directions(r):
    """r = dV/dp / V. Sum disjoint rate derivatives to recover the full volume term.

    With V(h) = V / (1 + h*w), the NTC rate is exactly linear in h.
    The slivers need a smaller step. Never clamp or silently drop those cells.
    """
    r = np.asarray(r, dtype=float)
    if not np.isfinite(r).all():
        raise ValueError("non-finite relative volume derivative")
    small = np.abs(r) > 12.0
    return {"bulk": np.where(small, 0.0, -r), "sliver": np.where(small, -r, 0.0)}


def multiplier(w, h):
    change = np.asarray(w) * h
    if not np.all(np.abs(change) <= 0.7):
        raise ValueError("rate perturbation exceeds 70%, reduce the step")
    return 1.0 + change


def weighted_fd(evaluate, patterns):
    """Two resolutions. The row key records the bulk step, slivers use h/5."""
    total, parts = {}, {}
    for control, r in patterns.items():
        for h in (0.025, 0.05):
            key = f"{control}_volume_{h}"
            pieces = {}
            for group, w in directions(r).items():
                step = h if group == "bulk" else h / 5
                plus, minus = (evaluate(multiplier(w, sign * step)) for sign in (1, -1))
                pieces[group] = dict(
                    h=step, plus=plus, minus=minus, derivative=(plus - minus) / (2 * step)
                )
            total[key] = sum(piece["derivative"] for piece in pieces.values())
            parts[key] = pieces
    return total, parts
