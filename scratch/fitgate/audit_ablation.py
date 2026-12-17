"""Optional hitsel ablations. Use one mode per process. Keep historical outputs separate."""

import sys


def edge_map(original, cfg, rec, grid, sided, tally_cot, steps, first, dt, wall, mass, dim):
    """Restore virtual timing for whole-step, nonoverlapping drag bands."""
    import jax.numpy as jnp

    hit = original(cfg, rec, grid, sided, tally_cot, steps, first, dt, wall, mass, dim)
    width = cfg["timing_band"]
    if int(width) != width or width < 1 or width > cfg["window"]:
        raise ValueError("requires whole-step nonoverlapping bands")
    k = steps + 1
    last = steps[-1]
    start = (first - width <= k) & (k < first)
    end = (last - width < k) & (k <= last)
    t = (start.astype(float) - end.astype(float)) / (dt * width)
    return hit._replace(cot=hit.cot.at[:, :, 1].set(t[:, None] * tally_cot.momentum[2 * dim]))


def main():
    import functools

    mode = sys.argv.pop(1)
    if mode == "fine":
        import shift_fd as fd

        fd.ROUTES["auditfine"] = tuple(
            (f"sel_{b}", h)
            for b in ("0_obl", "0_nrm", "1_nrm", "2_obl", "all")
            for h in (0.1, 0.05, 0.025)
        )
        sys.argv.extend(["--route", "auditfine"])
        return fd.main()
    import hitbins_adj as adj

    gate = sys.argv[sys.argv.index("--gate") + 1]
    overrides, parameter, fd_steps = adj.V.NEW_GATES[gate]
    if mode == "edges" and overrides.get("hit_map"):
        adj.EM._hit_map = functools.partial(edge_map, adj.EM._hit_map)
    elif mode == "mixed":
        # Only change the shape fit. Keep the shared order term and collision field fixed.
        added = []
        for name in adj.NAMES[1:]:
            spec = list(adj.shape.VARIANTS[name])
            spec[4] = spec[4].replace("cubicv", "cubic")
            added.append(name + "_mixed")
            adj.shape.VARIANTS[added[-1]] = tuple(spec)
        adj.NAMES = (adj.NAMES[0], *added)
    else:
        raise ValueError("use edges with a hit-map gate, mixed with a wall-order gate, or fine")
    alias = gate + "_audit" + mode
    adj.V.NEW_GATES[alias] = (overrides, parameter, fd_steps)
    sys.argv[sys.argv.index("--gate") + 1] = alias
    adj.main()


if __name__ == "__main__":
    main()
