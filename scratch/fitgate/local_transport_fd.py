"""Short-window FD with identical physical times to local_transport."""

import json
from pathlib import Path
from unittest.mock import patch
import sys

import jax
import numpy as np
from local_transport import config, em
import split_fd as fd


def run_grid(gate, factor, count, dest=Path("/tmp/flight_local"), density=8.0, steps=80):
    cfg, nominal, start = config(gate, factor, density, steps)
    cfg["restart_steps"] = 0
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"fd_{gate}_{factor}_{density}_{steps}.jsonl"
    done = (
        {json.loads(s)["seed"] for s in path.read_text().splitlines()} if path.exists() else set()
    )
    print(gate, factor, flush=True)
    for seed in range(count):
        if seed in done:
            continue
        key = jax.random.key(start + seed)
        saved = []
        warm_up = em._warm_up

        def remember(*a, **kw):
            result = warm_up(*a, **kw)
            saved.append(result[0])
            return result

        def unchanged(state, cstate, *_):
            return state, cstate

        def run(control, offset, restart=None):
            carried = fd._pushed if offset else unchanged
            with patch.object(em, "_carried", carried):
                _, _, diag, _, tallies, setup = em.forward(
                    cfg, control, em.nominal(cfg, control) + offset, key, False, restart=restart
                )
            em._check(diag)
            params = setup["params"]
            scale = float(params.fnum[0]) / (cfg["window"] * float(params.dt))
            return em.objective_value(cfg, tallies, setup["static"].D, scale)

        with patch.object(em, "_warm_up", remember):
            objective = run(nominal, 0.0)
        (restart,) = saved
        replay = run(nominal, 0.0, restart)
        np.testing.assert_allclose(replay, objective, rtol=1e-12)
        print("Matched restart", seed, objective, flush=True)
        row = dict(seed=seed, gate=gate, steps=cfg["steps"], objective=objective, fd={})
        row["objective"] = float(objective)
        for c in ["radius", "mode2"]:
            plus, minus = [float(run(c, d, restart)) for d in [0.1, -0.1]]
            row["fd"][c] = (plus - minus) / 0.2
        print(row, flush=True)
        with path.open("a") as stream:
            print(json.dumps(row), file=stream)


if __name__ == "__main__":
    run_grid(sys.argv[1], float(sys.argv[2]), int(sys.argv[3]))
