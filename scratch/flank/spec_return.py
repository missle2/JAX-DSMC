"""Counterfactual position-only correction on physical specular disk records."""

import sys, json
import numpy as np
from pathlib import Path
from return_markov import train
from return_transport import Transport, mirror_average
from return_window import evaluate
from return_gate import stats

ROOT = Path("scratch/fitlab/cache_slim")


def run(gate, stride):
    paths = sorted(ROOT.glob(gate + "_s*.npz"))
    meta = json.loads(paths[0].with_suffix(".json").read_text())
    assert meta["config"]["acc"] == 0 and len(meta["steps"]) == 300
    thermal = meta["scale"][2]
    data = []
    for fold in range(2):
        cache = Path(f"/tmp/spec_models_{gate}_{fold}.npy")
        if not cache.exists():
            np.save(
                cache,
                train(
                    paths[1 - fold :: 2],
                    thermal,
                    source_features=np.arange(308) // 7 % 4 != 3,
                    return_both=True,
                ),
            )
        both = np.load(cache)
        models = [
            Transport(mirror_average(b), meta["dt"], thermal, cell_width=meta["scale"][0])
            for b in both
        ]

        def query(x, v, last):
            original, smooth = [f(x, v, last) for f in models]
            return np.column_stack([original[:, 2], smooth[:, 2], smooth[:, 1]])

        for seed in range(fold, len(paths), 2):
            p = Path(f"/tmp/spec_return_{gate}_{stride}_{seed}.npz")
            if not p.exists():
                steps, g, y = evaluate(paths[seed], stride, seed, query)
                np.savez(p, steps=steps, slope=g, values=y)
            with np.load(p) as z:
                g = z["slope"].sum(0)
            data.append(g[:, 1:] - g[:, :1])
            print(gate, seed, data[-1][:, :2].T.round(5), flush=True)
    print(gate, stats(data), flush=True)


if __name__ == "__main__":
    for gate in sys.argv[2:]:
        run(gate, int(sys.argv[1]))
