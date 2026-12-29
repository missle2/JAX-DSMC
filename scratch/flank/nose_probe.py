"""Linear decomposition of the full-window position correction."""

import sys, json
from pathlib import Path
import numpy as np
from return_transport import Transport, mirror_average
from return_window import evaluate
from return_gate import stats, target


def variants(gate, fold, kind):
    b = mirror_average(np.load(f"/tmp/return_beta_{gate}_{fold}.npy"))
    if kind == "radial":
        radial = np.arange(308) // 7 % 4
        for k in [3, 2, -1]:
            z = b.copy()
            z[:, :, 0] = 0
            z[:, radial != k if k >= 0 else radial >= 2, 1] = 0
            yield z
    else:
        raise ValueError(kind)


def run(gate, kind, stride):
    paths = sorted(Path("/mnt/c/fitlab_incoming").glob(gate + "_s*.npz"))
    m = json.loads(paths[0].with_suffix(".json").read_text())
    thermal = np.sqrt(1.380649e-23 * m["config"]["t_wall"] / 6.63e-26)
    out = []
    for seed, path in enumerate(paths):
        models = [Transport(z, m["dt"], thermal) for z in variants(gate, seed % 2, kind)]

        def predict(x, v, last):
            return np.column_stack([model(x, v, last)[:, 2] for model in models])

        s, g, y = evaluate(path, stride, seed, predict)
        np.savez(f"/tmp/nose_{kind}_{gate}_{stride}_{seed}.npz", steps=s, slope=g, values=y)
        delta = g.sum(0)[:, 1:] - g.sum(0)[:, :1]
        print(seed, delta.round(5), flush=True)
        out.append(delta)
    a, e = stats(out)
    print("mean", a, "se", e)
    for h, gap, err in target(gate):
        print(h, ((gap[:, None] + a) / err[:, None]).round(2))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]))
