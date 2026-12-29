"""Refit collision source without the 0.05-cell radial layer. Keep the exit fixed."""

import sys, json
from pathlib import Path
import numpy as np
from return_transport import Transport, mirror_average
from return_markov import train
from return_window import evaluate


def run(gate, stride, offset=False):
    paths = sorted(Path("/mnt/c/fitlab_incoming").glob(gate + "_s*.npz"))
    m = json.loads(paths[0].with_suffix(".json").read_text())
    thermal = np.sqrt(1.380649e-23 * m["config"]["t_wall"] / 6.63e-26)
    for fold in [0, 1]:
        cache = Path(f"/tmp/nose_beta_{gate}_{fold}.npy")
        beta = (
            np.load(cache)
            if offset
            else train(paths[1 - fold :: 2], thermal, source_features=np.arange(308) // 7 % 4 != 3)
        )
        if not offset:
            np.save(cache, beta)
        prefix = "noseoffset" if offset else "noserefit"
        model = Transport(mirror_average(beta), m["dt"], thermal, cell_width=m["scale"][0])
        for seed in range(fold, len(paths), 2):
            s, g, y = evaluate(paths[seed], stride, seed + (stride // 2 if offset else 0), model)
            np.savez(
                f"/tmp/{prefix}0.4_0.58_{gate}_{stride}_{seed}.npz", steps=s, slope=g, values=y
            )
            print(gate, seed, (g.sum(0)[:, 1:] - g.sum(0)[:, :1]).round(5), flush=True)


if __name__ == "__main__":
    for gate in [g for g in sys.argv[1:] if g != "--offset"]:
        run(gate, 25 if gate == "c10_hot_m2" else 75, "--offset" in sys.argv)
