"""Fixed wall-impulse reference on actual physical disk histories."""

import sys, os
from pathlib import Path
import numpy as np
from return_window import evaluate
from return_gate import stats


def run(gate, stride):
    folder = "scratch/fitlab/cache_slim" if "spec" in gate else "/mnt/c/fitlab_incoming"
    paths = sorted(Path(folder).glob(gate + "_s*.npz"))
    assert paths
    sectors = int(os.getenv("RETURN_SECTORS", 32))
    prefix = "returnlaw" if sectors == 32 else f"returnlaw{sectors}"
    data = []
    for i, p in enumerate(paths):
        dest = Path(f"/tmp/{prefix}_{gate}_{stride}_{i}.npz")
        if not dest.exists():
            steps, g, y = evaluate(p, stride, i, fine=2, sectors=sectors)
            np.savez(dest, steps=steps, slope=g, values=y)
        with np.load(dest) as z:
            a = z["slope"].sum(0)
        data.append(a[:, 1:] - a[:, :1])
        print(gate, i, data[-1][:, 2].round(4), flush=True)
    print(gate, stats(data), flush=True)


if __name__ == "__main__":
    for g in sys.argv[2:]:
        run(g, int(sys.argv[1]))
