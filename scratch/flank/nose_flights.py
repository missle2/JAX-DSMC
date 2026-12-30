"""Compare observed source changes on uninterrupted nose flights with radial fits."""

from pathlib import Path
import sys, json
import numpy as np
from return_transport import mirror_average
from return_markov import design
from return_gate import stats


def check(path, gate, seed, *, specular=False):
    m = json.loads(path.with_suffix(".json").read_text())
    dt = m["dt"]
    width = m["scale"][0]
    thermal = np.sqrt(1.380649e-23 * m["config"]["t_wall"] / 6.63e-26)
    if specular:
        thermal = m["scale"][2]
    with np.load(path) as z:
        t, x, v, c, k, n, vi = (
            z["hit_" + q] for q in ["step", "x", "v", "coll", "slot", "normal", "v_pre"]
        )
        st, sx, sv, sc, sk = (z["node_" + q] for q in ["step", "x", "v", "coll", "slot"])
    scale = m["objective"] / (vi[t >= 100, 0] - v[t >= 100, 0]).sum()
    if specular:
        coeff = np.load(f"/tmp/spec_models_{gate}_{seed % 2}.npy")
    else:
        coeff = [np.load(f"/tmp/{name}_beta_{gate}_{seed % 2}.npy") for name in ("return", "nose")]
    models = np.stack([mirror_average(b)[:, :, 1] for b in coeff], -1)

    def source(i, p):
        out = np.empty((len(i), 2))
        for b in range(30):
            j = np.flatnonzero(t[i] // 10 == b)
            if len(j):
                out[j] = design(p[j], v[i[j]], thermal, width) @ models[b]
        return out

    ids = np.full(max(k.max(), sk.max()) + 1, -1)
    data = []
    for lag in (1, 4, 8):
        rows = []
        for s in range(100, 290 - lag):
            h = np.flatnonzero((t == s) & (n[:, 0] < -0.85))
            lo, hi = np.searchsorted(st, [s + lag, s + lag + 1])
            ids.fill(-1)
            ids[sk[lo:hi]] = np.arange(lo, hi)
            i = ids[k[h]]
            ok = (
                (i >= 0)
                & (abs(sv[i] - v[h]).max(1) < 1e-9)
                & (abs(sx[i] - x[h] - lag * dt * v[h, :2]).max(1) < 1e-8)
            )
            rows.append(np.column_stack([h[ok], i[ok]]))
        h, i = np.vstack(rows).T
        same = (np.floor(x[h] / width) == np.floor(sx[i] / width)).all(1)
        a = source(h, x[h])
        b = source(h, sx[i])
        values = np.column_stack([c[h], a, sc[i] - c[h], b - a]) / scale
        for mask in [same, ~same]:
            data.append(
                np.r_[mask.sum(), values[mask].mean(0) if mask.any() else np.full(6, np.nan)]
            )
    return np.array(data)


if __name__ == "__main__":
    for gate in sys.argv[1:]:
        data = [
            check(path, gate, j)
            for j, path in enumerate(sorted(Path("/mnt/c/fitlab_incoming").glob(gate + "_s*.npz")))
        ]
        print(
            gate, "count, C hit (observed, original, smooth), change (observed, original, smooth)"
        )
        np.save(f"/tmp/nose_flights_{gate}.npy", data)
        for a in stats(data):
            print(a.round(4), flush=True)
