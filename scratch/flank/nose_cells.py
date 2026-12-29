"""Piecewise constant source with real disk cut-cell means and node support."""

from pathlib import Path
import json
import numpy as np
from return_markov import design
from return_transport import mirror_average
from return_gate import stats


def test(path):
    meta = json.loads(path.with_suffix(".json").read_text())
    dt = meta["dt"]
    thermal = np.sqrt(1.380649e-23 * meta["config"]["t_wall"] / 6.63e-26)
    with np.load(path) as z:
        t, x, v, c = (z["node_" + key] for key in ["step", "x", "v", "coll"])
        ht, hx, hv, n, vi = (z["hit_" + key] for key in ["step", "x", "v", "normal", "v_pre"])
    scale = meta["objective"] / (vi[ht >= 100, 0] - hv[ht >= 100, 0]).sum()
    sel = np.flatnonzero((t >= 100) & (t < 290) & (((x - 5) * v[:, :2]).sum(1) > 0))

    def cell(p):
        return (np.floor(p / 0.5).astype(int) + [20, 0]) @ [20, 1]

    key = cell(x[sel])
    means = np.bincount(key, c[sel] / scale, minlength=1200) / np.maximum(
        1, np.bincount(key, minlength=1200)
    )
    # Remove all within-cell physics. Use a steady source for both positions.
    gram = 0.02 * np.eye(308)
    rhs = np.zeros(308)
    for i in np.array_split(sel, 100):
        f = design(x[i], v[i], thermal)
        gram += f.T @ f
        rhs += f.T @ means[cell(x[i])]
    h = (ht >= 100) & (ht < 289) & (n[:, 0] < -0.85)
    p, u = hx[h], hv[h]
    q = p + dt * u[:, :2]
    same = cell(p) == cell(q)
    d = design(q, u, thermal) - design(p, u, thermal)
    rows = [means[cell(q)] - means[cell(p)]]
    for m in (4, 3):
        ix = np.flatnonzero(np.arange(308) // 7 % 4 < m)
        b = np.zeros(308)
        b[ix] = np.linalg.solve(gram[ix][:, ix], rhs[ix])
        rows.append(d @ mirror_average(b[None, :, None])[0, :, 0])
    assert np.all(rows[0][same] == 0)
    return np.array([np.mean(np.array(rows)[:, mask], axis=1) for mask in (same, ~same)])


if __name__ == "__main__":
    data = [test(p) for p in sorted(Path("/mnt/c/fitlab_incoming").glob("c10_diff_kn10_m2_s*.npz"))]
    print("same, crossed. exact, original, restricted", stats(data))
