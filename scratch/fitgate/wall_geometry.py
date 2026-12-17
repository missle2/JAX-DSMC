"""Compare stored level-set radius JVPs on actual body events to the smooth disk."""

import json
from pathlib import Path

import numpy as np


def geometry(path):
    meta = json.loads(path.with_suffix(".json").read_text())
    i = meta["controls"].index("radius")
    with np.load(path) as z:
        x = z["hit_x"] - 5
        n = z["hit_normal"][:, :2]
        vi = z["hit_v_pre"][:, :2]
        vo = z["hit_v"][:, :2]
        dx, dv = z["hit_dx"][i], z["hit_dv"][i, :, :2]
        gx = z["hit_gx"][meta["variants"].index("cell_along_pool_plane")]
    vn = (vi * n).sum(1)
    assert np.all(vn < 0)
    # Differentiate the crossing at fixed incoming ray. Diffuse continuation
    # uses the frozen draw. Dependence of its law is a separate score.
    dn = (vi / vn[:, None] - n) / 3
    turn = -2 * ((vi * dn).sum(1)[:, None] * n + vn[:, None] * dn)
    if meta["config"]["acc"] == 1:
        turn = np.zeros_like(vi)
    else:
        assert meta["config"]["acc"] == 0
    remaining = ((x - 3 * n) * vo).sum(1) / (vo * vo).sum(1)
    shift = (vi - vo) / vn[:, None]
    exact = shift + remaining[:, None] * turn
    clip = np.minimum(1.0, -vn / (meta["config"]["grazing"] * np.linalg.norm(vi, axis=1)))[:, None]
    end = x / np.linalg.norm(x, axis=1)[:, None]

    def rms(a):
        return np.sqrt((a * a).sum() / len(a))

    return np.array(
        [
            len(x),
            rms(dx - exact) / rms(dx),
            rms(dv - turn) / max(1.0, rms(dv)),
            (gx * dx).sum(),
            (gx * (dx - exact)).sum(),
            (gx * (2 * end - shift)).sum(),
            (clip < 1).mean(),
            rms(dx - clip * exact) / rms(dx),
            rms(dv - clip * turn) / max(1.0, rms(dv)),
            (gx * (dx - clip * exact)).sum(),
        ]
    )


if __name__ == "__main__":
    for gate in ("c10_spec", "c10_diff_m2"):
        paths = sorted(Path("scratch/fitlab/cache_slim").glob(gate + "_s*.npz"))
        a = np.stack([geometry(path) for path in paths])
        print(gate, len(a), "seeds", a[:, 0].sum(), "hits")
        print(
            "relative RMS dx, dv, production px, dx discrepancy priced, replacing shift by 2 n_end, clipped fraction, guarded dx, dv, guarded priced"
        )
        print(*(f"{x.mean():+.6g} ± {x.std(ddof=1) / np.sqrt(len(x)):.3g}" for x in a[:, 1:].T))
