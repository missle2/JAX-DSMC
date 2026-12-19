"""Recover matched signed shape FDs and compare complete gradients with order replays."""

from pathlib import Path
import numpy as np
from reference_report import totals
from wallnext_checks import adj, fit, load, root, dirs
from wallfocus_report import NAMES
from wallscale_report import bootstrap, bound

CASES = {
    "dense": ("c10_diff_M3_kn02", 64),
    "hot": ("c10_hot_m2", 64),
    "fast": ("c25_diff_m2", 32),
    "rare": ("c10_diff_kn2", 64),
    "slow": ("c10_diff_M032", 128),
}


def signed(j, pair, h):
    p, m = pair
    return np.array([(p - m) / (2 * h), (p - j) / h, (j - m) / h])


def recover(name):
    g, n = CASES[name]
    data = load("matched", f"reffd_{g}_shape_s*.jsonl", n)
    found = {}
    for path in Path("examples/mesh/cluster/logs").glob(f"wallnextfd_fd_diff_{name}_s*.out"):
        seed = None
        for line in path.read_text().splitlines():
            if line.startswith("Matched restart "):
                seed = int(line.split()[2])
                np.testing.assert_allclose(
                    float(line.split()[3]), data[seed]["objective"], rtol=1e-11, atol=0
                )
            elif line.startswith(("radius ", "mode2 ")):
                c, h, p, m = line.split()
                row = data[seed]
                v = signed(row["objective"], (float(p), float(m)), float(h))
                np.testing.assert_allclose(v[0], row["fd"][f"{c}_{h}"], rtol=1e-11, atol=0)
                found[seed, c, float(h)] = v
    return np.array([[[found[i, c, h] for h in (0.1, 0.05)] for c in dirs] for i in range(n)])


FULL = (*dirs, "mode2s", "bump_nose", "bump_side")


def replay(g):
    base = adj(g, n=16 if g == "c25_spec_m2" else 8)
    raw = np.array([[totals(r, c)[fit] for c in FULL] for r in base])
    tag = g + "_slopes_transfer_order"
    path = root / "focus" / "matched_plane" / tag
    if not path.exists():
        return {"raw": raw}
    probe = load("focus/matched_plane", f"reference_{tag}_mapped_flight_s*.jsonl", 8)
    a = []
    for i, r in enumerate(probe):
        np.testing.assert_allclose([totals(r, c)[fit] for c in FULL], raw[i], rtol=1e-5, atol=1e-8)
        with np.load(path / f"s{i}.npz") as z:
            n = z["n"]
            part = z["part"]
            x, t = n[:, 0], n[:, 1]
            y = np.stack(
                [np.ones(len(n)), x * x - t * t, 2 * x * t, np.maximum(-x, 0) ** 4, t**4]
            ) @ (part[:, 1] - part[:, 0])
            np.testing.assert_allclose(y[:3, 0], z["truth"][:3], atol=1e-6)
            a.append(raw[i, :, None] + y - y[:, :1])
    return {name: np.array(a)[:, :, NAMES.index(name)] for name in ("raw", "direct1", "kinetic2")}


def stat(x):
    return f"{x.mean():+.6g}±{x.std(ddof=1) / len(x) ** 0.5:.3g}"


def spread(adj_values, fd_values, ids, reps=5000, adj_ids=None):
    """Uniform bound on all pairwise differences within controls, in derivative units.

    The array axes are seed, direction, width, stencil. Use all controls
    jointly but never subtract different controls. Seed IDs are relative to
    the gate default. Preserve shared keys across widths, signs and solvers.
    """
    a = (
        dict(enumerate(adj_values))
        if adj_ids is None
        else dict(zip(adj_ids, adj_values, strict=True))
    )
    f = dict(zip(ids, fd_values, strict=True))
    if len(f) != len(ids):
        raise ValueError("duplicate seed")
    # Estimate in bounded chunks for large FD ensembles. Resample each
    # direction with the same keys to maintain cross-direction dependence.
    contrasts = []
    i, j = np.triu_indices(7, 1)
    for d in range(fd_values.shape[1]):
        aa, ff = bootstrap([{k: v[d] for k, v in group.items()} for group in (a, f)], reps)
        v = np.column_stack([aa.mean(1), ff.mean(1).reshape(reps + 1, 6)])
        contrasts.append(v[:, i] - v[:, j])
    return bound(np.column_stack(contrasts))


if __name__ == "__main__":
    for name, (g, n) in CASES.items():
        f = recover(name)
        a = replay(g)
        print(g, n)
        for k, v in a.items():
            print(k, "max spread and bootstrap upper", spread(v[:, :2], f, range(n)))
        for i, c in enumerate(dirs):
            print(c, *[(k, stat(x[:, i])) for k, x in a.items()])
            for j, h in enumerate((0.1, 0.05)):
                mid, p, m = f[:, i, j].T
                print(h, "central forward backward split", *[stat(v) for v in (mid, p, m, p - m)])
            print("fine minus coarse C,F,B", *[stat(v) for v in (f[:, i, 1] - f[:, i, 0]).T])
            split = f[:, i, :, 1] - f[:, i, :, 2]
            print("split fine minus half coarse", stat(split[:, 1] - 0.5 * split[:, 0]))
        for c, x in zip(FULL[2:], zip(*(v.T[2:] for v in a.values())), strict=True):
            print(c, "adjoint only", [(k, stat(t)) for k, t in zip(a, x, strict=True)])
