"""Spatial contrasts of signed FD residuals and signed switch interactions."""

import numpy as np
from scipy.stats import chi2
from nose_strip import strip
from signed_audit import data, H, FULL, model, root, rows, se
from wallnext_checks import fit

# Nose, rear, shoulders, side, odd. First four sum to radius.
B = np.array(
    [[0, 0, 0, 1, 0], [0, 1, 0, -1, 1], [1, -1, 0, 0, -2], [0, 0, 0, 0, 1], [0, 0, 1, 0, 0]]
)
POINT = np.array([1, 1, 0, 1, 0])


def compare(a, f):
    n, m = len(a), len(f)
    v = np.cov((a / n - f[:n] / m).T) * n
    if m > n:
        v += np.cov(f[n:].T) * (m - n) / m**2
    return a.mean(0) - f.mean(0), v


def project(d, v, x):
    w = np.linalg.solve(v, x)
    beta = d @ w / (x @ w)
    r = d - beta * x
    return beta, 1 / np.sqrt(x @ w), chi2.sf(r @ np.linalg.solve(v, r), len(d) - 1)


def spatial(g):
    a, f = data(g)
    rec = sorted(
        rows(
            root / "signed_adj" / "matched_plane",
            f"reference_{g}_slopes_*_mapped_flight_s*.jsonl",
            False,
        ),
        key=lambda r: r["seed"],
    )

    def terms(r, c):
        t = r["controls"][c]
        z = t["terms"][fit]
        guard = z["order_alt"] + r["order_summary"]["shifts"]["direct1"][c]
        return [
            z[k]
            for k in ["pathwise_x", "pathwise_v", "pathwise_tally", "score", "timing", "silhouette"]
        ] + [
            guard,
            t["volume"],
            t["terms"][fit + "_wall"]["pathwise_x"] - z["pathwise_x"],
            z["order"] - guard,
        ]

    v = np.array([[terms(r, c) for c in FULL] for r in rec])
    np.testing.assert_allclose(v[:, :, :8].sum(2), a, atol=1e-10)
    for name, x in zip(
        "x v tally score timing silhouette guard volume dx dorder".split(), v.mean(0).T
    ):
        print(name, B @ x)
    c = f[:, :, :, 0]
    for h, y in zip([*H, "quad", "linear"], [*c.transpose(2, 0, 1), model(c, 2), model(c, 1)]):
        d, V = compare(a, y)
        print(
            h,
            "gap",
            B @ d,
            "SE",
            np.sqrt(np.diag(B @ V @ B.T)),
            "point amp,se,p",
            np.array(project(d, V, POINT)),
        )
        if h in (0.05, "quad"):
            for alpha in [0, 0.5, 1]:
                b, W = compare(a + alpha * v[:, :, 8], y)
                print(
                    alpha,
                    "joint p",
                    round(chi2.sf(b @ np.linalg.solve(W, b), 5), 4),
                    "z",
                    b / np.sqrt(W.diagonal()),
                )


def switches():
    rec = list(rows(root / "focus", "focus_c10_spec_M032_factorial_s*.jsonl", False))
    assert len(set(r["seed"] for r in rec)) == len(rec) == 128

    def effect(h):
        return np.array(
            [
                [(r["values"][f"{c}_{h}"] - r["objective"]) / h for c in ("early", "late", "both")]
                for r in rec
            ]
        )

    central = []
    for h in H[1:]:
        p, m = [effect(s) @ [-1, -1, 1] for s in (h, -h)]
        c = (p + m) / 2
        central.append(c)
        y = np.stack([p, m, c, (p - m) / 2], axis=1) * 1e6
        print(h, "forward backward central even", y.mean(0), se(y))
    z = np.stack(central, 1) * 1e6
    for power in [0, 1, 2]:
        print(
            "interaction power",
            power,
            np.array(project(z.mean(0), np.cov(z.T) / len(z), (H[1:] / 0.05) ** power)),
        )


def archive(g):
    records = []
    for path in sorted(
        (root / "focus" / "matched_plane" / (g + "_slopes_transfer_order")).glob("s*.npz")
    ):
        with np.load(path) as z:
            x, y = z["x"].T
            nx = z["n"][:, 0]
            a = z["part"]
            s = z["support"]
            k = z["gain"]
            tip = (x < 2.5) & (abs(y - 5) < 0.5)
            bump = np.maximum(-nx, 0) ** 4

            def group(mask):
                p = a[mask]
                return [
                    mask.mean(),
                    *np.median(s[mask], axis=0),
                    *(k[mask] > 1).mean(0),
                    *np.sum(bump[mask, None] * p[:, :, 7], axis=0),
                    *np.sum(bump[mask, None] * (p[:, :, 12] - p[:, :, 7]), axis=0),
                ]

            records.append([group(tip), group((nx < 0) & ~tip)])
    assert len(records) == 8
    print(g, "tip / rest", np.mean(records, axis=0), "SE", se(np.array(records)))


def toy(mach, tw, offset=0):
    """Unit jump at x=2. Integrate uniform residual time exactly for each ray."""
    from examples import ensemble_mesh as em

    u = em.stream_speed(dict(mach=mach))
    sigma = np.sqrt(em.K_BOLTZ * tw / em.sd.BY_SYMBOL["Ar"].mass)
    dt = 2.5e-4 / mach
    rng = np.random.default_rng(9)
    # Uniform parallel incident beam over the first half metre above/below the tip.
    y = rng.uniform(-0.5, 0.5, 500000)
    ny = y / 3
    nx = -np.sqrt(1 - ny**2)
    d = 3 * (1 + nx) + offset
    bn = sigma * rng.rayleigh(size=len(y))
    bx = bn * nx - sigma * rng.normal(size=len(y)) * ny
    # Hold the reflected ray fixed. Normal displacement at fixed incident y.
    speed = (bx - u) / (-nx * u)
    flight = -dt * bx

    def p(s):
        return np.clip((d + s * speed) / flight, 0, 1)

    def crossing(s):
        return np.where(flight > 0, 1 - p(s), p(s))

    active = (d > 0) & (d < flight)
    derivative = np.where(active, -speed / flight, 0)
    basis = np.stack([np.ones_like(y), 1 - 2 * ny**2, 2 * nx * ny, nx**4, ny**4])
    slopes = basis @ derivative / len(y)
    fd = (crossing(1e-6) - crossing(-1e-6)).mean() / 2e-6
    print(
        mach,
        tw,
        offset,
        "mean flight, ratio, crossing, FD, slopes, pattern",
        dt * bn.mean(),
        bn.mean() / u,
        crossing(0).mean(),
        fd,
        slopes,
        slopes / slopes[0] if slopes[0] else None,
    )


def archived_flight(g):
    from diffuse_order_replay import ROOT
    import json

    values = []
    for path in sorted(ROOT.glob(g + "_h600_s*.npz")):
        dt = json.loads(path.with_suffix(".json").read_text())["config"]["dt"]
        with np.load(path) as z:
            n = z["hit_normal"][:, :2]
            x = z["hit_x"]
            v = z["hit_v"][:, :2]
            d = z["hit_dx"][0]
            c = z["hit_coll"]
        q = 5 + 3 * n
        phase = ((x - q) * v).sum(1) / (v * v).sum(1) / dt
        assert phase.min() > -0.001 and phase.max() < 1.001
        pos = -(d * v).sum(1) / (v * v).sum(1) * c / dt
        tip = (q[:, 0] < 2.5) & (abs(q[:, 1] - 5) < 0.5)
        cross = x[:, 0] < 2

        def shift(mask):
            p = phase[mask]
            return -p.mean() * ((p - p.mean()) @ pos[mask]) / p.var()

        values.append([tip.mean(), cross[tip].mean(), pos[tip].sum(), shift(tip), shift(~tip)])
    print(
        g,
        len(values),
        "tip share, crossing, position source, tip shift, remaining shift",
        np.mean(values, 0),
        se(np.array(values)),
    )


if __name__ == "__main__":
    np.set_printoptions(precision=5, suppress=True)
    switches()
    for gate in ["c10_diff_M3_kn02", "c10_hot_m2", "c25_diff_m2"]:
        spatial(gate)

    for gate in ["c10_diff_M3_kn02", "c10_hot_m2", "c25_diff_m2"]:
        archive(gate)
    for m, t in [(3, 273.15), (10, 1000), (10, 273.15), (25, 273.15)]:
        toy(m, t)
        toy(m, t, 0.125)

    for gate in ["c10_diff_m2", "c10_hot_m2", "c25_diff_m2"]:
        archived_flight(gate)

    for distance in [0.25, 0.75, 1.25]:
        strip(2.0, 1.0, 1.0, distance, -1.0)
