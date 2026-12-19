"""Summarize per-hit sided interpolation and geometry-only guard tradeoffs."""

import sys
from pathlib import Path
import numpy as np


def summary(path):
    files = sorted(path.glob("s[0-9]*.npz"))
    saved = [np.load(p) for p in files]
    if not saved:
        raise ValueError(f"No seed files in {path}")
    more = " direct1 v1 vy1 vy2 kinetic1 kinetic2" if "shared" in saved[0] else ""
    print("seeds", len(files), "columns quadratic linear mean cap8 cap4 cap2 cap1" + more)

    def collect(k):
        return np.concatenate([z[k] for z in saved])

    n = collect("n")
    g = collect("gain")
    supp = collect("support")
    part = collect("part")
    complete = collect("complete")
    inc, out = part.transpose(1, 0, 2)
    basis = np.array([n[:, 0] * 0 + 1, n[:, 0] ** 2 - n[:, 1] ** 2, 2 * n[:, 0] * n[:, 1]])
    idx = np.cumsum([0] + [len(z["n"]) for z in saved])[:-1]

    def sums(x):
        return np.add.reduceat(x, idx, axis=0)

    def stats(name, x):
        print(name, "mean", x.mean(0).round(5), "sd", x.std(0, ddof=1).round(5))

    totals = np.stack([sums((out - inc) * h[:, None]) for h in basis], axis=1)
    truth = np.stack([z["truth"] for z in saved])
    print("archive RMS difference", np.mean((totals[:, :, 0] - truth) ** 2, 0) ** 0.5)
    for j, c in enumerate(("radius", "mode2", "sine")):
        stats(c, totals[:, j])
    stats("flank", totals[:, 0] - totals[:, 1])
    stats("incoming only radius", sums(out[:, :1] - inc))
    stats("incoming only cosine", sums((out[:, :1] - inc) * basis[1, :, None]))
    if "shared" in saved[0]:
        shared = collect("shared")
        w = collect("w")[:, None]
        print(
            "shared vs independent coefficient norm", np.sqrt(shared.sum(0) / ((g * w) ** 2).sum(0))
        )
    stats("incoming", sums(inc))
    stats("outgoing", sums(out))
    stats("complete cells", sums((out - inc) * complete[:, None]))
    stats("nose", sums((out - inc) * (n[:, 0] < -0.985)[:, None]))
    for j, side in enumerate((inc, out)):
        for cap in (2, 4, 8, 32):
            bad = g[:, j] > cap
            if not bad.any():
                continue
            print(
                j,
                cap,
                "fraction, complete, >=32 support, nose, sum squares fraction, SD of bad sums",
                np.round(
                    [
                        bad.mean(),
                        complete[bad].mean(),
                        (supp[bad, j] >= 32).mean(),
                        (n[bad, 0] < -0.985).mean(),
                        np.sum(side[bad, 0] ** 2) / np.sum(side[:, 0] ** 2),
                        sums(side[:, 0] * bad).std(ddof=1),
                    ],
                    4,
                ),
            )
        print("max gain", g[:, j].max())

    def rms(x):
        return np.sqrt(np.nanmean(x * x, axis=0))

    if "loo" in saved[0]:
        print("outgoing holdout RMS", rms(collect("loo")))
    cv = sorted(path.glob("cv*.npy"))
    if cv:
        data = np.concatenate([np.load(p) for p in cv])
        if data.shape[1] == 13:
            print("incoming holdout final columns direct1 kinetic1 kinetic2")
        elif data.shape[1] == 11:
            print("incoming holdout last column direct1")
        for m in [data[:, 0] > 0, (data[:, 0] > 0) & (data[:, 1] > 2), data[:, 1] > 8]:
            print("incoming holdout", m.sum(), rms(data[m, 3:]), "bias", np.mean(data[m, 3:], 0))
    for z in saved:
        z.close()


if __name__ == "__main__":
    summary(Path(sys.argv[1]))
