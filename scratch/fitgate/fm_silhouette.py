"""Collisionless check of the two-sided silhouette band on the diffuse disk, by quadrature.

At fixed rays the drag's radius derivative is (impulse at fixed hits) + (silhouette).  The band
estimator averages the *realised* impulse over hits of undeflected depth < band, whose hit point
sits up to acos(1 - band / R) ahead of the tangent point; its limit uses the tangent point.
Everything in units of the free-stream drag, so exact terms sum to 1.

    python3 scratch/fitgate/fm_silhouette.py
"""

import numpy as np

R, BAND = 3.0, 0.03


def terms(mach, wall_ratio=1.0, bands=(0.06, 0.03, 0.015, 0.0075)):
    s = mach * np.sqrt(5.0 / 6.0)  # stream speed over c = sqrt(2 k T / m)
    g = np.linspace(0, s + 7, 3001)[1:]
    a = np.linspace(-np.pi, np.pi, 1441)[:-1]
    G, A = np.meshgrid(g, a, indexing="ij")
    f = np.exp(-((G * np.cos(A) - s) ** 2) - (G * np.sin(A)) ** 2) / np.pi * G
    w = f * (g[1] - g[0]) * (a[1] - a[0])
    out = np.sqrt(np.pi * wall_ratio) / 2  # mean normal speed of the re-emission / c
    flux_vx, flux_ux = (w * G * G * np.cos(A)).sum(), (w * G * np.cos(A)).sum()
    # over impact depths d of one side of the disk: -n . vhat = cos(phi) = sqrt(1 - (1 - d/R)^2)
    drag = 2 * R * (flux_vx + out * flux_ux * np.pi / 4)
    edge = 2 * flux_vx * R / drag  # tangent-point impulse
    tally = 1.0 - edge
    row = [f"M {mach:<5} exact silhouette {edge:.4f} impulse {tally:.4f}; band excess "]
    for b in bands:
        d = (np.arange(4000) + 0.5) / 4000 * b
        tilt = np.sqrt(1 - (1 - d / R) ** 2).mean()
        # hit side: mean over the band; miss side: exact; half weight each, two edges
        excess = 2 * R * 0.5 * out * flux_ux * tilt / drag
        row.append(f"{b:g} m {excess:+.4f}")
    print("  ".join(row))


for m, ratio in ((0.32, 1.0), (3.0, 1.0), (10.0, 1000 / 273.15), (10.0, 1.0), (25.0, 1.0)):
    terms(m, ratio)
