"""Dilation of the frozen 3-D bodies: saved adjoint gradients against the scaling bound.

phi_s(x) = phi(x / s) gives d phi = -x . grad phi.  D = s^2 q A Cd(Kn / s), so
d D / d ln s = 2 D - D dlnCd / dlnKn, below 2 D wherever Cd rises towards free molecular;
L / D is exactly scale-free in the free-molecular limit."""

import glob
import json

import numpy as np
from scipy.ndimage import convolve1d, spline_filter1d

P = "examples/mesh/results/fitgate/level/study/"
Z = np.load("scratch/fitgate/level_bodies.npz")
H = 0.1


def derivative(coef, axis):
    out = convolve1d(coef, [0.5 / H, 0.0, -0.5 / H], axis=axis, mode="nearest")
    for a in range(3):
        if a != axis:
            out = convolve1d(out, [1 / 6, 2 / 3, 1 / 6], axis=a, mode="nearest")
    return out


for case in ("sphere", "drag", "ldfl"):
    c = Z[case]
    # knots centred on the box (grid_for_box pads both sides alike)
    x = np.meshgrid(*[(np.arange(n) - (n - 1) / 2) * H for n in c.shape], indexing="ij")
    w = -sum(x[a] * derivative(c, a) for a in range(3))
    for a in range(3):
        w = spline_filter1d(w, axis=a, mode="mirror")
    for mode in ("plane", "flight"):
        files = sorted(glob.glob(P + f"{case}_{mode}_*.npy"))
        v = [float(np.sum(np.load(f).reshape(c.shape) * w)) for f in files]
        j = np.mean([json.load(open(f[:-4] + ".json"))["objective"] for f in files])
        print(f"{case:7s}{mode:7s} dJ/dln s = {np.mean(v):.3f} +- {np.std(v, ddof=1)/len(v)**.5:.3f}"
              f"   J = {j:.4f}   2J = {2*j:.3f}")
