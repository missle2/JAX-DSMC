"""Does the flow similarity hold in the simulated box?  Steady d ln D / d ln R at fixed gas should
be 1 - d ln Cd / d ln Kn, read from nominal drags at several Kn (no adjoint).  Specular M 10."""

import numpy as np
from scipy.optimize import curve_fit

KN = np.array([0.5, 1.0, 2.0, 10.0])
SPEC = np.array([1.76104, 0.99094, 0.52841, 0.11130]) * KN / 0.5
ERR = np.array([0.00027, 0.00046, 0.00037, 0.00004]) * KN / 0.5
FORMS = {
    "b/(b+Kn)": lambda k, a, c, b: a - c * b / (b + k),
    "exp(-(Kn/b)^.5)": lambda k, a, c, b: a - c * np.exp(-((k / b) ** 0.5)),
    "(1+Kn/b)^-.7": lambda k, a, c, b: a - c * (1 + k / b) ** -0.7,
}
rng = np.random.default_rng(0)
for name, f in FORMS.items():
    p0 = (2.25, 1.0, 0.5)
    p, _ = curve_fit(f, KN, SPEC, p0, ERR, maxfev=20000)
    out = []
    for _ in range(200):
        q, _ = curve_fit(f, KN, SPEC + ERR * rng.normal(size=4), p, ERR, maxfev=20000)
        out.append(1 - (np.log(f(0.505, *q)) - np.log(f(0.495, *q))) / np.log(0.505 / 0.495))
    print(f"{name:16s} chi2 {(((f(KN, *p) - SPEC) / ERR) ** 2).sum():7.1f} (1 dof)  "
          f"similarity d lnD/d lnR = {np.mean(out):.3f}+-{np.std(out):.3f}")  # fmt: skip
r = {0.05: (1.78785, 0.00170, 1.73448, 0.00184), 0.025: (1.77129, 0.00227, 1.74738, 0.00153)}
for h, (a, ea, b, eb) in r.items():
    s = 3 / 1.76104 / (2 * h)
    print("full-run steady FD h", h, "%.3f+-%.3f" % ((a - b) * s, np.hypot(ea, eb) * s))
print("switched FD: 300 steps .922+-.013, 1000 steps .849+-.014")
