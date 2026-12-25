"""Collision probability per step at the wall by angle, from the dumps: re-emitted and incoming (beam) particles.
Partner velocities and density from the nodes within 0.3 m; pairs drawn within 7.5 degrees.
    python3 scratch/flank/bed_beam.py CASE KN"""
import json, sys, math
import numpy as np
c, kn = sys.argv[1], float(sys.argv[2]); f = f"/mnt/c/fitlab_incoming/{c}_s0"; m = json.load(open(f + ".json")); dt = m["dt"]
kb, ms, d, T, om = 1.380649e-23, 66.3e-27, 4.11e-10, 273.15, .81
ninf = 1 / (math.sqrt(2) * math.pi * d * d * kn * 6); sig = math.pi * d * d * (4 * kb * T / ms) ** (om - .5) / math.gamma(2.5 - om)
with np.load(f + ".npz") as z:
    x, v = z["node_x"][::4] - 5, z["node_v"][::4]; n, vi, vo = z["hit_normal"], z["hit_v_pre"], z["hit_v"]
r = np.random.default_rng(0); th = np.degrees(np.arctan2(abs(x[:, 1]), x[:, 0])); hh = np.degrees(np.arctan2(abs(n[:, 1]), n[:, 0]))
steps = 300; J = m["objective"]
# particles per free-stream density: impulse per hit fixes the weight  J = F m sum(du) / (steps dt)
F = J * steps * dt / (ms * (vi[:, 0] - vo[:, 0]).sum())
print(c, "angle: density / free stream (0.3 m layer), collisions per step re-emitted, incoming")
for a in (60, 75, 90, 105, 120, 150, 172):
    q, h = np.flatnonzero(abs(th - a) < 7.5), np.flatnonzero(abs(hh - a) < 7.5)
    area = 2 * math.radians(15 if a < 172 else 15.5) * (3.3**2 - 9) / 2
    dens = 4 * len(q) / steps * F / area / ninf; w = v[r.choice(q, 20000)]
    pr = [np.mean(dens * ninf * sig * np.linalg.norm(u[r.choice(h, 20000)] - w, axis=1) ** (2 - 2 * om) * dt) for u in (vo, vi)]
    print(f"   {a:4d}  {dens:6.2f}  {pr[0]:.3f}  {pr[1]:.3f}")
