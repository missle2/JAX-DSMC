# Level-set crossing and flight transfer

See the [latest results and follow-up](WALLTRACE_LEVEL_RESULTS.md) and [signed objective plots](../scratch/fitgate/figures/signed_values.pdf).

These are opt-in tests of the [wall profile](ADJOINT_PROFILE.md). From the checkout root sync the code and the [frozen coefficient archive](../scratch/fitgate/level_bodies.npz), then run

```bash
bash examples/mesh/cluster/submit_curc.sh walllevel walllevelfd
```

Pull examples/mesh/results/fitgate/level/study including the gradient arrays. Run

```bash
PYTHONPATH=.:scratch/fitgate OPENBLAS_NUM_THREADS=1 python scratch/fitgate/level_report.py
```

The archive contains the initial sphere and the final drag and lift-to-drag bodies from sphere_long_kn0.5_M10_S1_ox_adam_{drag,ldfl}_free_w300 (coefficients 0, 165 and 122). All use M10 Kn .5 specular, the original 50 × 20 × 20 collision grid, .1 m splines, 16 samples, 1000 warmup steps, 300 capture and the last 200 scored. The transfer uses fnum scale 2 to reduce memory, half the optimization particle density. This is a screening study.

* walllevel uses 18 tasks on 48 GB. Each geometry has four common histories per method with two seeds per process. Plane uses the tangent map with compact, guarded wall fits. Surface adds `--level-map true`. Flight additionally uses `--level-flight true`. Both options require the other map settings in the profile. Compare means, paired changes, gradient cosines, second-seed timings and peak bytes.
* walllevelfd uses 18 tasks on 24 GB. Each shape has 24 histories, with both signs at .02 and .01 for uniform level offset, axial stretch and asymmetric bend. These are spline coefficient directions. The switched forward restarts from the common nominal warm state, preserves the collision state where the layout is unchanged and projects covered particles out with up to six Newton iterations. If a perturbation changes gas connectivity, each new region inherits the maximum nominal NTC majorant of its Cartesian parent and populated children. This requires stochastic rounding. The JSON records split cell counts in nominal then signed endpoint order. A layout change may contribute to FD noise and finite-step bias. It checks for lost particles and stuck trajectories. Report agreement by width and uncertainty. Small adjoint sample counts limit claims of equivalence.

## Geometry and limits

The virtual crossing reuses the forward spline, conservative free path culling, sampled brackets and root refinement. Normals come from the gradient at the crossing. A shared surface and time index avoid stacking the coefficient tensor across the history. The same map excludes first-move hits from the interpolant.

On 8192 near-surface test rays per geometry, the tangent map gave 80 false positives and no misses on the sphere, 67 and 24 on drag, 160 and 209 on lift-to-drag. The level map matched every forward classification and the relative impulse errors in x and y were below 2e−16. Reproduce with `PYTHONPATH=. python scratch/fitgate/transfer_3d.py` and the original optimization outputs. This checks consistency with sampled forward geometry. A feature missed between forward samples can still be missed in both directions.

The ballistic reference after a first-move miss starts at its endpoint. After a hit it starts at the physical reflection with the reflected velocity. It prices one more visible surface out to two cell widths or the spline reach, tapering over the outer half. It uses the objective momentum cotangent and the actual future move's scoring and timing window. Only the fitted residual uses the ghost point. The approximation omits longer bounce chains and intervening collisions in the reference. The residual fit is still needed. Tests cover a concavity in 2D and 3D, the terminal cutoff and chunk boundaries.

Scope is a stationary body in a free box with one momentum objective. The reference can use the mean fully diffuse impulse. The cluster group is specular only. Diffuse silhouette and order transfer to arbitrary 3D shapes require independent validation. No production defaults change.
