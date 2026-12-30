# Level-set two-particle return experiment

## Purpose

[The live driver](../scratch/flank/level_pair_gate.py) evaluates two drag adjoints on the same captured history, using one backward solve. The baseline is wf_band for diffuse and wf_weight_along for specular walls. The new wf_surface_pair column subtracts the wall-frame fit of a forward-derived reference from the fitted position gradient and restores its spatial derivative at the hit. Both use the same along-flight projection. The driver checks the other named terms for agreement, checks the position change is finite and nonzero and rejects stuck histories. Production defaults are unchanged.

The reference uses the [two-particle collision recurrence](PAIR_WINDOW.md) and [curved flight](CURVED_RETURNS.md). The trained coefficients and the legacy nose job are unnecessary. No archived response, FD or adjoint enters the reference calculation. The calculation uses the actual forward positions, velocities, particle weight, time step, thermal speeds and surface. A separate archived replay uses saved values for evaluating the remaining fit.

## Geometry and approximation

[Surface](../scratch/flank/return_surface.py) evaluates the same tensor cubic B-spline coefficients as the forward. Knot-edge zero crossings are refined on the spline and subsampled by farthest point sampling. Surface samples define outward normal charts. A closest-point iteration initialized from the dense zero set locates the arrival chart. Entry roots are bracketed along straight Cartesian rays and refined by bisection. At a hit, the reflected particle spends the rest of the move in its new direction. A fifth reflection in the same reference move raises an error. No center, radius, axisymmetry or reflection symmetry is assumed.

[LevelReturn](../scratch/flank/level_return.py) represents a field for each patch and distance. Both signs of normal speed are represented separately. In 3D the velocity basis has a center and three equally spaced directions in the tangent plane. These represent both tangential components and energy. The [VSS kernel](../scratch/flank/pair_kernel.cpp) deposits both post-collision outcomes and both losses. A minimal rotation transports tangential velocities into neighboring charts. Any momentum defect in the interpolation is restored with tangential moments and a same-sign normal slope at fixed energy. The diffuse quadrature reproduces the first two normal speed moments and transverse variance.

Gas samples are grouped in ten-move intervals using the first 0.6 collision-cell widths of gas and eight global velocity groups. A separate Cartesian quadrature estimates the shell volume represented by each group of neighboring patches. Extending those gas properties along the normal and averaging partner continuation uniformly over each normal slab approximates the cell operator. This assumes spatial homogeneity of the gas within the slab. It keeps the two particles' future flight distances distinct. The reference truncates at six cell widths. The actual continuation beyond the reference remains in the residual fit.

The live grids use 16 patches, 48 distances and 9 speeds per sign in 2D and 64 patches, 32 distances and 7 speeds per sign in 3D. The sphere smoke uses 24 patches, 12 distances and 5 speeds. These are numerical resolutions chosen for the experiments. On shapes with small features, narrow gaps, disconnected components or overlapping normal charts, surface coverage and interpolation need separate convergence tests. An unresolved zero set can be missed between knots. The method currently targets stationary Maxwell walls, argon and axial drag. It does not establish accuracy for arbitrary topology or all objectives.

## Checks

[The geometry test](../scratch/flank/check_level_return.py) compares host spline values, gradients and first-hit times to the solver on displaced ellipses and ellipsoids. The maximum interior residual of the active-impulse identity S v_x + J_x = v_x was below 6e−13. The test checks zero collisionless outward returns, terminal values, constants, every represented momentum component and energy. Independent polar and azimuth deposition with a nonlinear population FD gave 3.83e−13 relative error for the 3D pair derivative.

A full-size synthetic 300-step test uses the repository sphere spline and a spatially homogeneous incident gas. Signed linear reconstruction on a two-dimensional surface chart produced growth above 1e15 despite passing the short identity checks. Using nonnegative normalized surface weights in 3D with the same velocity moment correction kept sampled maxima below 8,400 m/s for both wall laws. The 2D curve retains its quadratic moving least-squares reconstruction. This is a stability regression on a specified background, not a stability proof.

### Archived disk screen

[Per-history results](LEVEL_PAIR_SLOPES.csv) use eight archived histories on each disk and the same twelve sampled phases per history as the circular solver. The old and new columns use identical actual particles. The projections use the original SE and omit uncertainty of the correction. They cover the four even controls. The live driver includes the odd control as well.

| Disk | Radius | Mode 2 | Nose | Side | Largest absolute gap at .025 |
|---|---:|---:|---:|---:|---:|
| Hot diffuse, .05 | −1.21 | −1.04 | −.49 | 1.13 | 1.41 |
| Mach 10 specular, .05 | −1.28 | .43 | −1.46 | .26 | 1.29 |
| Mach 3 specular, .05 | −.97 | −1.75 | −2.99 | 1.41 | 1.35 |

The hot side change in R/J units is −.02674 ± .00209, compared with −.02700 ± .00206 on the explicit circle. The Mach 3 nose still misses at .05. These frozen-history estimates are separate from the cluster test.

## Running verification

Run from a synchronized checkout with the project environment. The CPU checks use the same native kernel as the live driver. The stress test takes longer than the reduced checks. The archived comparison uses the mounted particle files and the uniform-slab caches from [the circle experiment](CURVED_RETURNS.md).

```bash
export PYTHONPATH=.:scratch/fitgate:scratch/flank OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu
g++ -O3 -Wall -std=c++17 -fPIC -shared scratch/flank/pair_kernel.cpp -o /tmp/pair_kernel.so
python scratch/flank/check_pair_window.py
python scratch/flank/check_level_return.py --stress
python scratch/flank/level_pair_replay.py 8 c10_hot_m2 c10_spec_M3_kn02 c10_spec
python scratch/flank/level_pair_report.py --replay docs/LEVEL_PAIR_SLOPES.csv
```

For a local sphere integration test the existing smoke configuration uses 20 × 8 × 8 cells, 13,000 particle slots, 185 warmup moves, eight recorded moves and five rewarded moves. The smoke and study outputs live in separate folders.

```bash
JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false python scratch/flank/level_pair_gate.py sphere_diffuse 2048 --smoke
JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false python scratch/flank/level_pair_gate.py sphere_spec 2048 --smoke
```

### Perlmutter

The [planner](../scratch/flank/level_pair_cases.py) uses four histories per gate by default. Each of the 22 jobs requests one four-GPU node for up to four hours. The sphere subset uses five jobs, the disk subset 17. The 64 adjoint lanes compare the two estimators on identical trajectories. Another 24 lanes supply missing switched FDs. The script compiles a private native library per adjoint, enables CUDA and CPU for callbacks and runs one seed per process. Account, QOS, CONSTRAINT, LIMIT and SEEDS can be set explicitly. Use a multiple of four for SEEDS. The small seed count is a first check and may leave substantial sampling uncertainty.

* The disk list includes the eleven matched shape ladders plus the standard Mach 10 diffuse case and both short-window Mach .32 archives. The three additional ladders are generated in the new output tree. The longer Mach .32 comparisons stay separate. Each disk has radius, mode 2 cosine, mode 2 sine, nose and side controls at .05 and .025.
* For the specular sphere, use fnum scale 2 to match the archived 24 shape FD histories and generate translations at that density. For diffuse use scale .4 and generate matched shape and translation FDs at .4. The old .33 FD is a different density. Sphere controls are expansion, stretch, bend, two shifts and the combined axial response. Their existing widths are .02 and .01. The axial combination is formed within each seed before computing errors.
* The report compares each width separately across all controls and preserves pairing for shared seeds. It reports the paired change and SE separately. Missing or rejected histories must be resolved before drawing conclusions. The shared Slurm launcher can finish a plan even if individual lanes failed, so inspect the report and lane logs.

Preview on Perlmutter, then submit the intended group. A gate name, disk, sphere or all can be used. Use all once or the two disjoint groups separately.

```bash
bash scratch/flank/submit_level_pair_pm.sh all
SUBMIT=1 ACCOUNT=m1266_g bash scratch/flank/submit_level_pair_pm.sh all
```

After completion, from the local checkout with the existing matched and level/study FD results available, run

```bash
bash examples/mesh/cluster/pull_nersc.sh examples/mesh/results/fitgate/level_pair examples/mesh/cluster/logs
PYTHONPATH=.:scratch/fitgate:scratch/flank python scratch/flank/level_pair_report.py all
```

Use the same group and adjust --seeds in the report if the submitted group or SEEDS differs.
