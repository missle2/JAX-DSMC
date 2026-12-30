# Disk agreement and circular return transport

## Measured disk gradients

The screen uses one common FD width per disk and all five controls, including the odd mode 2 sine. The entries are maximum absolute adjoint minus FD differences in units of the combined SE. The two widths use the same adjoint ensemble. The diffuse estimator uses realised misses and the specular estimator uses the mapped-flight reference. These are existing direct results, independent of the trained job and of the analytical replay.

| Disk | Adjoint / FD histories | .05 | .025 |
|---|---:|---:|---:|
| Hot diffuse | 4 / 64 | 2.35 | 1.72 |
| Mach 25 diffuse | 4 / 32 | 1.50 | .62 |
| Mach 3 Kn .2 diffuse | 4 / 128 | 1.34 | 1.76 |
| Mach 10 specular | 16 / 64 | 1.06 | 1.97 |
| Mach 25 specular | 8 / 32 | 1.35 | 1.40 |
| Mach 3 Kn .2 specular | 8 / 64 | 2.52 | 1.24 |
| Kn 10 diffuse | 4 / 64 | .71 | .90 |
| Kn 10 specular | 16 / 64 | 3.10 | 2.52 |

All six matched disks outside the high-Kn comparison pass at .025. At .05 the hot side is +2.35 and the Mach 3 specular nose is −2.52. Reporting both widths makes this dependence visible. Smaller FD widths can increase sampling error. The two-SE screen measures statistical compatibility and does not demonstrate convergence or exclude bias. Kn 10 is a finite-Kn proxy for the free-molecular limit. The low-speed slim archive lacks a matching ladder for that window. No sphere inference is made here.

## Curved transport

[The circular model](../scratch/flank/pair_disk.py) extends [the planar recurrence](PAIR_WINDOW.md). Each streaming row follows a straight Cartesian segment, solves the first circle intersection, evaluates the impulse in the impact frame and uses the remaining time to move the reflected particle. The velocity is rotated into the arrival frame. A sparse operator shared by all sectors applies the appropriate angular shifts. Gas components still come from the forward shell. The diffuse tangent quadrature uses ±σ and accounts for out-of-plane variance in the energy coordinate.

A useful invariant is S v_x + J_x = v_x for every trajectory that remains in the reference domain, with active drag reward. Linear angular interpolation damps the first Fourier mode. The curved solver reproduces 1, sin θ and cos θ with blended three-point stencils. It also matches the first two normal-speed moments of the diffuse quadrature to the wall law. On the [synthetic test](../scratch/flank/check_pair_disk.py) the maximum absolute impulse identity residual falls from .073 to below 4e−15 for specular, diffuse and mixed walls. Other checks cover segment intersections, mass, energy, global velocity interpolation and zero outward return in collisionless flow.

Cell homogeneity allows a uniform partner location independent of the tagged particle. Even then the future continuation varies with distance to the wall. Setting both positions equal makes their distances perfectly correlated. The uniform diagnostic integrates the partner over a wall-normal slab with midpoint control volumes on the graded mesh. It assumes no within-cell density gradient. The slab approximates the shape of a cut cell. This comparison alone cannot diagnose inadequate forward resolution.

## Projected gradients from archived histories

[Per-seed data](CURVED_RETURN_SLOPES.csv) cover eight histories per case at stride 25. These are frozen-backward projections on the four even controls with the original uncertainty held fixed. The angular and wall moment corrections are active in both of the last two columns.

| Disk and control | FD width | Existing | Curved, coincident positions | Curved, uniform slab |
|---|---:|---:|---:|---:|
| Hot radius | .05 | +1.37 | −7.78 | −1.27 |
| Hot nose | .05 | +.22 | −2.74 | −.49 |
| Hot side | .05 | +2.35 | −1.03 | +1.12 |
| Hot side | .025 | +1.72 | −.62 | +.87 |
| Specular Mach 10 nose | .05 | −1.06 | −1.45 | −1.36 |
| Specular Mach 3 nose | .05 | −2.52 | −3.16 | −2.91 |
| Specular Mach 3 nose | .025 | −.51 | −.89 | −.74 |

The hot uniform-slab side slope shift is −.02700 ± .00206 in R/J units. The earlier linear angular calculation with equally weighted grid nodes gave +1.15σ at .05. The curvature effect survives the change to physically uniform distances. At .025 the largest absolute projected gaps with the uniform slab are 1.42, 1.34 and 1.35σ for hot diffuse, specular Mach 10 and specular Mach 3. The Mach 3 nose worsens at .05. The curved model merits further investigation, but the existing measured agreement stands on its own. These results do not justify replacing the production model.

## Reproduction

Run from the repository root with the project environment and local archives. The first replay is the linear angular and equal-node comparison. The second uses the corrected wall quadrature, angular interpolation and spatially uniform slab. Compare the pair and slab columns within the same replay to isolate partner averaging.

```bash
export PYTHONPATH=.:scratch/fitgate:scratch/flank OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu
python scratch/flank/disk_widths.py
g++ -O3 -std=c++17 -fPIC -shared -Wall scratch/flank/pair_kernel.cpp -o /tmp/pair_kernel.so
python scratch/flank/check_pair_window.py
python scratch/flank/check_pair_disk.py
cases="c10_hot_m2 c10_spec c10_spec_M3_kn02"
PAIR_REFRESH=1 PAIR_TAG=disk PAIR_OPTIONS='{"curved":true,"harmonic":false}' python scratch/flank/pair_window.py 25 8 $cases
PAIR_TAG=uniform PAIR_OPTIONS='{"curved":true,"uniform":true}' python scratch/flank/pair_window.py 25 8 $cases
python scratch/flank/pair_report.py docs/CURVED_RETURN_SLOPES.csv --curved
```
