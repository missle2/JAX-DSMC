# Wall adjoint configuration and 3D transfer audit

For the two-dimensional disk study, use the [paper methods and configuration guide](ADJOINT_2D.md) and [reusable LaTeX](math/disk_methods_body.tex). The guide distinguishes the optimization runs, signed validation and exploratory diffuse correction.

The [per-case configuration](../scratch/fitgate/adjoint_profile.json) records the comparison baseline. The [walltrace and 3D results](WALLTRACE_LEVEL_RESULTS.md) select trace_arrival for diffuse confirmation. Radius remains sensitive to the cohort and FD width. Keep the existing optimization default. Neither the plane nor the two level-set transfer variants agree with sphere expansion. The [3D launch notes](LEVEL_FLIGHT.md) describe the transfer setup. The [signed study](SIGNED_WALL_RESULTS.md) supports M10 specular at 300 steps and M25 at the tested precision. M3 specular's nose is marginal. The longer M10 specular cosine has a reproducible moderate-step gap with uncertain small-step limit. M0.32 at 1000 steps agrees on radius, with the [short pulse unresolved](SUBSONIC_SWITCH.md). The primary discrepancies at the selected horizons are M3 Kn .2 diffuse and hot M10 diffuse. M25 diffuse remains an important regression control.

## Exact disk comparison

* Use the virtual staged backward with 4 substeps and 8 partners, 32 neighbors, `cell:cubicv:adapt1.5:guard32:align0.9:both`, and backward normals. This builds sided collision fields for both wall laws. The unsplit field covers empty sides and poorly aligned cells. The mapped crossing and reward handle the incoming state. The name `both` does not request a globally joint fit.
* Use `mapped_flight`, the undamped one-hit residual reference, next-move reward and timing weights including the final cutoff, and mapped wall partners. The collision field subtracts the reference at nodes and restores it at queries. The specular hit map uses the local tangent, the fully diffuse hit map uses the analytic circle. Both use the disk flight reference. No protected pooled projection, even-velocity symmetry constraint or endpoint rotation variant is selected.
* Use `wf_weight_along`. Pool one cell outward in every coordinate. Rotate velocities to a common local normal, retain the quarter-cell **lab** tangent-plane exclusion, rotate derivatives back with the position chain rule, and correct the along-flight component with the slot collision increment and timing value. Fit the slopes with `cell:cubic:adapt1.5:guard32:pool1:slope32:weight_ridge`. Keep `cell:cubicv:adapt1.5:guard32:pool1` for the silhouette value. Preserve the velocity derivative, immediate impulse, score, timing, silhouette, order and volume alongside the position term.
* Keep grazing .01, timing band 10, shape batch 1, no membership estimator or future-hit class. Use silhouette 0 specular and .03 diffuse. Capture 300 steps, or 1000 for M0.32, tally the last 200. These are the tested finite windows, with no claim of infinite-history convergence.
* Compute wall order with 16 virtual partners. For specular keep `order`. For diffuse use the fitted incoming/outgoing difference `order_alt` with 32 neighbors in the hit cell and apply the per-side direct1 correction. It moves the quadratic intercept weights toward the weighted mean until their Euclidean norm is at most one. The reduction in `signed_order.py` adds this shift to the five disk controls. It is not in the optimizer's coefficient VJP. Merely setting `order_form=wall` there would choose a different diffuse estimator. The pending variants leave this baseline unchanged.

## What can be used for topology optimization

For a **specular, single momentum objective transfer experiment**, the following options can be appended to an existing fresh `examples.mesh.optimize` launch. Retain its case, mesh, warm start policy and step size. Use a separate tag. This tests the available level-set version without a disk reference. I would keep the old production default until validating it on optimized geometries.

```bash
--pullback virtual --substeps 4 --partners 8 --neighbors 32 \
--backward-basis cell:cubicv:adapt1.5:guard32:align0.9:both \
--backward-normals true --hit-map true --map-wall-partners true \
--order-form wall --variant wf_weight_along --compact-frame true \
--grazing 0.01 --timing-band 10 --silhouette-band 0 --shape-batch 1
```

The optimizer formerly lacked the variant and two map/order options. They are now opt-in. The disk reference in `circle_reference.py` assumes a fixed center, radius, cutoff, x impulse and convexity. An outgoing flight may hit a second surface in topology optimization. An L/D calculation needs the actual force cotangent. Multi-objective and heat paths cannot use the current mapped reference. Diffuse silhouette with the generic hit map is explicitly unsupported. The direct1 weights should eventually be applied to the local intercept before the geometry VJP, using D spatial dimensions and all three velocity components.

An older paired disk ablation in `matched/` measures the effect of adding flight to the corrected map. Excluding the first seed of each process, M10 specular's cosine changes −.00224 ±.00084 and M25 radius +.00939 ±.00512. Warm backward medians with and without flight differ by under 1% across four specular sets. These are pre-plane-fix `wf_guarded` comparisons. They establish neither equivalence to the final fit nor the cost of tracing arbitrary 3D rays.

## Geometry test

[Transfer script](../scratch/fitgate/transfer_3d.py) uses the archived M10 Kn .5 sphere_long coefficients for the initial sphere, final drag iteration 165 and final lift-to-drag iteration 122. Use 8192 uniform gas starts with 0 < φ < .1 m and synthetic incident Maxwellian velocities with M10 drift per shape. Compare the one-step virtual specular impulse with the solver's own level-set hit and normal. The full table uses relative L2 errors across rays. Misses contribute zero impulse on the side that missed.

| Shape | Forward hits | Tangent extra / missed | Tangent x / y error | Refined extra / missed | Refined x / y error |
|---|---:|---:|---:|---:|---:|
| Sphere | 1420 | 80 / 0 | 13.31% / 19.53% | 0 / 0 | .00046% / .0155% |
| Drag | 900 | 67 / 24 | 79.55% / 41.78% | 0 / 1 | 2.46% / 4.58% |
| Lift-to-drag | 1314 | 160 / 209 | 63.76% / 50.09% | 0 / 5 | 2.23% / 3.46% |

The tangent approximation uses |φ| as distance and freezes the starting normal. Rescaling distance by the gradient norm leaves x errors of 91% and 64% on the optimized bodies. A secant from start to endpoint with a new normal gives 26% and 14%. Testing both half-steps, taking the first sign change, then a secant and one bracket-clipped Newton step gives the refined column. The signed x impulse errors fall from +18.79% and −2.41% to −.085% and +.175%. Cancellation hides individual errors.

This is a geometry stress test. It measures neither the gradient bias nor the old optimization's error. Those runs did not enable this map. A thin feature can have two crossings in a half-step. For a general implementation, use the same candidate culling and root search as forward on ambiguous rays. Match node exclusion, scattered queries and wall partner queries. Test a second hit on nonconvex shapes. Retain the actual cotangent and timing weights. The refined method is confined to the probe.

## Performance

Archived cluster medians excluding iteration zero, seconds per iteration with the previous `along_pool_plane` estimator, one seed and 300 steps:

| Objective | Total | Backward | Shape | Events per allocated lane per step |
|---|---:|---:|---:|---:|
| Drag | 205.2 | 136.7 | 13.5 | .32 |
| Lift-to-drag | 215.2 | 127.6 | 17.1 | .25 |

Events can include multiple hits per slot. These ratios indicate substantial padding. The 3D slope design has 84 coefficients and 27 cells, versus 56 and 9 in 2D. The adaptive fit needs 126 valid nodes for full 3D cubic order, and the leverage tests may reduce it further. The regression still constructs the full matrix. The frame table holds 1024 distinct query cells per step. Exceeding that raises the replay error. This limit is separate from the hit lane and must be monitored on larger meshes. A shared reference normal can also become unreliable across closely spaced sheets.

[Local GPU benchmark](../scratch/fitgate/slope_cost.py) on an RTX 3050 uses 512 queries, 64 slots per pooled cell, 15 synchronized repetitions after compilation and XLA temporary workspace estimates. Times are milliseconds for the query alone, excluding normal construction, rotation, field assembly, the collision backward and the rest of the VJP.

| Dimension and chunk | Legacy k96 | Guarded cubicv | Full cubic | Full with 128 active | Full / active MiB |
|---|---:|---:|---:|---:|---:|
| 2D 256 | 3.7 | 13.8 | 31.7 | 16.0 | 136 / 136 |
| 3D 256 | 6.0 | 26.2 | 214.7 | 110.6 | 585 / 585 |
| 3D 64 | 7.2 | 37.5 | 243.1 | 61.8 | 149 / 149 |

The legacy 3D 256 result varied from 6 to 18 ms across launches. The opt-in compact mode skips whole chunks of padding and caps chunks at 64 in 3D or 256 in 2D, further limited to 262144 query-node pairs when possible. With all slots active the smaller chunks can cost time. With 25% active, 3D time fell 3.5× and workspace 3.9× relative to the dense 256 comparison. Active slopes and values agreed with the dense calculation. The 3D manufactured field x₂(v·n)/s + .1x₃² also recovered position and velocity slopes with relative errors 1.3e−6 and 3.9e−7. These speedups cannot be applied to total runtime. The collision backward dominates the old histories.

Before changing production, compare one warmed seed on each frozen optimized body with identical forward records, then test a few smooth normal directions and the actual proposed optimizer step. Check cost, peak memory, overflow, directional FD and gradient cosine. A full coefficient-wise FD is unnecessary.

## Reproduction

```bash
export PYTHONPATH=.:scratch/fitgate OPENBLAS_NUM_THREADS=1
JAX_PLATFORMS=cpu python scratch/fitgate/profile_audit.py
JAX_PLATFORMS=cpu python scratch/fitgate/transfer_3d.py
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false python scratch/fitgate/slope_cost.py
```
