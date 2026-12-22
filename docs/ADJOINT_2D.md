# Two-dimensional disk adjoint for the paper

[Four-page methods note](math/disk_methods.pdf) · [Reusable LaTeX](math/disk_methods_body.tex) · [Per-case settings](../scratch/fitgate/adjoint_profile.json) · [Signed derivatives](../scratch/fitgate/figures/signed_study.pdf) · [Drag curves and latest comparisons](../scratch/fitgate/figures/signed_values.pdf)

**Use this configuration for the disk validation section.** The common reconstruction is `mapped_flight` with `wf_weight_along`. The specular and diffuse order terms differ. The fully diffuse arrival-cell correction is a separate, preselected confirmation experiment. A single estimator has yet to pass every condition and control. The original topology optimizations used an earlier estimator.

For a paper draft, the [LaTeX body](math/disk_methods_body.tex) can be included directly with `amsmath`, `amssymb` and `booktabs`. Its four headings default to subsections. The [wrapper](math/disk_methods.tex) supplies the page breaks of the standalone copy. The earlier numerical implementation draft in `docs/paper/sections/04_implementation.tex` describes the 96-neighbour reconstruction. Retain that description for the optimization runs and identify which results use the later reconstruction. The [ensemble derivation](math/ensemble_adjoint.pdf) supplies the general first variation. This note specifies the subsequent numerical changes.

## What is being differentiated

The target is the expectation of the final 200 steps of streamwise force per unit span following a geometry switch from the nominal warm state. The baseline forward ordering is move, reflect and tally, then collide. A backward collision query in step k can encounter the wall in move k+1. An actual impact in move k contributes to that move's own tally. Confusing these two times shifts the scoring window and introduces an unphysical terminal reward.

The nominal level-set disk has centre (5, 5) m and **radius 3 m**. The 60 by 20 Cartesian grid covers [−10, 20] by [0, 10] m. All faces use the free-stream boundary. The gas has two position and three velocity coordinates. Knot spacing is 0.0625 m and the ray search uses 16 samples. Kn is based on the nominal 6 m diameter. Keep density and particle weight fixed as the shape changes. The simulator weight is the deck value 0.001 times `fnum_scale = 2` times the nominal Kn density factor, at grid scale one.

The five outward displacement functions are 1, cos(2θ), sin(2θ), max(−cos θ, 0)⁴ and sin⁴θ. The latter four enter the gas-positive level set with a minus sign. For the first coordinate the actual radius is 3 m + h. The others are signed amplitudes about zero. If plotting a dimensionless radius with nominal value one, use R/R₀ and multiply the dimensional radius sensitivity by R₀. The supplied curves use metres.

| Case key | Wall | Mach | Kn | Δt in μs | Warm-up / capture | Evidence and limitations |
|---|---|---:|---:|---:|---:|---|
| `c10_spec_M032` with `--long` | Specular | .32 | .5 | 250 | 2100 / 1000 | Full-history radius compatible. Separate early/late pulse interaction unresolved. |
| `c10_spec_M3_kn02` | Specular | 3 | .2 | 83⅓ | 2800 / 300 | Global directions compatible. Nose low by about 2.5 SE at .05 m. |
| `c10_spec` | Specular | 10 | .5 | 25 | 2800 / 300 | Five directions compatible at .05 m. Longer capture is a separate sensitivity study. |
| `c25_spec_m2` | Specular | 25 | .5 | 10 | 5000 / 300 | Five directions compatible at .05 m. |
| `c10_diff_M3_kn02` | Diffuse 273.15 K | 3 | .2 | 83⅓ | 2800 / 300 | Arrival-cell correction improves nose and cosine. Radius remains uncertain. |
| `c10_hot_m2` | Diffuse 1000 K | 10 | .5 | 25 | 2800 / 300 | Radius conclusion varies with cohort and width. |
| `c25_diff_m2` | Diffuse 273.15 K | 25 | .5 | 10 | 5000 / 300 | Slot source and guarded order compatible at .05 m. No full-size arrival-cell confirmation here. |

The principal [signed study](SIGNED_WALL_RESULTS.md) has seven five-control sweeps. It includes `c10_spec_h1000` at 2100 / 1000 with a moderate-width cosine discrepancy and uncertain small-width limit. It excludes the [subsonic pulse experiment](SUBSONIC_SWITCH.md), which supplies the separate .32 row here. The M0.32 full-history radius comparison was 0.002808 ± 0.000058 against the FD width summary 0.002817 ± 0.000093. A compatible finite window does not demonstrate an infinite-history limit.

## Changes from the baseline adjoint

Here “baseline” refers to the collision-enabled optimization configuration using `along_pool_plane`, backward normals and a .01 grazing floor. The more recent “slot baseline” in walltrace already incorporates the disk changes below. The fitgate option named `legacy` is an ablation of virtual-hit timing. It does not recreate the complete historical optimizer.

| Component | Earlier optimization estimator | Disk validation estimator and purpose |
|---|---|---|
| Particle backward | Staged virtual partners, 4 substeps and 8 draws per particle per substep | Retained. Use both objective and delay columns with common nodes. The weight contains both averaging factors. |
| Collision polynomial | Adaptive per-cell cubic in velocity, split near surfaces | Retained the basis and safety checks. Fit residual values on nodes that miss the next move. Retain all live particles for cell counts, normal statistics and partner selection. |
| Virtual crossings | Direct polynomial queries | Map predicted crossings to outgoing states plus the next move's impulse. Apply consistently to both members of the collision, before and after scattering, and to partners in the virtual wall source. |
| Continuation | Fit the entire carried value | Subtract an undamped first-ballistic-hit reference at retained nodes and restore at ordinary queries. The mapped continuation uses only the outgoing residual. This handles a known sharp feature without fitting it repeatedly. |
| Wall slopes | Up to 96 nearest eligible nodes in a one-cell halo, laboratory coordinates, restricted quadratic | All eligible nodes in a 3 by 3 block. Rotate velocities into a common frame, use a complete cubic with mixed terms and a tricube spatial weight, and differentiate the frame. |
| Spatial mask | Exclude nodes more than ¼ cell behind the last-hit tangent | Retained in physical coordinates. Applying the rotated direction to unrotated positions changes eligibility. |
| Along-flight slope | Project onto the transport identity using delay and the slot collision increment | Retained in the common comparison. The proposed diffuse correction changes only the increment in this projection. |
| Collision order | Separate local fits of the stored increments on both sides | Specular uses a virtual collision at the wall with common draws. Diffuse uses the two fitted sides with an intercept-weight bound. |
| Tally, score, timing, silhouette and volume | Separate contributions to the first variation | Retained. The virtual tally and timing use a consistent next-move index. The diffuse silhouette uses its own guarded value fit. |

### Three polynomial fits that should be distinguished

1. **Collision value.** `cell:cubicv:adapt1.5:guard32:align0.9:both`. Centred, dimensionless coordinates use the cell widths and free-stream thermal standard deviation. In 2D3V the cumulative column counts are 1, 6, 14, 24. The quadratic adds the six velocity products and two pure spatial squares. The cubic adds ten velocity cubics. Use the cell mean normal for the sign split. The unsplit fit is available away from the surface, on an empty side or when the mean resultant of nonzero normals is below .9. Both wall laws use this policy. The suffix `both` describes the fallback. There is no global reflection symmetry constraint.
2. **Post-move wall slopes.** `cell:cubic:adapt1.5:guard32:pool1:slope32:weight_ridge`. Cumulative sizes 1, 6, 21, 56. The cubic requires at least 84 eligible nodes. The reference normal is the normalized sum of query frame normals in the cell. Rotate each node from its own normal into this frame. Reject opposing patches and apply a one-sided velocity test using the rotated hit direction. Hold the reference fixed when differentiating the query frame. The extra position chain-rule term is essential on a curved wall. Apply the parallel transport correction after returning to laboratory coordinates. Use only the two in-plane components for that projection.
3. **Diffuse silhouette value.** `cell:cubicv:adapt1.5:guard32:pool1`. Reconstruct the virtual alternative from the leaving population and retain the recorded continuation for the actual outcome. Use the difference between hitting and missing in a two-sided closest-approach band of half-width .03 m. Specular uses zero band.

The relative ridge is 10⁻⁸ on nonconstant terms. The wall slope fit scales it by total weight. The other two use the mean diagonal of the retained normal matrix. Adaptation first caps order by sample count. The value-leverage threshold of 32 then applies per query. Only the slope fit additionally limits summed derivative leverage in scaled coordinates to 32. The caps select a common order across components. The 32 in the driver’s `neighbors` argument is a separate setting. It does not truncate a pooled polynomial to 32 nodes.

### What the wall map computes

The nominal spline is used for forward impacts and replay. The virtual specular test uses the tangent condition u·n < 0 and distance < −(u·n)Δt. The fully diffuse test uses the nominal circle where a local wall distance is available. A virtual hit at time τ evaluates the continuation at the equivalent start x_w − τu⁺, with outgoing velocity and an explicit impact reward. The specular kernel reflects deterministically. The diffuse kernel samples a thermal velocity. Only the analytic reference replaces the outgoing velocity by its conditional mean. The 8 virtual collision partners and 16 wall partners do not represent 8 or 16 resamplings of every recorded diffuse event.

The reference ray intersects the 3 m disk. Its taper is one to radius 3.5 m and falls linearly to zero at 4 m. Both value columns use the predicted arrival time and stop at the capture end. The immediate mapped reward uses the next move's weights, zero after the last collision. The real tally remains weighted at its actual move. No exponential attenuation, protected pooled projection, even-velocity basis, endpoint rotation or future-hit classification is selected. The analytic flight reference assumes a convex disk and streamwise drag.

## Assembling a reported directional derivative

For one saved history and one control, the following is equivalent to the reported reduction. Use `wf_weight_along` for the common comparison. Use `trace_arrival` only for the named diffuse experiment. The fitted order term already has its sign from the hit-time pullback.

```python
def disk_derivative(row, control, variant="wf_weight_along"):
    c = row["controls"][control]
    t = c["terms"][variant]
    total = c["volume"] + sum(t[k] for k in (
        "pathwise_x", "pathwise_v", "pathwise_tally",
        "score", "timing", "silhouette",
    ))
    if row["diffuse"]:
        return total + t["order_alt"] + row["order_summary"]["shifts"]["direct1"][control]
    return total + t["order"]
```

* **Impact and score.** The tally differentiates the sampled impulse. The normal score uses the continuation after the hit, excluding that impulse. The diffuse score floors the outgoing normal speed at .01 times the full speed. The hit-time derivative uses .01 times the incident in-plane speed.
* **Time and order.** The delay backward and direct edge term use ten whole steps per window edge. The separate collision-order term uses a whole-step band at each step boundary. A delay changes the collision state from outgoing to incoming. The coefficient on the impact-time perturbation is (C⁻ − C⁺)/Δt, where C already estimates Δt times the adjoint collision operator.
* **Specular.** `order_form=wall` produces two alternatives. Select `order`. Evaluate the incident and outgoing collision increments at the impact point with 16 common virtual partners and scattering draws. Impose the immediate reflection-plus-reward relation on the value, which does not imply equality of the two collision increments.
* **Diffuse.** Select `order_alt` and add the `direct1` shift once. Each side uses up to 32 nearest eligible nodes in the impact cell, with distance weights 1/(1 + (d/d_max)²). The intercept weights move from the quadratic estimate toward the normalized weighted mean just enough to bound their Euclidean norm by one. This is a bound on the weight vector, not clipping the collision increment. The shift uses analytic disk displacements evaluated from the normal. Across the 320 diffuse histories in the signed, departure and trace cohorts the maximum absolute unguarded reconstruction discrepancy was 4.04 × 10⁻⁷ in the reported derivative units. This checks the projection arithmetic, not its physical bias. The adjustment is offline for these five controls and is absent from the optimizer's coefficient gradient.
* **Volume.** The weight on a positive cell volume perturbation is minus half the sum of the original slot collision increments in that cell over all steps, divided by gas volume. The half avoids double counting pairs. The smoothed volume derivative uses 32 by 32 midpoint samples per selected cell and a width of .015625 m. The separate membership estimator is off.

### Diffuse corrections in the coefficient gradient (2-D and 3-D)

Both corrections now run inside the shape VJP, so they act on every level-set coefficient and need no disk.

* **Bounded order fit** (`order_form="guard"`). The `direct1` rule is applied to the value weights of each hit's two fits (`field_query`, basis suffix `:bounded`). The resulting jump goes through the ordinary hit-time pullback. This replaces `order_alt` + `direct1` and the disk projection. The plain fit is returned as `order_alt`, so each run measures the change the bound makes.
* **Thin-layer source** (`wf_arrival`, `shape.arrival_gate`). Same rule as below. Gas depth is the impact cell's gas volume divided by the area of the cell face the wall faces (largest normal component). On square 2-D cells this is identical to the original gate. On a wall that is not fully diffuse the gate is zero and the variant equals `wf_weight_along`.

Synthetic checks are in `tests/test_diffuse_3d.py`. They cover the pullback of arbitrary per-hit jumps against its closed form on a disk and a sphere, the thin-layer derivative for walls facing each axis, and the bounded weights. These check the construction. Agreement with diffuse 3-D finite differences is untested (`leveldiffuse`).

**Particles per cell.** The collision backward fits each cell alone and needs 11 / 24 / 39 particles for a linear / quadratic / cubic fit in 3-D (9 / 21 / 36 in 2-D). Below that it loses most of the collision increment. Use about 48 per free-stream cell or more in 3-D.

### Diffuse candidate awaiting confirmation

The same thin-cell rule applies to M3 and hot M10. Let S be the stored slot increment and A the outgoing wall increment evaluated at the impact point with post-move cell partners. Replace S by S + g(A − S) **only in the along-flight position derivative**. The gate is defined in the [methods note](math/disk_methods.pdf) using the impact cell's gas volume. It is zero for thermal travel up to half the estimated gas depth and one when travel reaches that depth. It requires a single diffuse body hit, a surviving particle, a cut origin cell and at least two particles in both populations. Both stayers and crossings are eligible. The wall law, velocity derivative, actual collision backward, order and volume weights stay unchanged.

[Walltrace](WALLTRACE_LEVEL_RESULTS.md) found all five fresh arrival-cell projections within 1.96 SE of both central widths. This was selected from alternatives. A second estimate uses the slot mean from the three ensembles plus the paired correction. At .05 m the M3 and hot M10 radius gaps are −2.53 and −2.78 SE. At .025 m they are −1.81 and −.08 SE. These are correlated checks. Report both and reserve a general accuracy claim pending confirmation. Do not attribute the earlier successful optimizations to this correction.

## Reproduction and source map

| Question | Implementation |
|---|---|
| What was run? | [Manifest generator](../scratch/fitgate/profile_audit.py), [disk driver](../scratch/fitgate/reference_gate.py), [job matrix](../examples/mesh/cluster/study.py) |
| Which geometry and control? | [Forward deck](../examples/mesh/forward.py) and [nominal, levelset_coef, control_gradient](../examples/ensemble_mesh.py) |
| How do collision queries work? | [Cell fits](../jax_dsmc/cell_fit.py), [mapped_query, _substep and _partner_pass](../jax_dsmc/ensemble_device.py), [ballistic reference](../scratch/fitgate/circle_reference.py) |
| Where do wall terms enter? | [frame_gradients, along_flight, order_jump_wall, _gradient_step and volume_cotangent](../jax_dsmc/shape.py) |
| How are diffuse results reduced? | [Order probe](../scratch/fitgate/order_probe.py), [intercept weights](../scratch/fitgate/diffuse_order_replay.py), [disk projection](../scratch/fitgate/signed_order.py), [pooled comparison](../scratch/fitgate/trace_balance.py) |
| What do FDs measure? | [Switched FD driver](../scratch/fitgate/reference_fd.py), [restart](../scratch/fitgate/split_fd.py), [signed study](SIGNED_WALL_RESULTS.md) |

Run from the repository root. The manifest uses the solver's nominal controls. The plot scripts use the locally pulled fitgate results. Run the historical signed analysis before appending the departure pages if rebuilding the full derivative book.

```bash
export PYTHONPATH=.:scratch/fitgate OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
JAX_PLATFORMS=cpu python scratch/fitgate/profile_audit.py
python scratch/fitgate/signed_audit.py
python scratch/fitgate/departure_figures.py
python scratch/fitgate/departure_report.py --trace-source
python scratch/fitgate/trace_balance.py
python scratch/fitgate/value_figures.py
```

The signed drivers use seed labels beginning at 512 with key offset 32. Generate a single history by choosing one of the following commands. These are examples for a GPU checkout. The output directory keeps them separate from the archived study.

```bash
python scratch/fitgate/reference_gate.py --gate c10_spec --modes mapped_flight --signed-study --audit-slopes --seeds 512 513 --out /tmp/disk-replay
python scratch/fitgate/reference_gate.py --gate c10_diff_M3_kn02 --modes mapped_flight --signed-study --transfer --order-probe --trace-source --seeds 1088 1089 --out /tmp/disk-replay
python scratch/fitgate/reference_fd.py --gate c10_spec --signed-ladder --seeds 512 513 --out /tmp/disk-replay
```

Use shared-key covariance when comparing means. The nominal trajectories can diverge between capture and forward-only kernels even for the same key. Compare both signs, inspect the drag curves, and retain width uncertainty. A cosine on five controls depends on their scaling. It cannot establish correctness of an unrestricted topology gradient.
