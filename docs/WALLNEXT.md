# Wallnext validation

Run on Alpine from the synced repository, including scratch/fitgate and jax_dsmc changes. Keep the previous matched_plane results and switched FD archive for analysis.

```bash
bash examples/mesh/cluster/submit_curc.sh wallnext wallnextfd
```

The launcher pins wallnext to 48 GB RTX slices and wallnextfd to 24 GB. It requests 24 hours per shard. All jobs can run independently. For a partial launch, ONLY='^adj_long_' selects long captures, ONLY='^(adj|fd)_joint_' selects the joint experiment and ONLY='^(adj|fd)_diff_' selects diffuse transfers. Clear ONLY for the full matrix.

| Experiment | Adjoint seeds | Forward FD seeds | Adjoint jobs | FD jobs |
|---|---:|---:|---:|---:|
| M3 Kn .2 and M0.32 specular 1000 steps | 1–7 each | reused | 4 | 0 |
| M10 specular 1000 steps | 0–7 | reused | 2 | 0 |
| M3 Kn .2 and M0.32 specular joint rotation | 8 each | 128 each | 4 | 16 |
| M25 diffuse Kn .5 | 8 | 32 | 4 | 8 |
| M10 diffuse Kn .5, 1000 K | 8 | 64 | 2 | 8 |
| M10 diffuse Kn 2 | 8 | 64 | 2 | 8 |
| M3 diffuse Kn .2 | 8 | 64 | 2 | 8 |
| M0.32 diffuse Kn .5 | 8 | 128 | 2 | 16 |
| Total | 78 new | 608 | 22 | 64 |

The primary estimator is wf_weight_along. Keep wf_weight, wf_weight_v and the lab along-flight comparison to diagnose failures. No even basis is requested. Evenness in v_z would require invariance of the physics and objective to flipping out-of-plane velocity. Arbitrary planar outlines can respect that symmetry. A spanwise drift, moving wall with a spanwise velocity or a spanwise momentum objective could violate it. The disk rotation identity and analytic flight reference themselves are geometry-specific validation tools.

## Data and interpretation

* Long captures retain the same final time and tally window as their short counterparts. The low-Mach seed 0 pilots already exist. The earlier M10 wallref runs lack the latest estimator, so all eight M10 seeds are new. The report computes within-seed 1000 minus 300 changes for adjoint and FD separately after checking paired nominal adjoint objectives. Compare radius_lag and mode2_lag with zero gap. The original switched low-Mach FD trajectories have not been shown identical to the adjoint ones.
* Joint rotation is a 300-step diagnostic. The new short adjoint replays supply a missing constant-fit control, which uses the same timing and collision source. Subtracting it removes the common transport response and all direct terms. Compare the residual to the central joint FD at .0125 and .00625. Rotating position and velocity together at fixed immediate impulse measures the angular response. See [derivation](WALLPLANE_RESULTS.md). The joint FD uses the full nominal warmup and checks its replay. Results go to the joint directory for the adjoints and joint_* JSONL files for the FD.
* The five diffuse transfers use 300 steps and 200 tally steps with 273.15 K walls unless specified. Each FD seed shares one nominal warmup across radius and cos 2θ at ±.05 and ±.1. The adjoints also include the sine control. The hot and rarefied M10 cases isolate temperature and Kn relative to the [existing cold M10 comparison](WALLPLANE_RESULTS.md). Low-Mach gates use the specular partners' time steps. The M25 gate retains 600,000 slots and starts at 2200 attempts based on archived peaks near 1500. Its smaller sample and the GPU memory fit of the latest solver remain unverified. M25 is split into smaller jobs for that reason.
* These are drag sensitivities. Heat loads, partial accommodation, different shapes and convergence to steady state are outside this matrix. Use the gaps and their uncertainty at both FD steps. Single-digit adjoint counts can leave wide intervals.

After pulling results, run from the repository root.

```bash
export PYTHONPATH=.
python scratch/fitgate/reference_report.py --out examples/mesh/results/fitgate/matched_plane > /tmp/wallnext.csv
python scratch/fitgate/reference_report.py --out examples/mesh/results/fitgate/joint > /tmp/walljoint.csv
```

Check n and nfd before interpreting gaps. Expected long adjoint n is eight after inclusion of the two pilots. The joint control column is labeled joint. Reffds for diffuse transfers live in matched and are loaded automatically. Historical hm objective mismatches are skipped in archive comparisons.

## Diffuse screening before submission

The standard collision reconstruction splits the particles by the sign of velocity against the cell mean normal on both kinds of body. The cell fit can fall back to a combined field for an empty side, poorly aligned normals or no nearby surface. The framed slope query is one-sided. This is separate from deciding how to compute the collision-order jump when a hit moves across a time-step boundary.

* Specular reflection approaches the identity at grazing incidence. Its joint wall estimator evaluates both increments using a common continuation through the reflection map.
* A diffuse hit can change momentum by a finite amount at grazing. For every diffuse total use the separately fitted incoming and outgoing increments in order_alt. The driver requests order_form="wall" to retain **both** estimates and the outgoing wall source. The report's diffuse_order_effect is wall minus fitted order. On the 16 matched M10 cold seeds it is +.02198 ± .01209 for radius and −.06464 ± .01051 for cos 2θ. Substitution into wf_weight_along would give .48072 and −.61744 against FD .47812 and −.55064 at .05. This is a post hoc contrast, not an independent validation.
* The primary estimator stays wf_weight_along. The transfer batch replaces the specular-motivated endpoint projection comparisons with wf_weight_wall and wf_weight_along_wall. These diagnostics change only the source used for the spatial transport correction, from the particle's collision increment to the outgoing increment at the wall. They retain the same fitted order, guarded full cubic, weight-scaled regularization and silhouette fit. Compare normal_source_effect and along_source_effect without another forward run. The specular jobs retain their original matrix.
* The analytic circle map handles crossings for diffuse jobs. The first-flight reference uses the expected immediate thermal impulse. Virtual hits actually sample the thermal kernel. The outgoing sample is frozen for the continuation derivative, with the normal score applied to the post-hit value and the immediate momentum tally differentiated directly. Keep the silhouette term. The mean M10 diffuse radius silhouette contribution is +.41719 on the latest 16 seeds. The direct velocity contribution is zero.
* Building all five forward configurations verified full accommodation, zero wall drift, temperatures, time steps and particle weights against the flight reference. The analytic mean outgoing normal speeds are 298.91 and 571.93 m/s. Archived M10 cold and hot hits averaged 298.56 and 571.09 m/s over the first four seeds. Tests cover both temperatures, the nonzero grazing jump, the normal score for a linear momentum continuation, and retention of distinct sided traces.
* A cell mean normal can classify a grazing thermal sample differently from its local impact normal. As a geometry proxy, replacing the impact normal by the radial direction at the endpoint cell center changes the sign on about .04–.06% of archived outgoing hits over the first four seeds of c10_diff_m2, c10_hot_m2, c25_diff_m2, c03_diff_m2 and c10_diff_kn10_m2. These are not actual fit routing rates or bounds on the derivative error. Keep the guards and check sensitivity to the transport source before drawing conclusions about low-speed or grazing errors.
