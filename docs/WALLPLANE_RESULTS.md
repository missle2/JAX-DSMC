# Wallplane and wallprobe, 17 December 2026

All 58 mapped-flight adjoint rows are present, each with 12 estimators and zero stuck count. All three probes have unique seeds 0–127. The 56 short adjoint objectives match the earlier wallref objectives. Each 1000-step pilot matches the corresponding short objective for seed 0. M25 nominal objectives match the frozen-volume FD runs on shared seeds. Neither M3 velocity-only nor M0.32 composite nominal objectives reproduce any of the eight corresponding adjoint objectives. Compare those as ensemble averages. The M0.32 composite matches the earlier hm nominal on all 16 overlapping seeds at .05. Different nominal trajectories limit pathwise attribution.

## Matched estimates

300 steps, h = .05. FD has 128 seeds per direction. The original guarded column uses the corrected plane and trace-scaled ridge. Weight uses the same full cubic, guard, own collision source and impact-normal projection with weight-scaled ridge. Along changes only the direction of the spatial correction enforcing transport. The last column is along minus FD with one seed standard error from reference_report, allowing covariance on shared IDs. For M3 and M0.32 the independent SEs are .00187 and .000127. Neither changes the conclusion. The trials share data and are exploratory.

| Gate | Direction | Adj seeds | FD | Guarded | Weight | Along | Along gap ± SE |
|---|---|---:|---:|---:|---:|---:|---:|
| M25 spec | radius |16|3.76894|3.85656|3.75301|3.76444|−.00450 ± .02554|
| M25 spec | cos 2θ |16|−6.57213|−6.37465|−6.57883|−6.58525|−.01312 ± .03361|
| M10 spec | radius |8|.53593|.53761|.53744|.54171|+.00578 ± .00597|
| M10 spec | cos 2θ |8|−.89657|−.89529|−.89545|−.89572|+.00085 ± .00585|
| M10 diffuse | radius |16|.47812|.42900|.42900|.45874|−.01938 ± .01548|
| M10 diffuse | cos 2θ |16|−.55064|−.53743|−.53743|−.55280|−.00216 ± .01358|
| M3 Kn .2 | radius |8|.08491|.07819|.07819|.08804|+.00313 ± .00192|
| M0.32 | radius |8|.002438|.002787|.002787|.002733|+.000295 ± .000137|

The along estimator also passes the M10 specular nose and side checks at .10 (+.00090 ± .00613 and +.00675 ± .00575). Sine means are within two seed SEs of zero on all five short gates for weight and along. The plane correction alone shifts every guarded mean by less than .00041 in absolute units and by only +.0000012 on M0.32 radius. The regularization change has little impact outside M25. No M25 diffuse validation is in these groups.

### M25

Ridge shifts radius by −.10355 ± .00156 and mode 2 by −.20418 ± .00293. Both decrease on all 16 seeds. The full cubic weight estimates agree within 1.4 SE at .1, .05, .025 and .0125. The two smallest steps use the new whole-shape runs. At .025 the non-volume gaps against frozen FD are +.01126 ± .05810 and +.02062 ± .06089. The volume gaps against paired whole minus frozen are +.05445 ± .07811 and +.02584 ± .07221. At .0125 all four gaps are within 1.3 SE with larger uncertainty. This supports the wall regularization mechanism and leaves room for smaller collision-volume errors.

### M3 Kn .2

Changing only projection raises the full cubic total on all eight seeds, +.00984 ± .00141. Pathwise position moves .00431 to .01415. Pathwise velocity stays −.03872 ± .00073, consistent with the new velocity-only FD −.03940 ± .00607 at .0125 and −.04820 ± .01305 at .00625. Cubicv also remains plausible at −.03475 ± .00056. Its total .08560 agrees very well, but switching from cubicv to full cubic changes position by −.00344 and velocity by −.00396. The velocity probe cannot distinguish these slopes. The strongest controlled sensitivity is the spatial projection.

### M0.32 and finite time

All short estimators overshoot. Switching projection gives −.000054 ± .000101, positive on four of eight seeds. The new +.025 one-sided true response is .002350 ± .000442 and the composite .002884 ± .000477. True minus composite is −.000534 ± .000464 versus −.000487 ± .000253 at +.05. The paired change is −.000046 ± .000580. The shift contrast is +.000865 ± .000477 at .025 and +.000485 ± .000248 at .05. There is no evidence for deleting the shift. The volume contrast even changes sign. It includes interactions and cannot independently establish a volume error.

The switched FD change from 300 to 1000 is +.000432 ± .000149 at M0.32 and −.00857 ± .00229 at M3. Both are larger than the short full cubic gaps and point toward the short adjoint means. On the only long seed the along adjoint changes by −.000052 and −.01234 respectively. The corresponding weight changes are +.000132 and −.01178. For M0.32 the long along total .002875 nearly equals FD .002869, but that seed already gave .002927 at 300. The near match does not demonstrate correct time dependence. For M3 the long weight, along and cubicv totals are .06294, .07170 and .07715 against .07634. Replicate the lag contrasts on IDs 1–7 with the same end time before assigning the discrepancy to finite-time transport. No new long FD is required.

## Additional planar diagnostics

These are separate local experiments, absent from the cluster results. For a disk, write x relative to center, b for outgoing velocity, u and w for normal and tangent speeds, d for u clipped at the grazing floor and J for a quarter turn. The radius derivative has b' = Ω Jb and x' = 2 b/d + Ω Jx, Ω = −2w/(R d). The residual flight is included in x. Subtracting a constant-fit endpoint split removes the common −2T/d term, leaving the derivative along joint rotation. The joint FD turns x and b together with immediate tally fixed. It preserves distance to the analytic circle and speed. On M3 dumps the relative RMS velocity and position identity errors are .0029% and .00011%. The sampled level set is only approximately circular. Large rotations near grazing can cross several cell interfaces, so compare both steps.

The optional planar fits drop odd powers of v_z about zero. Use only for planar reflection-symmetric data and objectives. All keep the adapted orders, pooling, one-sided support, value and slope guards and weight-scaled ridge. Even_v keeps full even quadratic and velocity cubic terms. Even_shear adds cubic terms linear in position. Even_full keeps every even cubic.

On eight slim archives × 2048 sampled hits per gate, endpoint projection, relative to weight-scaled full cubic, even_full changes M3 radius by +.000005 ± .000591 and even_shear by +.003745 ± .001107. Momentum cancellation MAE worsens from 2.22% to 4.06% for even_shear. At M25 it worsens from 1.04% to 3.05%. M0.32 even_shear moves +.000217 ± .000168 on the different dt=.0001 archive. These checks use older costates and approximate frames. Retain full cubic as the control. The restricted fit has no general advantage.

For uniform arrival phase and constant per-hit order jump, the slip selector samples min(1,h/(u dt)) rather than the infinitesimal h/(u dt). At .05 and .025 it retains 57% and 76% of the linear weight for the archived M3 speeds, 69% and 84% for M0.32 speeds at the target dt. This is a toy for finite-step bias. The real jump depends on velocity and can have either sign. Do not rescale gradients by these fractions.

## Reproduction

Run in the project environment. The last two commands inside the loop are optional new pilot runs on 48 GB and 24 GB respectively. They have not been submitted. The existing submission groups are unchanged.

```sh
export PYTHONPATH=.
python scratch/fitgate/reference_report.py --out examples/mesh/results/fitgate/matched_plane > /tmp/plane.csv
python scratch/fitgate/shift_fd.py --gate c10_spec_M3_kn02 --route vonly --report
python scratch/fitgate/shift_fd.py --gate c10_spec_M032 --route loo25 --report
python scratch/fitgate/low_mach_checks.py
python scratch/fitgate/phase_probe.py
python scratch/fitgate/planar_probe.py c10_spec_M3_kn02 c03_spec_m2 c25_spec_m2
for g in c10_spec_M3_kn02 c10_spec_M032; do
    python scratch/fitgate/reference_gate.py --gate "$g" --modes mapped_flight --planar --seeds 0 4
    python scratch/fitgate/shift_fd.py --gate "$g" --route joint --seeds 0 8
done
python scratch/fitgate/reference_report.py --out examples/mesh/results/fitgate/planar > /tmp/planar.csv
```
