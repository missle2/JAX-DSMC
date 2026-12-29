# Diffuse outgoing slope after a collision

See the [physical replay and successive-return results](DIFFUSE_SUCCESSIVE_RETURNS.md) for the tests on saved drag adjoints.

The [order inconsistency](DIFFUSE_SPATIAL_RESPONSE.md) remains a diagnostic. Changing both order limits has the wrong polar sign. All the tests below leave order and the production solver unchanged.

## What the forward imposes

A particle leaves a plane with thermal velocity v. At distance d it scatters once against a fixed beam b. We follow the tagged particle and measure its next streamwise wall impulse if it returns within H. This isolates one contribution to the continuation. The partner, losses, changes to collision probability and multiple scattering are outside this payoff.

For equal masses the scattered normal velocity is m + r t, where m = (v_n+b_n)/2, r = |v−b|/2, and t is the cosine of the scattered relative velocity to the wall normal. A return requires t < (−d/H−m)/r. The moving upper limit gives the exact normal derivative by evaluating the angular integrand at the limit and multiplying by −1/(r H). Outside the support the derivative is zero. Translation along the plane leaves the payoff invariant at fixed lab velocity.

At d = H(r−m) the set of returning angles disappears. A polynomial shared by nodes on both sides has to represent the change in slope. The ballistic flight reference of a leaving particle on this plane is zero. Even perfect treatment of that reference leaves the collision-induced return.

With exact along-flight derivative supplied, the error that survives projection is (I−vvᵀ/|v|²) times the raw slope error, using the spatial components of v. A purely normal error e therefore generates a tangential error −e v_n v_t/|v|². Diffuse emission populates oblique, low speed directions even at a head-on impact. The mathematical projection also acts on specular states. The present tests establish no specular correction.

## Isolation

In the isotropic-scattering normal-impulse control, the local branch of the value is quadratic in distance at fixed v. Continue that quadratic past the physical cutoff **only on fit nodes**. Assertions verify that every query value stays unchanged and that central differences of the physical payoff recover the analytic slope. With 512 nodes per block the 2D normal-incidence raw normal RMS error falls from 3.624 to .086 and projected tangent RMS from 1.333 to .023. In 3D oblique flow they fall from 3.399 to .168 and .985 to .050. Fitting just the wall trace as a function of velocity yields negligible spatial bias. Reducing the fit width alone sometimes worsens signed errors at 192 nodes.

The VSS test uses alpha 1.4, the angular law of the forward scatter, and mean diffuse impulse projected onto the beam. Angular integration agreed within .0015 with independent 512² midpoint samples through the solver's scatter for six cases. The position derivative is contracted with (v−b)/|b_n|. Errors below are signed means divided by the magnitude of the exact mean of **this contribution**, with identical draws, solver weighted cubic query fit and an exact transport source. They cannot be added to the physical gradient.

| One move, H=.025 | Raw fit plus transport | With angular reference |
|---|---:|---:|
| 2D normal | −.689 | −.001 |
| 2D oblique | +.360 | −.006 |
| 3D normal | −1.060 | −.002 |
| 3D oblique | +.297 | −.007 |

The experimental reference integrates the first three Legendre terms of the VSS angular density over the allowed cap. The coefficients use 1, (α−1)/(α+1) and (α−1)(α−2)/((α+1)(α+2)). Subtract its value on nodes, fit the residual, and restore its analytical gradient before applying transport. The angular integral of this polynomial approximation needs two polar points and two azimuthal projections. No measured FD is used to set its magnitude.

### Dump support

Take paired positions and velocities from seed 0 near the nose and near cos(incidence)=.1, flatten into wall coordinates, and sample 24 blocks of 32 hit queries plus 480 bulk nodes. Use each case's time step, thermal speed and Mach number. Beam, planar collision, observation window and payoff remain manufactured. The signs survive the change in node support.

| Disk | Nose before → after | Side before → after |
|---|---:|---:|
| Hot | −.416 → −.004 | +.442 → −.005 |
| M25 | −2.511 → +.003 | +.188 → −.005 |
| Kn 10 | −.839 → −.001 | +.340 → −.007 |

The large conditional Kn 10 bias illustrates why collision probability matters. The test forces one collision. In the actual archived sources the collision part of the projected side slide is +.0082 ± .0010 hot and +.0008 ± .0004 Kn 10 in R/J units. These contributions are not errors.

### A falsification test

The sign reverses at H=.08 for normal incidence. For equal weights on observing 1, 2, 4 or 8 more moves at dt=.025, the 3D normal error is −.845. Subtracting a full one-move reference changes it to +1.629. Matching the observation mixture gives +.004. The corresponding oblique errors are +.164, −.486 and −.003. This is a sensitivity test with a chosen horizon distribution. Simply adding a first-return term to production would be unsafe. A hit just missing the first move may pay almost the same reward in the next one.

A useful production candidate must weight successive return intervals with the actual backward reward window, attenuation and post-hit continuation. For a distribution of outgoing angles the coefficient of a cumulative cap through move k is the difference between the continuation weights for returns in k and k+1. Equal adjacent weights cancel the internal cutoff. A direct test would measure those differences with the same partner and scattering draws on the two sides of the return-time boundary, before paying for full histories.

## Actual archived continuations

For the hot disk I replayed the weighted wall-frame slope every twelfth captured step on eight dumps, varying the offset by seed. This uses the archived adjoint values, slot sources and hit Jacobians. It omits the thin-cell source blend and cannot recreate nodes outside the saved strip. The slide diagnostic compares fitted tangential displacement against a 12-harmonic derivative of the conditional mean hit value with the diffuse rotation score removed. Pooling time and impact phase is an approximation.

Keep the transport identity exact and change only the correction direction from v to v_n n + ε² v_t. At ε=1 the side slide discrepancy is +.0079 ± .0051. At ε=.25 it is +.0050 ± .0027. The paired change in the full position contribution at .25 is −.0115 ± .0057 on side and +.0067 ± .0149 on nose. At zero it is −.0221 ± .0122 on side and +.0261 ± .0309 on nose, with high variance from the division by v_n. The paired result suggests some leverage. It neither identifies the return mechanism in the full adjoint nor explains the entire +.052 hot side gap. Leave the default projection unchanged.

## Reproduction

Run from the repository root with the JAX environment active. The dump probes expect /mnt/c/fitlab_incoming.

```bash
export PYTHONPATH=.:scratch/fitgate:scratch/flank JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
python scratch/flank/return_slope.py
python scratch/flank/return_vss.py
python -c 'import return_vss as r; r.test(2,h=.025,mixed=True); r.test(3,h=.025,mixed=True)'
python scratch/flank/return_dump.py c10_hot_m2 c25_diff_m2 c10_diff_kn10_m2
python scratch/flank/slide_source.py c10_hot_m2 c25_diff_m2 c10_diff_kn10_m2
python scratch/flank/transport_slide.py c10_hot_m2 12
```
