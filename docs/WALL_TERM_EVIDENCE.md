# What the wall validation suite can detect

[12-page figure book](../scratch/fitgate/figures/term_audit.pdf) · [Signed radius budget](../scratch/fitgate/figures/term_radius.png) · [10% perturbations](../scratch/fitgate/figures/term_sensitivity.png) · [Omissions](../scratch/fitgate/figures/term_omissions.png) · [All matched comparisons](../scratch/fitgate/figures/term_checks.csv)

## Suggested claim

The tests exercise distinct balances of direct momentum transfer, continuation derivatives, collision terms and changes in the set of wall hits. Removing each of seven contributions individually produces a discrepancy exceeding three estimated standard errors on at least one previously compatible case and control at both moderate FD widths. The timing term is weakly constrained by these drag comparisons. The checks support the presence and approximate scale of the major contributions. They leave room for smaller systematic errors, compensating errors and errors specific to a flow regime.

### How to read the evidence

The [signed FD data](SIGNED_WALL_RESULTS.md) compare switched drag over a finite capture. The two M0.32 panels use the factorial radius FD only. All nine panels use mapped flight and wf_weight_along with the virtual wall order for specular and direct1 for diffuse. Membership is disabled. The script checks the sum of the eight terms for each seed against the archived estimator. The direct tally differentiates the immediate impulse at fixed hit membership. Position and velocity propagate changes to future rewards. The normal score handles the diffuse emission law. Silhouette accounts for converting misses to hits, timing for reward window crossings, order for wall versus collision sequencing, and volume for collision rate changes in cut cells.

* The radius figure divides by the signed total. A term above 100% indicates cancellation. The detailed panels show unnormalized means with ±1.96 seed SE as a scale indicator. Errors in a sum use the variance of the sum.
* The 10% figure reports absolute mean contribution times .1 divided by the baseline gap SE, maximized over even controls. This is the response of the comparison to a single scale error. It is neither a power calculation nor a confidence bound on the coefficient.
* The omission figure recomputes the gap and its SE after subtracting a term from each seed. For each term require the original gaps within two SE at both .05 and .025, and the modified gaps of the same sign. Show the example with largest smaller absolute standardized gap. Exclude the uncertain 1000-step M10 specular case and the symmetry null. Maxima are descriptive, selected after seeing the data. Widths and directions share seeds. Shared seed labels contribute covariance even when the nominal objectives do not reproduce bitwise. Eight adjoint seeds give particularly uncertain SEs.
* Omitting the normal score gives 6.64 and 3.69 SE at hot M10 cosine. A 10% change moves no .05 comparison by more than .53 SE. Even the full timing omission gives just 1.34 and 1.02 SE in the selected example. The diffuse silhouette and specular direct tally have far stronger coverage. Specular collision order is weakly tested separately from diffuse order. Removing a final contribution leaves the backward history fixed. An error inside the recursion can change several contributions together.

## Subsonic specular drag

In units of 1e−6, the 300-step radius response is 2934 direct + 496 position − 387 velocity − 22 timing + 84 order − 373 volume, about 2733 overall. The signed sum of all terms except the tally is small despite several corrections comparable to the 295 gap at .05. On eight shared seeds the tally and timing agree between horizons to roundoff. The 1000 minus 300 change is +92.8 ±30.5 from position, −23.1 ±12.0 velocity, +4.5 order and +1.0 volume. The paired total is +75.2 ±29.0.

Reducing the direct tally by 10% brings the short M0.32 radius gap to +1.4 ±136 in those units. The same change gives −355 ±118 at 1000 and moves the M3, M10 (300) and M25 specular radius gaps to −5.7, −8.0 and −6.7 SE. This disfavors a universal direct tally scale error. A velocity distribution dependent error remains possible.

The disk test uses 24 incident orientations, unit speed and mass, and the solver's level-set hit and normal. For fixed physical impact parameter pR and incident unit vector e, write n = −sqrt(1−p²)e + p t. Differentiate 2(e·n)n_x with dp/dR = −p/R. On 2424 rays with incidence cosine above .1 and 48 near .02 the relative L2 errors against the ideal disk are 2.34e−5 and 4.06e−5. Against centered FD of the same level set they are 2.47e−10 and 3.47e−7. Reverse and forward contractions agree. This isolates geometry and impulse for fixed hits above the .01 floor. It leaves membership, near-tangent truncation, normalization and moving gas populations to other tests.

The timing test uses the actual drag jump and timing cotangent on a plane. Translation advances each hit by half the displacement at speed two. For a [1,3] window, impulse four and arrival flux 1, t or t², exact derivatives are 0, 4 and 16. One- and ten-step bands at dt=.01 reproduce the first two. The quadratic gives 15.96 and 15.60, exactly the predicted one-sided averaging error. This tests signs and normalization and demonstrates a possible transient bias.

The signed switch interaction is (both − early − late + nominal) divided by the signed displacement. At .05 the positive and negative sides give +501 ±362 and +594 ±328 in units of 1e−6. For a smooth two-parameter response a mixed quadratic gives opposite signs and cancels centrally. The half-difference is −47 ±277. The observed central signal is +548 ±205. Across all three widths the central data accommodate a constant, linear or quadratic decay model (approximate residual p = .89, .66, .48). Nominal segmentation was exact. The pulse runner carries collision state across segments and projects covered particles on expansion. Nominal agreement cannot test that projection.

First vary the switch independently. From the same warmed state and keys save per-step tally, projected and discarded counts. Compare the existing projection with a mirror displacement of the covered shell, preserving velocities and particle count. Both move O(h) particles O(h) under bounded density, so differences should be second order in the objective for a smooth continuation. Compare their paired interaction and late-only response at .05 and .025. Also record the last 300 contributions inside the full backward and compare with the separate short run on the same history. If the response depends on remapping, resolve the switched objective before altering transport. If it persists, prioritize the position response and the near-wall distribution at the start of the tally. The 1000-step agreement at .05 alone cannot validate the short derivative.

## Are hot M10 and M3 diffuse related?

For disk angle θ the five displacement controls at the nose are q = (1,1,0,1,0). A local displacement error there gives a residual proportional to q. Rear = cosine + side − nose and shoulders = radius − cosine − 2 side give the other two even regions with nose and side. They represent the positive-x half of cos⁴θ and 2 cos²θ sin²θ. These are linear combinations of responses and only become independent shape derivatives in the small-step limit.

Fit a single amplitude to adjoint minus FD by inverse seed covariance across the five controls. At .05 the M3 amplitude is −.00884 ±.00249 and hot M10 is −.01150 ±.00484. Approximate residual p values with four degrees of freedom are .58 and .18. With quadratic central extrapolation the amplitudes are −.00807 ±.00250 and −.01172 ±.00509. The hot shoulder residual is −.0343 ±.0176 on extrapolation. Localization remains a hypothesis. At M3 the nose position term alone is −.02585, and substituting the virtual wall outgoing source moves it +.01390. The analogous hot shift is +.01317. A global substitution overshoots M25. The order substitution produces a strong side response.

The disk touches x=2 at the nose. In the two adjacent half-meter cells the gas thickness ranges from zero to .042 m. With thermal normal speed Rayleigh with scale sqrt(kT_wall/m), mean full-step normal travel is .0249 m at M3, .0143 at hot M10, .00748 at cold M10 and .00299 at M25. For a uniform incident beam, diffuse outgoing velocities and uniform residual phase, predicted fractions crossing x=2 from this strip are 49.3%, 37.5%, 27.2% and 17.2%. Eight earlier 600-step dumps per available case give 37.7%, 27.1% and 16.8% for the latter three. M3 has no equivalent hit archive. The separate eight-seed order traces show outgoing raw gain above one on 71%, 34% and 18% of tip hits at M3, hot M10 and M25. This directly measures where the guard intervenes.

For a one-dimensional outward normal ray of speed b, incident speed u, uniform residual phase and reward rate A until the next cell face at distance d, the expected sum of discrete kicks is A(d−s)/b under translation s. Order contributes A/u. The endpoint translation is 1+b/u. The wall source predicts A/u − (1/u+1/b)A = −A/b. The slot source instead samples A min(1,d/(b dt)) on average. With A=−1, b=1, u=2, dt=1 the exact derivative is 1 and the slot estimates at d=.25,.75,1.25 are −.125,.625,1. This illustrates how a step across a cell boundary can cause the observed sign given the corresponding source contrast. Changing the contrast reverses the bias. A separate unit-jump toy gives nearly identical radius, cosine and nose responses and negligible side and sine. Its derivative per unit jump actually grows at lower emission speeds. Crossing frequency alone cannot establish a common cause.

For a stationary field the phase average of b·∇V(x+τb) over 0≤τ≤dt equals [V(x+dt b)−V(x)]/dt, including jumps in a weak derivative. This motivates testing the finite wall increment under uniform phase. The present virtual wall estimator also changes how the increment is evaluated. On the next mapped-flight replay, evaluate the same virtual outgoing operator at both hit and endpoint, retain the slot estimate as a control and report the paired difference by face crossing, phase and angle. Separate geometry from operator changes. Repeat nose FD and adjoint with the same shifted geometry. Existing offset runs probe only the flank, which vanishes at the nose. Avoid adding a membership correction on top of a flight projection without checking double counting.

For the sine null, reflection gives equal expected objectives at ±h and hence zero central response. One-sided responses can be equal and opposite at finite h. Their increasing scatter alone is insufficient evidence of bias.

## Reproduce locally

Run from the repository root with the JAX environment active and local result archives available.

```bash
export PYTHONPATH=.:scratch/fitgate OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg JAX_PLATFORMS=cpu
python scratch/fitgate/term_audit.py
python scratch/fitgate/tally_disk.py
python scratch/fitgate/timing_beam.py
python scratch/fitgate/nose_audit.py
```
