# Completed signed wall derivative study

See the [latest results and follow-up](WALLTRACE_LEVEL_RESULTS.md) and [signed objective plots](../scratch/fitgate/figures/signed_values.pdf).

[Updated plot book](../scratch/fitgate/figures/signed_study.pdf) · [All 35 sensitivities](../scratch/fitgate/figures/sensitivity_table.md) · [Signed estimates and uncertainty by width](../scratch/fitgate/figures/signed_comparisons.csv) · [Diffuse alternatives](../scratch/fitgate/figures/wall_sources.csv) · [Subsonic pulse table](../scratch/fitgate/figures/subsonic.csv)

See the [new diffuse results](DEPARTURE_RESULTS.md) on pages 12–15. The tables below describe the original cohort.

The original pull contains 448 signed FD seeds, 176 companion adjoints and 128 common-segment M0.32 seeds. All seven ensembles have the scheduled IDs. Each signed FD seed has five shape perturbations at four widths and both signs. The FD target is the expected switched drag response over the specified capture, with the nominal warm state and push-out at the switch. A stationary sensitivity after re-equilibration is a different question. The comparison uses mapped flight, weight-scaled cubic slopes, the slot source and direct1 for diffuse order. No solver changes were made for this analysis.

## What the steps resolve

Keep the preselected central .05 m estimate as the finite-step comparison. Report .10 and .025 alongside it. The .0125 result generally measures the sampling floor. The median ratio of central standard errors at .0125 versus .05 is 4.00. No central change from .10 to .05 exceeds two paired SEs. Five of the remaining 70 adjacent changes exceed 1.96 SEs. There is insufficient evidence to assign a common numerical convergence order.

For the four widths from largest to smallest, 16, 6, 4 and 1 of 35 forward-minus-backward differences exceed 1.96 SEs. The split is allowed to be linear in h under smooth curvature. For example M25 diffuse cosine splits by +.716, +.576, +.608 and −.424 with SEs .078, .152, .323 and .639. This is too noisy to establish a common one-sided limit at useful precision. The forward and backward estimates reuse the nominal objective with opposite signs. Their average is the central estimate exactly. Symmetry makes sine a useful null control, including M10 long where the .025 sine FD is +.03891 ± .0159 and the other three widths are compatible with zero.

For each seed fit C(h) = b + a h² and separately C(h) = b + a h, weighting squared residuals by h². This is equivalent to fitting the odd objective increment with equal weight per width. Both limits use only FD data. Sampling SEs come from the seed-level intercepts and retain covariance across widths. They exclude functional-form error. The CSV includes exploratory Hotelling tests for central quadratic and split linear-through-zero behavior, using the covariance of the residual contrasts. None of the 35 central quadratic fits fails at .05 individually. This cannot distinguish quadratic convergence from noise. A two-width five-point derivative multiplies SE by a median 1.34 over the finer central result. There is no clear case for using it as the sole reference.

## Adjoint comparison

At .05, a centered bootstrap of the maximum standardized error over all 35 gaps uses 10,000 resamples, stratified by common seed availability, with a 95% cutoff of 3.15. Only the three M3 diffuse discrepancies below exceed that cutoff. This simultaneous screen applies to .05 only. It is approximate, particularly in the eight-seed adjoint arms. The listed SEs use the sample covariance on shared keys and independent contributions from unmatched keys. Nominal objectives reproduce on 16/16 keys at each M10 specular horizon, 8/8 M25 specular, 19/32 hot M10, and none at M3 or M25 diffuse. Matching labels preserve possible correlation without assuming identical trajectories. Treating the ensembles as independent also puts the three M3 diffuse discrepancies above 3 SEs individually.

| Flow | Relative five-control error at .05 | Cosine similarity | Interpretation |
|---|---:|---:|---|
| M3 Kn .2 diffuse | 9.45% | .99573 | Deficit in the nose-weighted response |
| Hot M10 diffuse | 3.54% | .99937 | Radius low across reference choices |
| M25 diffuse | 1.13% | .99994 | Compatible central estimates, limited precision and large even response |
| M3 Kn .2 specular | 4.27% | .99953 | Nose is marginal, globals compatible |
| M10 specular 300 | .97% | .99995 | All five compatible at .05 |
| M10 specular 1000 | 3.58% | .99992 | Repeated cosine discrepancy at moderate widths, limit uncertain |
| M25 specular | 1.22% | .99993 | All five compatible at .05 |

The vector metrics use the original control coordinates. They depend on basis and scaling. They do not establish agreement on a high-dimensional topology gradient.

* **M3 diffuse.** Radius, cosine and nose gaps are −.01038 ± .00321, −.00940 ± .00279 and −.00882 ± .00264. Side is +.00218 ± .00162. Radius plus cosine gives −.01978 ± .00547, while their difference gives −.00098 ± .00250. The sum stays low under both fitted limits. The nose central FD moves from −.01773 at .05 to −.02418 at .025 and −.02530 at .0125. Its exact limiting discrepancy is less secure. These are correlated projections of a spatial pattern. The two global derivatives are well enough determined to challenge the adjoint.
* **Hot M10 diffuse.** Radius is .46055 ± .00537 against .48491 ± .0069. Both fitted limits are about .485. Pooling disjoint old and new switched .05 FD keys gives .48916 ± .00494 and a gap of −.02862 ± .00703. This supports a persistent deficit even though the new .05 gap alone misses the joint threshold. The cosine and bump directions have no similarly strong discrepancy.
* **M10 specular.** The 1000-step cosine FD sequence is −.80186, −.79908, −.83775, −.84374. Its SEs are .0045, .0094, .0161, .0378. The adjoint gives −.82862 ± .0041. The moderate widths reproduce the older discrepancy. Combining earlier and new disjoint .05 FD keys gives −.80244 ± .00499 and an adjoint gap of −.02618 ± .00638. The quadratic and linear fits give −.81256 and −.81996. The paired 1000-minus-300 cosine gap is −.02264 ± .00612 at .10 and −.03438 ± .01365 at .05. Sufficiently precise fine widths could change the conclusion. The 300-step result alone is strong.
* **M3 specular.** The nose gap is −.00599 ± .00238 at .05. Both fitted limits leave a roughly two-SE discrepancy. Replicate before diagnosing a defect.
* **M25.** Both wall laws pass the primary central screen. The diffuse radius and cosine gaps are +.00963 ± .11117 and −.02234 ± .09816. The small point error does not imply sub-percent validation.
* **M0.32 specular.** All segmented nominal runs reproduce the unsegmented tally history with zero nominal particles covered. At .05 the early, late and full responses are −.000116 ± .000126, .002438 ± .000100 and .002869 ± .000103. The corresponding earlier adjoints are .000075, .002733 and .002808. The interaction is +.000548 ± .000205, +.000401 ± .000358 and +.000803 ± .000809 at .05, .025 and .0125. This common-restart check reuses earlier seeds. It rules out nominal segmentation drift in these runs. The first-order additivity test remains unresolved. Roughly 470 particles are covered on expansion at .05, 230 at .025 and 116 at .0125. Push-out and finite-amplitude nonlinear response are plausible contributors.

## Implications for the wall formulation

The direct1 guard reduces the single-seed RMS error against the .05 global FD vector from 180% to 20% at M3, 11.18% to 6.34% at hot M10, and 15.46% to 14.33% at M25. The remaining systematic error deserves separate treatment.

Using the wall outgoing source only brings the three M3 gaps to +.00545, +.00480 and +.00508 and the hot radius gap to −.01185. It also moves M25 diffuse radius to +.34594 ± .12421. Replacing the order term produces a positive side error in all three diffuse gates. At M3, changing both gives a side gap around +.0133 even though the guarded side gap was +.0022. This independently supports the [previous flank diagnosis](DISCRETE_WALL_SOURCE.md). Preserve direct1 for comparisons and test the outgoing source at the nose independently of the incoming collision jump at the sides.

## Efficient next measurements

At the observed variance, matching the precision of .05 with .025 generally requires four times the seeds, and .0125 about sixteen times. Rerun .025 with .05 on the same keys for the M10 long cosine and the diffuse M3 nose, radius and cosine. About 660 total .025 M10 cosine seeds target SE .005, and 450 M3 radius seeds target .0015. These are pilot estimates based on the observed SDs. Use the same keys across the two M10 horizons if testing the delayed contribution. Focus additional hot M10 .025 seeds on radius. Add .0125 only if .025 shows a resolved shift. Avoid another global reduction of h until the leading drift is identified.

Reproduce the plot book and tables from the repository root with NumPy, SciPy, Matplotlib and PyMuPDF available.

```bash
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg python scratch/fitgate/signed_audit.py
```
