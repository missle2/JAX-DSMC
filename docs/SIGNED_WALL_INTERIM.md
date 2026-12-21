# Fresh diffuse adjoints and historical finite differences

This pull contains 64/64 M3 Kn .2, 32/32 hot M10 and 12/32 M25 diffuse adjoints. No fresh specular adjoints or four-width signed FD rows were present. The repeat wallscalefd submissions skipped previously completed rows. Run the [signed studies](SIGNED_WALL_CHECKS.md) for the new references. From the repository root, `PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python scratch/fitgate/interim_signed.py` regenerates the [plot book](../scratch/fitgate/figures/interim/all_plots.pdf) and [comparison table](../scratch/fitgate/figures/interim/comparisons.csv) with the locally available diffuse adjoints. Matplotlib and PyMuPDF are required. The comparison uses the archived wallnextfd endpoints and wallfocus flank FDs, which have disjoint keys from the fresh adjoints. The other plots provide historical context only.

## Primary readout

Direct cap 1 uses the same order stencils on both sides, with separate coefficient limits. The projection residual against the raw level-set calculation is under 4.1e−7 across the fresh rows. Uncertainties below are one standard error. Use the preselected .05 m central secant as a finite-step benchmark and compare with .10 m as a sensitivity check. Neither width establishes the zero-step derivative.

| Gate | Gap in radius at .05 | Gap in cosine at .05 | Direct flank gap at .025 |
|---|---:|---:|---:|
| M3 | −.00425 ± .00347 | −.00857 ± .00284 | −.00301 ± .00316 |
| Hot M10 | −.03287 ± .00891 | −.00295 ± .00771 | +.00477 ± .01546 |
| M25 | −.08866 ± .14862 | +.01180 ± .14256 | −.03252 ± .14416 |

The flank displacement has peak amplitude 2h. Its direct FD approaches the radius-minus-cosine response in the linear limit. The two independent paths do not have to agree at finite width. For M3, the summed radius and cosine gap is −.01282 ± .00556 at .05 and −.01586 ± .00477 at .10. The corresponding hot M10 gaps are −.03582 ± .01196 and −.03851 ± .00837. This combination weights the stagnation and rear regions. It cannot distinguish nose from rear. Compare the direct nose bump and side bump in the signed study before localizing the discrepancy.

For the six radius and cosine checks, normalize the discrepancy in predicted change by the RMS of the endpoint SDs of a single forward realization. The maximum absolute ratio is .302, with approximate simultaneous 95% bootstrap upper .812. For the twelve one-sided predictions including curvature these figures are .551 and 1.243. The centered bootstrap uses 5,000 resamples, retaining shared seed IDs within each ensemble across directions and cases. This is an interim practical screen, subject to the small M25 sample. It does not cover all five directions, repeated forward averages or extrapolation to zero width.

## Guard and position

Relative error of the two-component ensemble mean at .05 falls from 14.23% to 6.53% at M3, 5.45% to 4.47% at hot M10 and 3.64% to 1.89% at M25. The corresponding single-seed RMS errors are 184.4% to 19.3%, 11.35% to 6.74%, and 13.29% to 13.66%. Guarded radius order-term SDs fall from .1923 to .0179, .0460 to .0118 and .2875 to .1591. The M25 position term alone has SD .5033. Covariance between terms matters. Lower order-term noise alone does not establish a better total estimator.

Changing only the along-flight source to the wall evaluation shifts the M3 radius and cosine by +.01583 and +.01420, overshooting both .05 targets. At hot M10 the same change shifts them by +.01250 and +.01513. At M25 the shifts are +.3043 and +.2475. Neither this change nor the cubic-velocity-only substitution is consistently beneficial. Keep the current reference and direct1 as primary in the fresh comparisons. Next isolate the reconstructed transverse position component from the along-flight source by angular bin and stencil support. Keep both order guard alternatives paired. The current data identify a variance source and sensitivity, not an established bias correction.
