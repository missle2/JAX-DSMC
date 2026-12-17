# Local wall-reference results, 16 December 2026

See [matched wall reconstruction and rate checks](WALL_REFERENCE_MATCHED.md) for subsequent changes and results.

## Results after the four-hour run

The queue finished at 15:38 MST. [Matched summary](../scratch/fitgate/local_run/paired.txt) uses M25 seeds 0, 1, 2 and 4 for both base and flight. The general CSV includes seed 6 for base alone. Six switched FD seeds completed and the four overlapping nominal objectives agree to relative tolerance 1e−12. Uncertainties here are one seed standard error. All local80 adjoint jobs hit their time limits or failed after writing partial rows. The diffuse GPU ran out of memory in shape.gradient_variants and the CPU retry timed out before a row. The bounded JAX compilation cache emitted missing filelock warnings.

| M25 measurement | Base | Flight | Paired change |
|---|---:|---:|---:|
| Cut cell rate | −.0628 | −.0839 | −.0211 ± .0031 |
| Radius volume | −.1334 | −.3708 | −.2374 ± .0086 |
| Radius production excluding volume | 4.4151 | 4.6597 | +.2446 ± .0489 |
| Radius production | 4.2817 | 4.2889 | +.0071 ± .0518 |
| Radius split own | 4.2375 | 4.3530 | +.1155 ± .0529 |
| Radius split wall | 4.3610 | 4.1295 | −.2315 ± .0240 |
| Cos 2θ volume | −.0586 | −.2193 | −.1606 ± .0166 |
| Cos 2θ production excluding volume | −6.9243 | −6.7795 | +.1447 ± .0473 |
| Cos 2θ production | −6.9829 | −6.9988 | −.0159 ± .0558 |
| Cos 2θ split own | −6.8938 | −6.8968 | −.0030 ± .0700 |
| Cos 2θ split wall | −6.8179 | −7.0226 | −.2048 ± .0590 |

At h .05 and .1 the six-seed radius FDs were 4.154 ± .361 and 3.982 ± .300, cos 2θ −7.192 ± .383 and −7.241 ± .304. The rate FD was +.061 ± .138 at .1 and −.043 ± .065 at .2. The paired rate response is measurable but its accuracy is unresolved. No stuck particles, mean peak fell .01654 to .01452, p99.99 rose .00809 to .00852. Sine production was −.075 ± .149 and −.036 ± .105, compatible with zero.

On seed 0 the projection was eligible in 320 of 320 stages. Rate estimates base, project, flight, damped and combined were −.05892, −.05974, −.08453, −.08358 and −.08414. No replicated verdict on the latter variants. The lone M10 pair changed radius volume by −.0485 and production total by +.0530 without a matched FD.

### Follow-up

At fixed backward the own and wall splits differ by the collision increment used in the normal slope. Flight changes wall minus own by −.3470 ± .0342 on radius and −.2018 ± .0141 on cos 2θ. In jax_dsmc/shape.py, _step_field rebuilds a plain fit from pre-collision nodes. _wall_increment explicitly reflects the hit particle but queries its partner from that plain field. The backward uses the reference at both particles. Restoring the same scalar objective reference in _step_field would remove this discrepancy in reconstruction. Keep the explicit wall reward exactly once. The wall and own evaluations still use different positions, stages and quadrature.

The [probe](../scratch/fitgate/reference_wall_probe.py) isolates this failure with zero-valued outgoing beams, one remaining move, 4096 Ar VSS scatters and a fixed pair rate divided out. The zero field plus explicit wall map gave 2122.02 m/s mean impulse per unit mass. Restoring the flight value gave 4120.13, agreeing with independent forward analytic disk intersections within 6e−12 m/s per draw. This constructed 48.5% loss does not estimate real-flow bias.

Test the wall change independently of window indexing. _gradient_step passes the current tally weight to the wall increment while the flight value addresses the next move. A final-step collision cannot generate a future wall reward. Check both edges on a one-hit example before changing the slip term. Compare the existing and consistent wall fits on a shared backward. Prioritize fixed-wall rate FDs weighted like the radius and cos 2θ volume derivatives and enough seeds to resolve the change. Uniform cut_rate has different spatial weights. Keep adaptive degree and guards. Production defaults remain unchanged.

```bash
PYTHONPATH=. python scratch/fitgate/reference_paired.py
PYTHONPATH=. python scratch/fitgate/reference_wall_probe.py
```

## Original launch notes

The detached [queue](../scratch/fitgate/local_queue.sh) started on 16 December 2026 at 11:38:12 MST with PID 23193 and deadline 15:38:12 MST. It waits for the initial M25 CPU adjoint and FD to finish, imports the results, then runs one compiler at a time. No cluster jobs have been submitted. See the [pilot design and cluster commands](WALL_REFERENCE_PILOT.md) for the derivation, data and decision criteria.

## Where to resume

From the checkout in the JAX environment run

```bash
D=scratch/fitgate/local_run
cat "$D/status"
tail -n 4 "$D"/logs/*.log
python scratch/fitgate/reference_report.py --out "$D/local80" > "$D/local.csv"
python scratch/fitgate/reference_report.py --smoke --out "$D/smoke" > "$D/smoke.csv"
grep -E ',(cut_rate|radius|mode2|mode2s),' "$D/local.csv" | head -40
```

The CSV files refresh after each job. In progress, read the raw JSONL under local80 for completed seed/mode pairs. Exit 124 means a job timed out. Check logs/report.log for nominal differences. Failed jobs leave earlier rows intact. The initial CPU runs may print a harmless CUDA plugin error at import. Look for later output and exit code. To resume an incomplete command use the arguments after the time cap in status with PYTHONPATH=. and the listed JAX_PLATFORMS. Avoid running the whole queue again unless another four hours are wanted.

## Current evidence

* The M25 .09510 to .08748 change was a frozen, partial collision term without an independent FD target. No full protected M25 gradient verdict yet. The diffuse radius discrepancy survives the earlier FD extrapolation. See [the earlier analysis](GUARDED_COLLISION_PROJECTION.md).
* On the saved specular snapshots the new first-hit reference reduced M25 held-out RMSE by 40% overall, 51% incoming and 34% off-speed. Total prediction error fell on all 32 seed/case pairs. These are prediction tests of previously computed values. Guards and adaptive fits remain on the residual. Defaults are unchanged. 44 focused tests and a separate 512-pair forward scatter probability FD passed.
* The original zero-offset switched reconstruction gave 13.72434386 versus the captured 13.80903916. Discard /tmp/reference_pilot/reffd* from that attempt. The new FD saves the actual nominal warmup particle and collision states, uses capture for the replay, leaves both states unchanged at zero displacement and verifies nominal equality before perturbing anything. It reproduced 13.809039155831494 exactly. The separate contributions of the old split warmup, push and capture flag remain unresolved. One seed difference does not prove a systematic FD bias.
* All seven reduced M25 backwards ran at fnum_scale 32, 190 warmup, 40 capture, 20 window, seed 0. The actual eligibility probe returned 0 of 160 stages with 138.5 cut-cell nodes on average. Project equaled base, combined equaled damped. On production cos 2θ the base gave −9.1803 and flight −10.1528. Own-increment split gave −8.8073 and −8.3584. Even the new FD at h .05 was positive, about +5.93. This sparse short run cannot validate the gradients. Compare the denser pilot before making decisions. The smoke adjoint started before the cut_rate reporting hook. The first simultaneous GPU diffuse compile was stopped to relieve memory pressure.
* The local80 runs use fnum_scale 8, 360 warmup, 80 capture, 50 window, initial attempt cap 96 with automatic growth. The first two M25 seeds run on CPU for both backward and FD, then the exact guard activity check. M10 diffuse runs on GPU with a CPU fallback, then M10 specular on CPU. Remaining time goes to M25 paired seeds. The GPU compile can take tens of minutes. No local80 M10 FD is queued. Never mix the 300-step archived FD rows with these reduced cases. Full-density gates are pending cluster availability.
* Start by checking the support log, matched seed counts, nominal equality, cut_rate and both FD steps. Inspect carried tails and zero sine mode. Assess flight versus base within the same wall estimator. Check whether improvement on the volume channel is offset by a worsening wall term. Use the full pilot before any production change. The cluster scripts and local80 variants are prepared, with full resource requirements still unverified.
