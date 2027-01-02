"""Level-set shape optimisation of the SPARTA circle: minimum windowed drag at fixed area.

    python3 -m examples.mesh.optimize --iterations 12 --seeds-per-iterate 2

The first optimisation case of the plan (phase E): the body is a C1 level set
(:mod:`jax_dsmc.mesh.levelset`) started from the circle; each iterate averages the
ensemble-adjoint shape terms of ``examples.ensemble_mesh.shape_terms`` over a few seeds
(``dJ/dcoef`` on the B-spline coefficients, pathwise + kernel score + silhouette +
window-edge timing + cut-volume, the ``along_pool_plane`` variant), smooths them on the coefficient grid (a Gaussian of ``--smooth`` knots: the
Sobolev / H1 gradient), restricts them to the band of coefficients whose knot lies within
``--band`` of the surface, and steps ``phi <- phi - eta g`` with ``eta`` chosen so that the
largest coefficient change -- the largest normal displacement, since ``|grad phi| = 1`` --
is ``--step``.  The area constraint is enforced exactly by a uniform shift of ``phi``
(bisection on :func:`levelset.body_volume`) after ``phi`` is reinitialised to a signed
distance; the cut-cell tables are rebuilt on the host at every iterate.  Common random numbers across
iterates (the same seeds every iterate) make the objective history comparable.

``--area-mode lagrangian`` replaces the projection (a step the gradient never saw) by an
augmented Lagrangian that is differentiated with the drag:

    L = D + nu (A - A0) + mu / 2 (A - A0)^2,   grad L = grad D + (nu + mu (A - A0)) grad A

(``A`` :func:`levelset.body_volume`, differentiable in ``coef``), the multiplier updated after
each step, ``nu <- nu + mu (A_new - A0)``.  ``nu`` starts at minus the area price of the
squash runs (:func:`area_price`: ``dD_ref/ds / dV/ds`` of the free-molecular ellipse at
``s = 0.35``, at this run's density and stream speed) and ``mu = --area-penalty * price / A0``
(a 1 % area error pulls as hard as the price at the default 100).  The squash cost
``D - price V`` alone (``mu = 0``, fixed ``nu``) is not usable here: the price is 4x the
circle's own ``dD/dA`` under uniform growth (2.4e-21 vs 6.0e-22 at R = 3, free-molecular),
and with ``D ~ R`` against ``A ~ R^2`` the body would grow without bound.

The multiplier update is unstable with this step: the step has a fixed size (``--step``,
GD normalised, Adam unit-scale), so the area overshoots whatever the pull, and the update
integrates the overshoot -- in the 2026-10-13 ``optab`` runs ``nu`` wound up to ~400x the
price within 100 iterates and the area swung between 4 % and 220 % of ``A0``, the steps
spent on the area instead of the drag.  ``--area-mode penalty`` keeps the same objective
with constant coefficients, ``nu = --area-linear * price`` (default 0) and ``mu`` as above:
a fixed function of the shape, nothing to wind up.  Its optimum misses ``A0`` by
``-(dD/dA + nu) / mu`` -- with ``nu = 0`` and the default ``mu`` about -0.25 % of ``A0``
(the circle's ``dD/dA`` is ~price / 4) -- and a fixed-size step jitters the area by up to
one step's area change around it (~0.05 m x the perimeter).

``--area-mode tangent`` holds the area exactly with a Lagrange multiplier per iterate
instead (projected gradient): the gradient loses its component along ``grad A``,
``g_t = g - nu grad A`` with ``nu = g . grad A / |grad A|^2`` (the KKT gradient on the
constant-area set; ``nu`` is recorded, ~``dD/dA``), and so does the final step direction
(Adam's elementwise scaling and the smoothing do not keep it orthogonal) -- the step then
changes the area only at second order, which the uniform shift of the projection restores
(:func:`tangent_component`).  Unlike ``projection``, whose shift undid whatever area the
step itself changed (a move the gradient never saw: Adam's first steps are a uniform
growth), the shift here is ``O(step^2)``.

``--workers W`` (cluster) evaluates the seeds of an iterate in ``W`` subprocesses, one
per visible GPU (``ROCR_VISIBLE_DEVICES`` / ``CUDA_VISIBLE_DEVICES`` round-robin), each a
re-invocation of this script in worker mode (``--eval-coef`` ...); the combination is the
same mean, so ``W`` changes the wall time only.

``--restart-steps R`` (2026-10-19, default 0 = every iterate cold) warm-starts each seed from
its own final gas of the previous iterate (``<tag>/warm/seed<i>.npz``): the particles inside
the new body are removed and the gas re-equilibrates for ``R`` steps before the captured window
(the same absolute steps as a cold run) instead of the ``--warmup`` steps from an empty box.
Measured locally (scratch/warmstart, Kn 0.5 circle_long): after a shape change that halves the
drag the carried gas reads within 3.0 +- 0.5 % of a cold run in its first 50 steps and within
noise after; on adjacent iterates the windowed drag is unbiased (+0.4 +- 1.9 %, 8 seeds) and the
iterate-to-iterate coupling is as good as the cold runs' (the spread of J(k+1) - J(k) 5.6 %
against 6.1 % cold, per-seed sd 6.3 %).  R = 500 replaces 2800 warm-up steps.

The run stops when it has converged -- the objective (the Lagrangian with
``--area-mode lagrangian``) of the last ``--converge-window`` iterates spread by at most
``--converge-tol`` of its mean (:func:`window_converged`) -- or at ``--iterations``,
whichever comes first; a resumed run that has converged does nothing.

Artifacts under ``examples/mesh/results/optimize/<tag>/``: ``history.json`` (one row per
iterate: objective mean and SE over the seeds, area, step, gradient norms, seconds),
``coef_<k>.npy`` and ``frames_<k>.npz`` (the field movie of the first seed's forward at
iterate ``k``: per-cell ``nrho``, ``u``, ``temp`` every ``--frames-every`` warm-up steps
and at the end, float32 -- ~1 MB per iterate on the finer circle; ``0`` disables);
``--plot`` draws ``figures/optc/optimize_<tag>.png`` (shape sequence, drag and area
histories) from them and ``examples.mesh.movie`` strings the frames into a GIF or an MP4
(fill of the flow around every iterate, then the shape change).
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_gpu_enable_command_buffer=")

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ellipsoid_reference as E
import forward as F
import optimizers as OZ

from examples import ensemble_mesh as EM
from jax_dsmc import ensemble_backward
from jax_dsmc.mesh import helmholtz as HZ
from jax_dsmc.mesh import levelset as L
from jax_dsmc.mesh import skeleton as SK
from jax_dsmc.mesh import topology as T
from jax_dsmc.mesh.types import LevelSet
from jax_dsmc.state import CollideState, ParticleState

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "optimize")
from figure_paths import figure_path  # noqa: E402


def default_config():
    cfg = EM.default_config()
    cfg["body"] = "levelset"
    cfg.update(
        {
            # the cap; the run stops earlier when converged (window_converged): the objective
            # of the last `converge_window` iterates within `converge_tol` of their mean.  On
            # the optc histories 0.125 % stopped only the S1 / S2 GD runs (at 87 / 97 % of their
            # eventual drag reduction); 0.25 % also stopped S1 Adam (90 %) and S4 GD (80 %),
            # 1 % fired on plateaus (41-82 %)
            "iterations": 300,
            "converge_window": 5,
            "converge_tol": 0.00125,
            # or (2026-10-26; 0 = off) when the `converge_mean`-iterate running mean of the
            # objective has not set a new best by `converge_gain` (relative) for
            # `converge_patience` iterates: the one-seed runs' noise (+-5 % of J at M 10) never
            # passes the window test.  Offline on the 39 drag histories of >= 150 iterates
            # (25 / 100 / 2 %) the M 10 runs stopped 0-3 % short of their eventual best (the
            # slow mma_s tails did not stop), the Kn 0.5 runs 0-10 %; 50-80-iterate trend or
            # window-mean tests fired 20-40 % short on the M 10 mma_s / Adam runs
            "converge_patience": 0,
            "converge_mean": 25,
            "converge_gain": 0.02,
            "seeds_per_iterate": 2,
            "seed_start": 32,
            "step": 0.05,
            # (2026-10-26; 0 = off) the step follows a cosine from `step` at iterate 0 to
            # `step` / 16 at iterate `step_decay`, then holds (every rule: the optax arms'
            # nominal step, MMA's move limit, the trust region's radius cap): with a fixed step
            # the deterministic Newtonian runs cycled around their sharp-nosed optimum
            "step_decay": 0,
            # (2027-01-02) the full step up to this iterate, the cosine from there to
            # `step_decay`: a flat nose narrows at a rate set by the step, and the cosine from
            # iterate 0 froze the unlucky random numbers half way
            "step_hold": 0,
            "smooth": 2.0,
            "band": 1.0,
            "variant": "along_pool_plane",
            # Opt-in wall reconstruction for transfer tests. No analytic disk reference.
            "compact_frame": False,
            "order_form": "fit",
            "map_wall_partners": False,
            "level_map": False,
            "level_flight": False,
            "neighbors": 32,
            # the window-edge timing term's band, in whole steps per edge (ensemble_mesh
            # .timing_band_setting): a 0.2-step band is far noisier for the same mean
            "timing_band": 10.0,
            "tag": "circle",
            # the step rule (2026-10-21: the shipped Adam as an optax chain, optax_rules.ox_adam;
            # "adam" is the same step in plain numpy; gd / tr / lbfgs / mma and the other ox_*
            # arms are the comparison runs of examples/mesh/cluster/README.md)
            "optimizer": "ox_adam",
            "adam_beta1": 0.9,
            "adam_beta2": 0.999,
            "workers": 1,
            "frames_every": 50,
            # the body's smallest distance to the box faces (keep_inside; 0 = unbounded,
            # the optc runs of 2026-09-23 which grew through the outflow face)
            "keepout": 0.0,
            # (2026-10-26) reinitialise phi to a signed distance after every `reinit_every`-th
            # step (1: every step, the runs up to 2026-10-26; 0: never, phi = phi_0 + the steps
            # + uniform shifts, the filtered formulation's own form).  Below ~2 knots of
            # thickness (a needle nose's radius, a plate's half-thickness up to ~3) the
            # redistance-then-interpolate map is not idempotent and grows knot-lattice lobes and
            # bubbles on every pass (scratch/sph3d/reinit_change*.py: one extra pass alone gave
            # 75-95 % of the 3-D runs' per-iterate change there)
            "reinit_every": 1,
            # the area constraint: "projection" (uniform shift after the step, the runs up to
            # 2026-10-12), "lagrangian" (differentiated augmented Lagrangian, module doc; its
            # multiplier update winds up), "penalty" (the same objective, constant
            # coefficients: nu = area_linear * price, mu = area_penalty * price / A0) or
            # "tangent" (Lagrange multiplier per iterate: the step is projected onto the
            # constant-area set, the shift restores the second-order remainder; the default
            # since 2026-10-21, required by the optax and optimizers.py rules) or "none" (no area
            # constraint, 2026-10-25: the lift-to-drag runs; the optax and optimizers.py rules
            # take it too) or "floor" (2026-10-26: the area at least area_floor x the initial
            # body's -- MMA's own inequality; the optax rules project the step and the moments
            # tangent to the area while at the floor and stepping below it; restored by the
            # uniform shift after a step that undershoots.  The unconstrained L / D runs thinned
            # the body into a plate below the 0.5 m cells and on until it vanished)
            "area_mode": "tangent",
            "area_floor": 0.5,
            "area_penalty": 100.0,
            "area_linear": 0.0,
            # perimeter penalty (2026-10-19): J + perimeter * J_0 * P / P_0 (J_0, P_0 the first
            # iterate's drag and perimeter; 0 = off)
            "perimeter": 0.0,
            # minimum thickness (2026-10-27): the constraint T <= thickness_tol, T the share of
            # the surface thinner than thickness_min (levelset.body_thinness, Allaire et al.
            # 2016; 0 = 2 knots), by its multiplier: J + lambda * scale * T, lambda starting at
            # `thickness` and updated after every iterate by lambda <- max(0, lambda +
            # thickness_rate * (T - thickness_tol)) (0 = a fixed weight); scale 1 for
            # lift_drag (J = -L / D is O(1)), the first iterate's J for drag.  Off when both
            # are 0.  The max-L / D bodies thinned below a knot (the 3-D Kn 0.5 one broke in
            # two); a fixed weight does not carry over between conditions (single-iterate
            # tests, scratch/topo/single.py: the penalty's filtered step matched the DSMC
            # gradient's at weight ~4 at Kn 0.5, ~35 at M 10)
            "thickness": 0.0,
            "thickness_rate": 0.0,
            "thickness_tol": 0.02,
            "thickness_min": 0.0,
            # the thinness measure (2026-11-27): "probe" (the above, the default) or "skeleton"
            # (jax_dsmc.mesh.skeleton, Hermann & Noel 2026: the activated share of the surface
            # on members thinner than thickness_min, a penalty with fixed weight `thickness` x
            # scale -- thickness_rate and thickness_tol unused; the paper's continuation ramps
            # the activation threshold 0 -> 1 over iterates thickness_ramp_start ..
            # thickness_ramp_end, end 0 = threshold 1 from the start).  The probe measure's
            # descent grows thin noses (scratch/skeleton/compare.py: the dlhp bulge); the
            # skeleton's removes the thin tip
            "thickness_method": "probe",
            # skeleton: tips and edges of a half-angle above this (degrees) are not penalised
            # (skeleton.settings; 0 = the published constants, which penalise below ~70)
            "thickness_tip_angle": 0.0,
            "thickness_ramp_start": 0,
            "thickness_ramp_end": 0,
            # topology guard (2026-10-27; 1 = on): after each step the knots' inside set keeps
            # its face-connected components -- no pinch-off, no droplets (jax_dsmc.mesh.topology)
            "topology_guard": 0,
            # the body's area centroid held at its start (2026-10-23; 1 = on, needs "tangent"):
            # the drag in a uniform stream does not depend on where the body sits, but every
            # Adam-type M 10 run slid ~10 m downstream onto the outflow face (the box's inflow
            # and outflow faces make position matter) -- the constraint removes the translation
            # part of the gradient (constrained_gradient), corrects the step along rigid
            # translations (tangent_component) and moves the body back after it
            # (project_centroid); the shape is never reshaped for it (the first version,
            # optcm of 2026-10-23, reshaped it by the centroid's gradient: ragged bases)
            "fix_centroid": 0,
            # the initial body moved downstream by this much (m) before the first iterate
            # (2026-10-23): every centroid-fixed M 10 nose stopped at x ~ -0.6, ~9.4 m from the
            # inflow face, while the free bodies grew longer by sliding away from it -- with
            # fix_centroid the held centroid is the moved body's
            "start_shift": 0.0,
            # the body moved back by whole knots after each step whenever its area centroid is
            # more than half a knot from its start (2026-10-25; 1 = on): the coefficients and
            # the optimiser's state shift with it, exactly -- no resampling, no projection of
            # the gradient or the step (the fix_centroid versions of optcm / optct reshaped the
            # body; the free M 10 runs slide downstream along a direction the drag does not see)
            "recentre": 0,
            # the regularisation of the step (2026-10-26): "band" (a Gaussian of `smooth` knots
            # on the coefficients within `band` of the surface, before and after the rule -- the
            # runs up to 2026-10-26) or "helmholtz" (the filtered level set of van Dijk et al.
            # 2013 / Kreissl & Maute 2012: the design is a field s on the box, phi = F s with F
            # the Helmholtz PDE filter (-r^2 Lap + I)^-1 of radius `filter_radius` (m; 0 =
            # smooth * h / sqrt 2, the Gaussian's second moment); the rule sees dJ/ds = F^T dJ/dphi
            # and its step ds moves phi by F ds (jax_dsmc.mesh.helmholtz).  ox_* rules and
            # mma / mma_s; MMA's variables are then s, every coefficient of the box)
            "filter": "band",
            "filter_radius": 0.0,
            # an analytic objective instead of the DSMC ensemble (2026-10-26): "newtonian" (the
            # Newtonian impact pressure p = 2 max(0, -n . e_x)^2 on the surface, flow along +x,
            # force -int p n ds; the drag or -L / D per `objective`) -- the local canonical tests
            # of the step rules ("" = DSMC)
            "surrogate": "",
            # save dJ/dphi of every iterate (grad_<k>.npy, float32; 1 = on): the offline
            # comparison of the step rules on the same gradients
            "save_gradient": 0,
            # the initial body (2026-10-26; 2-D): "circle" (the case's), or sharp-edged
            # polygons centred on the case's centre -- "diamond" (a rhombus of the circle's area,
            # thickness / chord `initial_thickness`) or "plate" (a rectangle of chord
            # `initial_chord`, 0 = 8/3 of the case's radius, thickness `initial_thickness` x
            # chord) -- at `initial_aoa` degrees (leading edge up: lift along +y); the corners
            # are the B-spline's (rounded at the knot spacing)
            # 3-D (2026-11-03): "ellipsoid" -- semi-axes chord / 2 along x and
            # initial_thickness x chord / 2 along y and z (chord 0: the case sphere's volume),
            # pitched nose-up by `initial_aoa` degrees in the x-y plane
            "initial": "circle",
            "initial_chord": 0.0,
            "initial_thickness": 0.3,
            "initial_aoa": 0.0,
            # the design region (2026-10-28, the paper's validation cases; "" = the whole box):
            # the body stays inside it -- "box:x0_x1_y0_y1[_z0_z1]" (an axis bound "inf" for
            # none: a fixed chord is "box:x0_x1_-inf_inf") or "cylinder:x0_x1_r" (about the x
            # axis through the case's centre: Newton's problem of a given height and base;
            # "," separates as well, but sbatch --export splits a command on commas).
            # phi at the knots is floored at the signed distance to the region after every
            # step (as keep_inside), so the zero set cannot leave it
            "design_region": "",
            # a region the body must contain (same syntax; "" = none): phi at the knots capped
            # at the signed distance to it (Newton's problem: the base disk, a thin slab of the
            # cylinder at its downstream end)
            "solid_region": "",
            # peak-heating cap (2026-10-28; 0 = off): the constraint G <= heat_cap, G the
            # p-norm (`heat_p`) over the heat lattice's nodes (ensemble_mesh `heat_patch`) of
            # the node heat flux q_n = max(Q_n, 0) / A_n (Q_n the window's heat rate on node
            # n, A_n its surface area, levelset.surface_on_nodes) in units of the free-stream
            # stagnation value of a flat face (free_molecular.stagnation_heat_flux) -- the
            # area-weighted mean (sum A q^p / sum A)^(1/p), a smooth max.  By its multiplier
            # as the thickness constraint: J + mu * J_0 * G, mu from `heat_multiplier`,
            # mu <- max(0, mu + heat_rate (G - heat_cap)) after every iterate.  dG/dQ_n
            # weighs each hit's heat in the DSMC objective (at the previous iterate's seed-
            # mean Q: the first iterate is the drag's alone); dG/dA_n is differentiated here
            "heat_cap": 0.0,
            "heat_p": 8.0,
            "heat_rate": 1.0,
            "heat_multiplier": 0.0,
            # 1: heat_cap in units of the first iterate's G (the start body's own peak) rather
            # than of the free-molecular stagnation value (the transitional shock layer
            # lowers the stagnation heating below it by a condition-dependent factor)
            "heat_cap_relative": 0,
            # minimum lift (2026-11-02; 0 = off): the constraint L >= lift_min * D_0 (D_0 the
            # first iterate's drag: the start body may have no lift), with --objective
            # drag_lift.  By its multiplier nu as the heat cap: the iterate minimises
            # D + nu (L_min - L), one backward (ensemble_mesh's per-hit weights (1, -nu)), and
            # nu <- max(0, nu + lift_rate (L_min - L) / D_0) after every iterate
            "lift_min": 0.0,
            "lift_rate": 2.0,
            "lift_multiplier": 0.0,
            # fixed constraint references (2026-11-03; 0 = the first iterate's / the start
            # body's own): the drag D_0 of lift_min (and the penalties' scale), the heat
            # measure G_0 of a relative heat_cap, the volume of area_floor -- the sphere's
            # values keep one constraint set across starting shapes
            "lift_ref": 0.0,
            "heat_g_ref": 0.0,
            "area_ref": 0.0,
            # how the lift / heat constraints are enforced (2026-11-03): "penalty" (the
            # multipliers' dual ascent above), "mma" (--optimizer mma / mma_s: MMA's own
            # inequality constraints) or "project" (an ox_* rule: the step projected tangent to
            # the active constraints, a Gauss-Newton restoration of the violated ones capped at
            # restore_step x step).  Both read each objective's own gradient from one
            # multi-column backward (ensemble_mesh.shape_terms(objectives=))
            "constraints": "penalty",
            "constraint_band": 0.02,
            "restore_step": 0.5,
        }
    )
    return cfg


SQUASH_TARGET = 0.35  # optimize_squash's default s_target: where its area price is set


def area_price(cfg):
    """The squash runs' price of area (drag per unit area): ``dD_ref/ds / dV/ds`` of the
    free-molecular specular ellipse (``F.CASES["ellipse"]``) at ``s = SQUASH_TARGET``, at this
    run's gas density (``knudsen``) and stream speed (``mach``) -- ``optimize_squash.run``'s
    ``lam``, for any case.  2-D only."""
    c = F.CASES["ellipse"]
    nrho = F.NRHO * EM.knudsen_density(cfg)
    _d, dd = E.drag_2d(SQUASH_TARGET, c["radius"], nrho, E.MASS_AR, F.TEMP, EM.stream_speed(cfg))
    return float(dd / E.area_2d(SQUASH_TARGET, c["radius"])[1])


def _area_of_coef(coef, ls, lo, hi):
    return L.body_volume(dataclasses.replace(ls, coef=coef), lo, hi, 4)


def area_and_gradient(ls, lo, hi):
    """``(A, dA/dcoef)`` of :func:`levelset.body_volume` (the measure the constraint uses)."""
    a, g = jax.value_and_grad(_area_of_coef)(ls.coef, ls, lo, hi)
    return float(a), np.asarray(g)


def _centroid_of_coef(coef, ls, lo, hi):
    m = L.body_moments(dataclasses.replace(ls, coef=coef), lo, hi, 4)
    return m[1:] / m[0]


def centroid_and_gradient(ls, lo, hi):
    """``(c, dc/dcoef)``: the area centroid of :func:`levelset.body_moments` (``f64[D]``) and its
    Jacobian ``f64[D, *coef.shape]``."""
    c = _centroid_of_coef(ls.coef, ls, lo, hi)
    jac = jax.jacrev(_centroid_of_coef)(ls.coef, ls, lo, hi)
    return np.asarray(c), np.asarray(jac)


def translation_modes(ls, band):
    """``f64[D, *coef.shape]``: the coefficient changes that translate the body rigidly along
    each axis (per unit distance, to first order: ``phi(x - d e_a) ~ phi - d d_a phi``, the
    coefficient field's central difference), restricted to the coefficient band of half-width
    ``band``.  Smooth along the surface: a step corrected along them keeps its shape."""
    coef = np.asarray(ls.coef)
    mask = np.asarray(L.coefficient_band(ls, band))
    return np.stack([-np.gradient(coef, ls.h, axis=a) * mask for a in range(coef.ndim)])


def constraint_gradients(ls, lo, hi, g_area, cfg):
    """The constraints a step is kept tangent to: ``g_area``, or with ``fix_centroid`` the pair
    ``[rows, modes]`` (``f64[2, 1 + D, *coef.shape]``): the rows ``[g_area, dc_x/dcoef, ...]``
    and the directions a step is corrected along, ``[g_area, translation_modes]`` -- the
    centroid is restored by moving the body, never by reshaping it (:func:`tangent_component`,
    :func:`constrained_gradient` take either)."""
    if not cfg.get("fix_centroid", 0):
        return g_area
    rows = np.concatenate((g_area[None], centroid_and_gradient(ls, lo, hi)[1]))
    modes = np.concatenate((g_area[None], translation_modes(ls, cfg.get("band", 1.0) + ls.h)))
    return np.stack((rows, modes))


def translate(ls, shift):
    """``ls`` moved rigidly by ``shift`` (``f64[D]``): the spline resampled at the knots."""
    x = L.knots(ls) - jnp.asarray(shift)
    values = L.value(ls, x).reshape(ls.coef.shape)
    return dataclasses.replace(ls, coef=L.interpolate(values))


def project_centroid(ls, target, lo, hi, iters=2):
    """The rigid translation that puts the area centroid at ``target`` (the shape, and so the
    area, unchanged; the centroid moves with the body up to the sub-grid's quadrature, hence a
    second pass).  Returns ``(ls, remaining centroid error)``.  (Until 2026-10-23 the smallest
    coefficient change by Newton on ``[A, c]``: the centroid's coefficient gradient is a
    one-knot-wide band weighted by ``x - c``, and every restoration reshaped the body's nose and
    base by it -- the optcm runs' ragged bases.)"""
    target = np.asarray(target, float)
    for _ in range(iters):
        c = np.asarray(_centroid_of_coef(ls.coef, ls, lo, hi))
        ls = translate(ls, target - c)
    c = np.asarray(_centroid_of_coef(ls.coef, ls, lo, hi))
    return ls, float(np.abs(c - target).max())


def shift_knots(a, n):
    """``a`` with its trailing ``len(n)`` axes (the knot axes) shifted by ``n`` knots: entry
    ``i`` takes ``a[i + n]`` (the body moves by ``-n h``), the box edge's entries repeated."""
    a = np.asarray(a)
    lead = a.ndim - len(n)
    for axis, shift in enumerate(n):
        if shift:
            size = a.shape[lead + axis]
            idx = np.clip(np.arange(size) + int(shift), 0, size - 1)
            a = np.take(a, idx, axis=lead + axis)
    return a


def recentre(ls, target, lo, hi):
    """``(ls, n)``: ``ls`` moved by whole knots ``-n h`` (``i32[D]``, :func:`shift_knots`) so
    its area centroid is within half a knot of ``target`` -- an exact translation of the
    spline (an integer shift of its coefficients), unlike :func:`translate`'s resample."""
    c = np.asarray(_centroid_of_coef(ls.coef, ls, lo, hi))
    n = np.rint((c - np.asarray(target, float)) / ls.h).astype(int)
    if not n.any():
        return ls, n
    return dataclasses.replace(ls, coef=jnp.asarray(shift_knots(ls.coef, n))), n


def _shift_leaf(a, n, shape):
    """:func:`shift_state` on one leaf."""
    if not hasattr(a, "shape") or a.ndim < len(shape) or tuple(a.shape[-len(shape) :]) != shape:
        return a
    shifted = shift_knots(a, n)
    return shifted if isinstance(a, np.ndarray) else jnp.asarray(shifted, dtype=a.dtype)


def shift_state(tree, n, shape):
    """Every array leaf of an optimiser state whose trailing axes are the coefficients'
    ``shape`` shifted with them (:func:`shift_knots`; moments, previous iterates, MMA's
    asymptotes, L-BFGS pairs); other leaves (counters, scalars) unchanged."""
    return jax.tree.map(functools.partial(_shift_leaf, n=n, shape=tuple(shape)), tree)


def _perimeter_of_coef(coef, ls, lo, hi):
    return L.body_perimeter(dataclasses.replace(ls, coef=coef), lo, hi, 4)


def perimeter_and_gradient(ls, lo, hi):
    """``(P, dP/dcoef)`` of :func:`levelset.body_perimeter`."""
    p, g = jax.value_and_grad(_perimeter_of_coef)(ls.coef, ls, lo, hi)
    return float(p), np.asarray(g)


def _mma_rule(cfg, ls, g, g_full, g_area, smooth, state, k, lo, hi, constraints=()):
    """:func:`rule_step` for ``mma`` / ``mma_s``: the subproblem on the band's coefficients
    (the full gradient ``g_full`` against the area constraint, :mod:`optimizers`); ``mma_s``
    averages the gradient first and smooths the step.  With the Helmholtz filter
    (``smooth.mask`` set) the variables are the design field ``s`` of every coefficient in
    the box (``state["mma_design"]``, accumulated from zero), the objective's and the area's
    gradients ``F^T`` of theirs, and the step ``F ds`` (both rules).  ``constraints``
    (:func:`constraint_set`, ``--constraints mma``): further inequalities ``c <= 0`` with
    their gradients, MMA's beside the area."""
    step, band = cfg["step"], cfg["band"] + ls.h
    coef = np.asarray(ls.coef)
    helm = smooth.mask is not None
    if helm:
        mask, x = smooth.mask, np.asarray(state.get("mma_design", np.zeros_like(coef)))
    else:
        mask, x = np.asarray(L.coefficient_band(ls, band)), coef
    low, upp = OZ.mma_asymptotes(state, x, step, k)
    averaged = cfg["optimizer"] == "mma_s"
    if averaged:
        g_full, moment = OZ.averaged_gradient(state, g_full)
        state = dict(state, **moment)
    g0 = smooth.into(g_full)
    area = float(L.body_volume(ls, lo, hi, 4))
    if g_area is None:
        # area_mode none: an inactive constraint (twice the target area, zero gradient)
        g_area, area = np.zeros_like(coef), 2.0 * float(state["area0"])
    while g_area.ndim > coef.ndim:  # MMA's own: the area only
        g_area = g_area[0]
    if helm:
        g_area = smooth.into(g_area)
    extra_cons = [(c, (smooth.into(grad) if helm else grad)[mask]) for _n, c, grad in constraints]
    xs, lam = OZ.mma_step(x[mask], g0[mask], area, g_area[mask], float(state["area0"]),
                          low[mask], upp[mask], step, extra_cons)  # fmt: skip
    delta = np.zeros_like(coef)
    delta[mask] = xs - x[mask]
    if helm:
        state = dict(state, mma_design=x + delta)
        delta = smooth.out(delta)
    elif averaged:
        delta = smooth.out(delta)
    previous = state.get("mma_x1")
    state = dict(state, mma_x1=x, mma_low=low, mma_upp=upp)
    if previous is not None:
        state["mma_x2"] = previous  # the asymptote update's x_{k-2} at the next iterate
    extra = {"mma_multipliers": lam.tolist(), "step_max": float(np.abs(delta).max())}
    return ls, delta, float(np.sum(g * delta)), state, extra


def check_constraints(cfg, lift_on, heat_on):
    """Reject a ``--constraints`` setting the run cannot honour."""
    mode = cfg["constraints"]
    if mode == "penalty":
        return
    if mode not in ("mma", "project"):
        raise ValueError(f"--constraints {mode}: penalty, mma or project")
    if not (lift_on or heat_on):
        raise ValueError(f"--constraints {mode} needs --lift-min and / or --heat-cap")
    if cfg["workers"] > 1 or cfg["surrogate"]:
        raise ValueError(f"--constraints {mode} needs --workers 1 and the DSMC objective")
    if mode == "mma" and cfg["optimizer"] not in ("mma", "mma_s"):
        raise ValueError("--constraints mma needs --optimizer mma or mma_s")
    if mode == "project" and not (cfg["optimizer"].startswith("ox_") and
                                  cfg["filter"] == "helmholtz"):  # fmt: skip
        raise ValueError("--constraints project needs an ox_* rule and --filter helmholtz")


def constraint_set(cfg, gradients, lift, heat):
    """``[(name, c, dc/dcoef)]`` of the lift and heat constraints, ``c <= 0`` feasible, in
    relative units: ``(L_min - L) / D_0`` (``lift = (L, L_min, D_0)``, the lift's own
    gradient ``gradients["lift"]``) and ``(G - cap) / cap`` (``heat = (G, cap, dG/dA
    through the node areas)``, plus the heat functional's DSMC gradient ``gradients["heat"]``
    when the iterate had one -- the first has no lagged heat and takes the area part only)."""
    cons = []
    if lift is not None:
        value, floor, d0 = lift
        cons.append(("lift", (floor - value) / d0, -np.asarray(gradients["lift"]) / d0))
    if heat is not None:
        value, cap, g_area = heat
        grad = np.asarray(g_area) + np.asarray(gradients.get("heat", 0.0))
        cons.append(("heat", (value - cap) / cap, grad / cap))
    del cfg
    return cons


def with_active_rows(rows, cons, g, band):
    """``rows`` (:func:`constraint_rows`; ``None``: none) with the active constraints of
    ``cons`` appended, and their names: a constraint is active when violated, or within
    ``band`` of its bound with the descent step (``-g``) moving toward it."""
    names, extra = [], []
    for name, c, grad in cons:
        toward = float(np.sum(g * grad)) < 0.0
        if c > 0.0 or (c > -band and toward):
            names.append(name)
            extra.append(grad)
    if not extra:
        return rows, names
    extra = np.stack(extra)
    return (extra if rows is None else np.concatenate((rows, extra))), names


def restoration_step(cfg, ls, lo, hi, cons, step):
    """The coefficient step back toward the violated constraints of ``cons`` (``c > 0``):
    the Gauss-Newton step of the filtered design, ``F ds`` with ``ds = A^T (A A^T)^-1 (-c)``
    and ``A`` the rows ``F^T dc/dcoef`` -- first order, each violation removed -- capped at
    ``restore_step x step`` (zeros when nothing is violated)."""
    violated = [(c, grad) for _n, c, grad in cons if c > 0.0]
    if not violated:
        return np.zeros(np.asarray(ls.coef).shape)
    f = HZ.filter_for(ls, lo, hi, filter_radius(cfg, ls))
    a = np.stack([np.asarray(f.adjoint(grad)).ravel() for _c, grad in violated])
    c = np.array([c for c, _grad in violated])
    gram = a @ a.T
    gram += 1e-12 * np.trace(gram) * np.eye(len(c))
    ds = (np.linalg.solve(gram, -c) @ a).reshape(np.asarray(ls.coef).shape)
    delta = np.asarray(f.forward(ds))
    cap = cfg["restore_step"] * step
    largest = float(np.abs(delta).max())
    return delta * (cap / largest) if largest > cap else delta


STEP_DECAY_FLOOR = 1.0 / 16.0


def decayed_step(cfg, k):
    """``cfg["step"]`` at iterate ``k``: constant up to ``cfg["step_hold"]``, then the cosine
    that ends at iterate ``cfg["step_decay"]`` (0: constant throughout)."""
    end, hold = cfg["step_decay"], cfg.get("step_hold", 0)
    if end <= 0:
        return cfg["step"]
    if hold >= end:
        raise ValueError("--step-hold must be below --step-decay")
    done = min(max(k - hold, 0), end - hold) / (end - hold)
    c = 0.5 * (1.0 + np.cos(np.pi * done))
    return cfg["step"] * (STEP_DECAY_FLOOR + (1.0 - STEP_DECAY_FLOOR) * c)


def rule_step(cfg, ls, g, g_full, g_area, objectives, state, k, lo, hi, constraints=()):
    """One step of an :mod:`optimizers` rule (``tr``, ``lbfgs``, ``mma``, ``lbfgs_fs``,
    ``mma_s``) from the iterate
    just evaluated (level set ``ls``, area-tangent gradient ``g``, the full one ``g_full``,
    the per-seed objectives ``objectives``): the level set to step from (the base point
    after a rejection), the coefficient step, its predicted change, the updated state and the
    row's extra fields.  A rejection at the trust region's floor returns a zero step from the
    base point and ``state["seed_shift"]`` advanced by the seed count: the base is evaluated
    again on new seeds (:func:`optimizers.judge`)."""
    rule, step = cfg["optimizer"], cfg["step"]
    band = cfg["band"] + ls.h
    coef = np.asarray(ls.coef)
    extra = {}
    if rule in ("mma", "mma_s"):
        return _mma_rule(cfg, ls, g, g_full, g_area, smoothing(cfg, ls, lo, hi), state, k, lo, hi,
                         constraints)  # fmt: skip
    smooth = functools.partial(smoothed_direction, ls=ls, sigma=cfg["smooth"], band=band)
    lbfgs = rule in ("lbfgs", "lbfgs_fs")
    verdict = OZ.fixed_verdict(step) if rule == "lbfgs_fs" else OZ.judge(state, objectives, step)
    accepted, radius = verdict["accepted"], verdict["radius"]
    pairs = OZ.pairs_of(state)
    if "base_coef" in state:
        pairs, kept = OZ.add_pair(pairs, coef - state["base_coef"], g - state["base_g"])
        extra["pair_kept"] = kept if lbfgs else None
    if accepted:
        base, g_base, j_base = coef, g, np.asarray(objectives, float)
    else:
        base, g_base, j_base = state["base_coef"], state["base_g"], state["base_objectives"]
    base_ls = dataclasses.replace(ls, coef=jnp.asarray(base))
    if not accepted and g_area is not None:  # the step's metric and constraint at the base
        smooth = functools.partial(smoothed_direction, ls=base_ls, sigma=cfg["smooth"], band=band)
        g_area = constraint_gradients(base_ls, lo, hi, area_and_gradient(base_ls, lo, hi)[1], cfg)
    if lbfgs:
        direction, has_pairs = OZ.lbfgs_direction(g_base, pairs, smooth)
    else:
        direction, has_pairs = -smooth(g_base), False
    if g_area is not None:
        direction, _ = tangent_component(direction, g_area)
    if has_pairs and rule != "lbfgs_fs":
        delta, at_edge = OZ.fit_to_radius(direction, radius)
    else:
        delta, at_edge = direction * (radius / max(float(np.abs(direction).max()), 1e-300)), True
    shift = int(state.get("seed_shift", 0))
    if verdict["rebase"]:
        # rejected at the floor: the base point again, on the next seeds
        delta, at_edge, shift = np.zeros_like(delta), False, shift + len(objectives)
    predicted = float(np.sum(g_base * delta))
    state = dict(state, base_coef=base, base_g=g_base, base_objectives=j_base, radius=radius,
                 predicted=predicted, at_edge=at_edge, rebase=verdict["rebase"],
                 seed_shift=shift, **OZ.pairs_state(pairs),
                 **OZ.window_state(verdict["window"]))  # fmt: skip
    extra.update(accepted=accepted, rho=verdict["rho"], rho_pooled=verdict["rho_pooled"],
                 rho_se=verdict["rho_se"], rho_window=len(verdict["window"][0]),
                 rebase=verdict["rebase"], seed_shift=shift, radius=radius, at_edge=at_edge,
                 lbfgs_pairs=len(pairs) if lbfgs else None,
                 step_max=float(np.abs(delta).max()))  # fmt: skip
    return base_ls, delta, predicted, state, extra


def polygon_vertices(cfg):
    """``f64[V, 2]``: the vertices of ``cfg["initial"]``'s polygon (counter-clockwise)."""
    c = F.CASES[cfg["case"]]
    radius, centre = float(c["radius"]), np.asarray(c["centre"], float)
    ratio = cfg["initial_thickness"]
    if cfg["initial"] == "diamond":
        chord = cfg["initial_chord"] or np.sqrt(2.0 * np.pi * radius**2 / ratio)
        local = np.array([[-0.5, 0.0], [0.0, -0.5 * ratio], [0.5, 0.0], [0.0, 0.5 * ratio]])
    elif cfg["initial"] == "ellipse":
        # semi-axes chord / 2 and ratio x chord / 2 (2026-10-28: the airfoil cases' start at
        # the NACA 0012 area, ratio 0.1040), as a 256-gon
        chord = cfg["initial_chord"] or 2.0 * radius
        t = np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False)
        local = 0.5 * np.stack((np.cos(t), ratio * np.sin(t)), axis=1)
    elif cfg["initial"] == "naca0012":
        # the 4-digit section of thickness ratio `initial_thickness` (0.12) with the closed
        # trailing edge (-0.1036 x^4), cosine-spaced (the BGK papers' starting airfoil: the
        # paper's point evaluations, examples/paper)
        chord = cfg["initial_chord"] or 2.0 * radius
        u = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 129)))
        yt = 5.0 * ratio * (0.2969 * np.sqrt(u) - 0.1260 * u - 0.3516 * u**2 + 0.2843 * u**3
                            - 0.1036 * u**4)  # fmt: skip
        lower = np.stack((u - 0.5, -yt), axis=1)  # leading edge to trailing edge
        upper = np.stack((u[-2:0:-1] - 0.5, yt[-2:0:-1]), axis=1)  # and back
        local = np.concatenate((lower, upper))
    elif cfg["initial"] == "plate":
        chord = cfg["initial_chord"] or 8.0 * radius / 3.0
        t = 0.5 * ratio
        local = np.array([[-0.5, -t], [0.5, -t], [0.5, t], [-0.5, t]])
    else:
        raise ValueError(f"initial {cfg['initial']}")
    a = -np.radians(cfg["initial_aoa"])  # leading edge (-x) up: the chord turned clockwise
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return centre + chord * local @ rot.T


def polygon_distance(vertices, x):
    """Signed distance of the points ``x`` (``f64[N, 2]``) to the polygon ``vertices``
    (negative inside)."""
    from matplotlib.path import Path as MPath  # noqa: PLC0415

    a, b = vertices, np.roll(vertices, -1, axis=0)
    ab = b - a
    t = np.clip(np.einsum("nvd,vd->nv", x[:, None] - a[None], ab) / np.sum(ab**2, axis=1), 0, 1)
    nearest = a[None] + t[..., None] * ab[None]
    dist = np.linalg.norm(x[:, None] - nearest, axis=2).min(axis=1)
    return np.where(MPath(vertices).contains_points(x), -dist, dist)


def ellipsoid_distance(cfg, x):
    """Approximate signed distance of the points ``x`` (``f64[N, 3]``) to the start
    ellipsoid of ``cfg`` (negative inside): semi-axes ``a = chord / 2`` (x) and
    ``initial_thickness x a`` (y, z), ``chord`` 0 = the case sphere's volume, about the
    case's centre, pitched nose-up (the ``-x`` end toward ``+y``) by ``initial_aoa`` degrees
    -- ``k0 (k0 - 1) / k1`` with ``k0 = |p / r|``, ``k1 = |p / r^2|``: exact on the surface
    (zero, unit gradient), a smooth distance-like field near it."""
    c = F.CASES[cfg["case"]]
    radius, centre = float(c["radius"]), np.asarray(c["centre"], float)
    ratio = cfg["initial_thickness"]
    a = 0.5 * cfg["initial_chord"] if cfg["initial_chord"] else radius / ratio ** (2.0 / 3.0)
    r = np.array([a, ratio * a, ratio * a])
    t = -np.radians(cfg["initial_aoa"])  # as polygon_vertices: the -x end turned up
    rot = np.array([[np.cos(t), -np.sin(t), 0.0], [np.sin(t), np.cos(t), 0.0], [0.0, 0.0, 1.0]])
    p = (np.asarray(x, float) - centre) @ rot  # body coordinates
    k0 = np.linalg.norm(p / r, axis=1)
    k1 = np.maximum(np.linalg.norm(p / r**2, axis=1), 1e-300)
    return k0 * (k0 - 1.0) / k1


def initial_levelset(cfg):
    grid, *_ = F.build(cfg["case"], "analytic", cfg["tracker"], "Ar", 0.0, cfg["radius_cells"])
    _coef, ls = EM.levelset_coef(jnp.float64(EM.nominal(cfg, "radius")), cfg, "radius", grid)
    if cfg.get("initial", "circle") == "ellipsoid":
        if ls.coef.ndim != 3:
            raise ValueError("--initial ellipsoid is 3-D")
        x = np.asarray(L.knots(ls))
        values = ellipsoid_distance(cfg, x).reshape(ls.coef.shape)
        return grid, dataclasses.replace(ls, coef=L.interpolate(jnp.asarray(values)))
    if cfg.get("initial", "circle") != "circle":
        if ls.coef.ndim != 2:
            raise ValueError("--initial polygons are 2-D")
        x = np.asarray(L.knots(ls))
        values = polygon_distance(polygon_vertices(cfg), x).reshape(ls.coef.shape)
        ls = dataclasses.replace(ls, coef=L.interpolate(jnp.asarray(values)))
    return grid, ls


@functools.partial(jax.jit, static_argnames=("lo", "hi"))
def _volume_at_shift(c, ls, lo, hi):
    """One compilation per box (``lo``, ``hi`` static tuples): the level set is an argument,
    so the iterates share it (a closure over ``ls`` recompiled at every projection)."""
    return L.body_volume(dataclasses.replace(ls, coef=ls.coef + c), lo, hi, 4)


def surface_grad_norm(ls) -> float:
    """The median ``|grad phi|`` at the knots within one knot spacing of the surface
    (``|phi| < h |grad phi|``): 1 for a signed distance, its drift without reinitialisation."""
    phi, grad = L.value_and_grad(ls, L.knots(ls))
    norm = np.linalg.norm(np.asarray(grad), axis=1)
    near = np.abs(np.asarray(phi)) < float(ls.h) * norm
    return float(np.median(norm[near])) if near.any() else float("nan")


def project_area(ls: LevelSet, target: float, lo, hi, n_bisect: int = 40) -> tuple[LevelSet, float]:
    """The uniform shift ``c`` of ``phi`` (a uniform normal displacement) that restores the
    body area ``target``; bisection on the monotone ``body_volume``."""
    box = (tuple(float(a) for a in lo), tuple(float(b) for b in hi))
    vol = functools.partial(_volume_at_shift, ls=ls, lo=box[0], hi=box[1])
    a, b = -ls.h * 4.0, ls.h * 4.0
    # body_volume decreases with c (phi up = body shrinks)
    for _ in range(n_bisect):
        mid = 0.5 * (a + b)
        if float(vol(mid)) > target:
            a = mid
        else:
            b = mid
    c = 0.5 * (a + b)
    return dataclasses.replace(ls, coef=ls.coef + c), c


def tangent_component(v: np.ndarray, g_area: np.ndarray) -> tuple[np.ndarray, float]:
    """``v`` without its component along ``g_area`` (coefficient space: ``g_area . dc`` is the
    first-order area change of a step ``dc``), and the removed coefficient.  ``g_area`` may be a
    stack of constraint gradients (one more leading axis): ``v`` is projected onto their common
    null space; or :func:`constraint_gradients`' ``[rows, modes]`` (two more): ``v`` corrected
    along the modes into the rows' null space (``v - B (R B)^-1 R v``).  The coefficient
    returned is the area's."""
    if g_area.ndim == v.ndim:
        nu = float(np.sum(v * g_area) / np.sum(g_area * g_area))
        return v - nu * g_area, nu
    if g_area.ndim == v.ndim + 2:
        rows, modes = (a.reshape(a.shape[0], -1) for a in g_area)
    else:
        rows = modes = g_area.reshape(g_area.shape[0], -1)
    lam = np.linalg.solve(rows @ modes.T, rows @ v.ravel())
    return v - (lam @ modes).reshape(v.shape), float(lam[0])


def constrained_gradient(g: np.ndarray, cons: np.ndarray) -> tuple[np.ndarray, float]:
    """The gradient the optimiser sees: ``g`` without its components along the constraint's
    correction directions (orthogonally; :func:`tangent_component` for a bare ``g_area`` or
    a stack).  With ``[rows, modes]`` that removes the translation part (a body's drag does
    not depend on where it sits: what there is of it is noise or the box), keeping the
    gradient smooth; the coefficient returned is the area's."""
    if cons.ndim == g.ndim + 2:
        return tangent_component(g, cons[1])
    return tangent_component(g, cons)


def smoothed_direction(grad: np.ndarray, ls: LevelSet, sigma: float, band: float) -> np.ndarray:
    """H1-smoothed gradient restricted to the coefficient band near the surface."""
    from scipy.ndimage import gaussian_filter  # noqa: PLC0415

    mask = np.asarray(L.coefficient_band(ls, band))
    g = gaussian_filter(grad * mask, sigma=sigma, mode="nearest")
    return g * mask


class Smoothing:
    """The step's regularisation (``cfg["filter"]``): ``into`` maps ``dJ/dphi`` to the gradient
    the rule sees, ``out`` maps the rule's step to the coefficient step; ``mask`` the
    variables (``None``: the band rules' own)."""

    def __init__(self, into, out, mask=None):
        self.into, self.out, self.mask = into, out, mask


def filter_radius(cfg, ls) -> float:
    """The Helmholtz radius: ``cfg["filter_radius"]`` or, 0, the band Gaussian's equivalent
    ``smooth * h / sqrt 2`` (the same second moment, :mod:`jax_dsmc.mesh.helmholtz`)."""
    return cfg["filter_radius"] or cfg["smooth"] * float(ls.h) / np.sqrt(2.0)


def _project_out(v, basis):
    """``v`` without its components along the orthonormal rows of ``basis`` (``[n, size]``)."""
    flat = v.ravel()
    return (flat - basis.T @ (basis @ flat)).reshape(v.shape)


def _then(first, second, v):
    return second(first(v))


def smoothing(cfg, ls, lo, hi, rows=None) -> Smoothing:
    """:class:`Smoothing` of ``cfg["filter"]`` at the level set ``ls``.  With the Helmholtz
    filter and constraint gradients ``rows`` (``f64[n, *coef.shape]`` with respect to ``phi``:
    the area, and the centroid with ``fix_centroid``) the constraints are kept in the design
    space: the gradient the rule sees and the rule's step are projected orthogonally onto the
    null space of ``F^T rows`` (the canonical projected gradient of the filtered formulation);
    the coefficient step ``F ds`` then keeps every constraint to first order, its correction
    directions the filtered fields ``F F^T rows`` (the band runs corrected along the raw rows
    or rigid translations, :func:`tangent_component`)."""
    if cfg["filter"] == "band":
        smooth = functools.partial(
            smoothed_direction, ls=ls, sigma=cfg["smooth"], band=cfg["band"] + ls.h
        )
        return Smoothing(smooth, smooth)
    if cfg["filter"] == "helmholtz":
        f = HZ.filter_for(ls, lo, hi, filter_radius(cfg, ls))
        if rows is None:
            return Smoothing(f.adjoint, f.forward, f.mask)
        mapped = np.stack([f.adjoint(r).ravel() for r in rows])
        basis = np.linalg.qr(mapped.T)[0].T  # orthonormal rows spanning F^T rows
        project = functools.partial(_project_out, basis=basis)
        into = functools.partial(_then, f.adjoint, project)
        out = functools.partial(_then, project, f.forward)
        return Smoothing(into, out, f.mask)
    raise ValueError(f"filter {cfg['filter']}")


def constraint_rows(g_area, coef_ndim):
    """The constraint gradients with respect to ``phi`` as a stack ``f64[n, *coef.shape]``
    from the forms :func:`constraint_gradients` returns (``None``: no active constraint)."""
    if g_area is None:
        return None
    if g_area.ndim == coef_ndim:
        return g_area[None]
    if g_area.ndim == coef_ndim + 2:
        return g_area[0]  # [rows, modes]: the rows
    return g_area


def adam_direction(g, state, k, beta1, beta2, eps=1e-30):
    """Adam's normalised step from the (smoothed, band-restricted) gradient ``g``: the
    bias-corrected first moment over the root of the bias-corrected second moment,
    elementwise.  ``state = (m, v)`` arrays shaped like ``g`` (zeros at ``k = 0``)."""
    m, v = state
    m = beta1 * m + (1.0 - beta1) * g
    v = beta2 * v + (1.0 - beta2) * g * g
    m_hat = m / (1.0 - beta1 ** (k + 1))
    v_hat = v / (1.0 - beta2 ** (k + 1))
    return m_hat / (np.sqrt(v_hat) + eps), (m, v)


FRAME_KEYS = ("step", "nrho", "u", "temp")


def window_converged(values, window: int, tol: float) -> bool:
    """True when the last ``window`` of ``values`` spread (max - min) by at most ``tol`` times
    their mean magnitude: the optimisers' stopping test (``--iterations`` is the cap)."""
    if window < 2 or len(values) < window:
        return False
    w = np.asarray(values[-window:], dtype=float)
    return bool(np.ptp(w) <= tol * abs(w.mean()))


def patience_converged(values, mean: int, patience: int, gain: float) -> bool:
    """True when the ``mean``-iterate running mean of ``values`` has not improved on its best by
    ``gain`` (relative) over the last ``patience`` windows' ends (0 = off)."""
    if patience <= 0 or len(values) < mean + patience:
        return False
    run = np.convolve(np.asarray(values, float), np.ones(mean) / mean, mode="valid")
    best, at = run[0], 0
    for i, v in enumerate(run):
        if v < best - gain * abs(best):
            best, at = v, i
    return len(run) - 1 - at >= patience


def converged_objective(cfg, history) -> bool:
    """:func:`window_converged` or :func:`patience_converged` on the rows' Lagrangian (the
    objective in projection mode)."""
    values = [r.get("lagrangian", r["objective"]) for r in history]
    return window_converged(values, cfg["converge_window"], cfg["converge_tol"]) or (
        patience_converged(
            values, cfg["converge_mean"], cfg["converge_patience"], cfg["converge_gain"]
        )
    )


PHASES = ("build", "warmup", "capture", "replay", "backward", "shape")


def _warm_path(out, i):
    return Path(out) / "warm" / f"seed{int(i)}.npz"


def save_warm(path, final):
    """A seed's final gas ``(ParticleState, CollideState)`` (the next iterate's warm start)."""
    state, cstate = final
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"p_{f.name}": np.asarray(getattr(state, f.name)) for f in dataclasses.fields(state)}
    arrays.update({f"c_{f.name}": np.asarray(getattr(cstate, f.name))
                   for f in dataclasses.fields(cstate)})  # fmt: skip
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)  # a job killed mid-write leaves the previous warm start


def load_warm(path):
    """:func:`save_warm`'s ``(state, cstate)``, or ``None`` (no file: a cold start)."""
    if not path.exists():
        return None
    z = np.load(path)
    state = ParticleState(**{k[2:]: jnp.asarray(z[k]) for k in z.files if k.startswith("p_")})
    cstate = CollideState(**{k[2:]: jnp.asarray(z[k]) for k in z.files if k.startswith("c_")})
    return state, cstate


"""The per-seed phases of :func:`EM.shape_terms` whose wall-clock seconds the history keeps
(``phase_seconds``, summed over the seeds)."""


def _shape_terms(*args):
    """:func:`EM.shape_terms`, once more from an emptied device if its memory ran out.  Over many
    iterates the kernels change size with the table widths and leave gaps: a 3-D run failed on
    a 10.8 GiB block with 11 GiB free, and passed the same iterate in a fresh process
    (2027-01-02).  The seeds repeat, so the retry is the same evaluation."""
    try:
        return EM.shape_terms(*args)
    except (ValueError, RuntimeError) as error:
        if "RESOURCE_EXHAUSTED" not in str(error):
            raise
    # past the handler: the failed call's arrays are no longer held by its traceback
    print("  device memory ran out: once more from an emptied device", flush=True)
    gc.collect()
    jax.clear_caches()
    return EM.shape_terms(*args)


def seed_terms(cfg, ls, seeds, frames_for=None, run_dir=None, heat_weights=None,
               objectives=None):  # fmt: skip
    """Per-seed coefficient gradient (pathwise + score), objective, hits and seconds of the
    seeds ``seeds`` (indices; key ``seed_start + i``), stacked.  The seed ``frames_for``
    (if in ``seeds``) also records the field movie of its forward (``cfg["frames_every"]``;
    keys ``frame_<name>``).  With ``cfg["restart_steps"] > 0`` and a run directory ``run_dir``,
    each seed starts from its own final gas of the previous iterate (``<run_dir>/warm/``,
    :func:`EM.forward`'s ``restart``) instead of the empty box: the warm-up shrinks to
    ``restart_steps`` re-equilibration steps on the new body.  ``objectives`` (names of
    ``EM.SEPARATE_OBJECTIVES``): each one's own gradient from one multi-column backward, in
    ``out["gradients"][name]`` (``out["gradient"]`` the first one's)."""
    grads, objs, hits, secs, stuck, phases, sizes, heats = [], [], [], [], [], [], [], []
    separate = {name: [] for name in objectives or ()}
    forces = []
    out = {}
    for i in seeds:
        key = jax.random.key(cfg["seed_start"] + int(i))
        t0 = time.time()
        every = cfg["frames_every"] if frames_for is not None and int(i) == frames_for else 0
        warm = cfg.get("restart_steps", 0) > 0 and run_dir is not None
        restart = load_warm(_warm_path(run_dir, i)) if warm else None
        all_terms, info, s = _shape_terms(
            cfg, key, ls, "radius", cfg["neighbors"], cfg["timing_band"], (cfg["variant"],), every,
            restart, heat_weights, objectives,
        )  # fmt: skip
        if info.get("patch_heat") is not None:
            heats.append(info["patch_heat"])
        if warm:
            save_warm(_warm_path(run_dir, i), s["final"])
        info["warm"] = restart is not None
        if objectives:
            for name in objectives:
                separate[name].append(
                    np.asarray(seed_gradient(all_terms[name][cfg["variant"]], s["volume"][name]))
                )
            grads.append(separate[objectives[0]][-1])
        else:
            grads.append(np.asarray(seed_gradient(all_terms[cfg["variant"]], s["volume"])))
        objs.append(info["objective"])
        forces.append(info["forces"])
        hits.append(info["hits"])
        stuck.append(info["stuck"])
        secs.append(time.time() - t0)
        phases.append([info.get(f"seconds_{name}", np.nan) for name in PHASES])
        sizes.append(info.get("replay_sizes", [0, 0]))
        if s["frames"] is not None:
            out.update({f"frame_{name}": s["frames"][name] for name in FRAME_KEYS})
    if heats:
        out["patch_heat"] = np.stack(heats)
    if objectives:
        out["gradients"] = {name: np.stack(g) for name, g in separate.items()}
    out.update(
        {
            "gradient": np.stack(grads),
            "objective": np.asarray(objs, dtype=float),
            "forces": np.asarray(forces, dtype=float),
            "hits": np.asarray(hits, dtype=float),
            "stuck": np.asarray(stuck, dtype=float),
            "seconds": np.asarray(secs, dtype=float),
            "phase_seconds": np.asarray(phases, dtype=float),
            "replay_sizes": np.asarray(sizes, dtype=np.int64),
        }
    )
    return out


def seed_gradient(terms, volume):
    """One seed's coefficient gradient of one objective: pathwise + score + silhouette +
    the window-edge timing term (part of the windowed objective's derivative) + the
    collision-order term + the cut-volume term (both zero without collisions)."""
    grad = terms.pathwise + terms.score + terms.silhouette + terms.timing
    if terms.order is not None:
        grad = grad + terms.order
    if volume is not None:
        grad = grad + volume
    return grad


def _combine(parts):
    grads = np.concatenate([p["gradient"] for p in parts])
    objs = np.concatenate([p["objective"] for p in parts])
    n = len(objs)
    frames = [p for p in parts if "frame_step" in p]
    return {
        "frames": {name: frames[0][f"frame_{name}"] for name in FRAME_KEYS} if frames else None,
        "gradient": grads.mean(axis=0),
        "gradient_seed_sd": float(grads.std(axis=0, ddof=1).mean()) if n > 1 else float("nan"),
        "objective": float(objs.mean()),
        "objectives": objs.tolist(),
        "objective_se": float(objs.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
        "hits": float(np.concatenate([p["hits"] for p in parts]).mean()),
        # particles deleted in concave pockets (SPARTA stuck), summed over the seeds
        "stuck": float(np.concatenate([p.get("stuck", np.zeros(1)) for p in parts]).sum()),
        "seconds": float(np.concatenate([p["seconds"] for p in parts]).sum()),
        "phase_seconds": dict(zip(PHASES, np.concatenate(
            [p.get("phase_seconds", np.full((len(p["seconds"]), len(PHASES)), np.nan))
             for p in parts]).sum(axis=0).tolist(), strict=True)),
        # the largest traced-replay (passes, lane) of the seeds (EM.replay_static)
        "replay_sizes": np.concatenate([p.get("replay_sizes", np.zeros((1, 2), np.int64))
                                        for p in parts]).max(axis=0).tolist(),
        # the seeds' mean windowed force (x the drag, y the lift), else None
        "forces": (np.concatenate([p["forces"] for p in parts]).mean(axis=0)
                   if all("forces" in p for p in parts) else None),
        # the seeds' mean heat rate per heat-lattice node (heat_patch), else None
        "patch_heat": (np.concatenate([p["patch_heat"] for p in parts]).mean(axis=0)
                       if all("patch_heat" in p for p in parts) else None),
        # each separate objective's seed-mean gradient (seed_terms(objectives=)), else None
        "gradients": ({name: np.concatenate([p["gradients"][name] for p in parts]).mean(axis=0)
                       for name in parts[0]["gradients"]}
                      if all("gradients" in p for p in parts) else None),
    }  # fmt: skip


def averaged_terms(cfg, ls, seeds, out=None, heat_weights=None, objectives=None):
    """Mean over the seeds of the coefficient gradient and the objective, in this process;
    the field movie of the first seed (``out``: the run directory of the warm starts)."""
    return _combine([seed_terms(cfg, ls, seeds, seeds[0], out, heat_weights, objectives)])


HEAT_AREA_MIN = 1e-3
"""Heat-lattice nodes with less surface than this share of the largest node's are left out
of the heat constraint (a node grazing the surface: q = Q / A is noise over nothing)."""


def heat_reference(cfg) -> float:
    """The heat constraint's unit: the free-stream stagnation heat flux of a flat, fully
    accommodating face at the body's wall temperature (W/m^2)."""
    import free_molecular as FM  # noqa: PLC0415 -- the heat runs only

    n = F.NRHO * EM.knudsen_density(cfg)
    t_wall = cfg["t_wall"] or F.T_SURF
    mass = float(EM.sd.BY_SYMBOL["Ar"].mass)
    return FM.stagnation_heat_flux(n, mass, F.TEMP, EM.stream_speed(cfg), t_wall)


def _heat_measure(coef, q_heat, ls, lo, hi, lattice, p, ref):
    """``G``: the area-weighted p-mean of the node heat flux ``max(Q, 0) / A`` over the nodes
    with surface, in units of ``ref`` (:func:`heat_terms`)."""
    area = L.surface_on_nodes(dataclasses.replace(ls, coef=coef), lo, hi, 2, lattice)
    keep = area > HEAT_AREA_MIN * jnp.max(area)
    a = jnp.where(keep, area, 1.0)
    q = jnp.where(keep, jnp.maximum(q_heat, 0.0) / a / ref, 0.0)
    total = jnp.sum(jnp.where(keep, area, 0.0))
    # floored: the p-th root's derivative is infinite at a body with no heating at all
    return jnp.maximum(jnp.sum(jnp.where(keep, area * q**p, 0.0)) / total, 1e-300) ** (1.0 / p)


def heat_terms(cfg, ls, lo, hi, q_heat):
    """``(G, dG/dcoef, dG/dQ)`` of the heat constraint at the node heat rates ``q_heat``
    (:func:`_heat_measure`; ``dG/dcoef`` through the node areas only -- the heat rates' own
    dependence on the shape is the DSMC adjoint's, by the hit weights ``dG/dQ``)."""
    lattice = EM.heat_lattice(cfg, lo, hi)
    measure = functools.partial(
        _heat_measure, ls=ls, lo=tuple(lo.tolist()), hi=tuple(hi.tolist()), lattice=lattice,
        p=float(cfg["heat_p"]), ref=heat_reference(cfg),
    )  # fmt: skip
    g, (d_coef, d_q) = jax.value_and_grad(measure, argnums=(0, 1))(ls.coef, jnp.asarray(q_heat))
    return float(g), np.asarray(d_coef), np.asarray(d_q)


def _newtonian_terms(ls, x, w):
    """The surface integrands of the Newtonian force ``-int p n ds`` (``p = 2 max(0, -n_x)^2``,
    the stream along +x) with the smoothed delta of :func:`levelset.body_perimeter`."""
    phi, grad = L.value_and_grad(ls, x)
    norm = jnp.sqrt(jnp.sum(grad**2, axis=1))
    n = grad / jnp.maximum(norm, 1e-12)[:, None]
    p = 2.0 * jnp.maximum(-n[:, 0], 0.0) ** 2
    delta = 0.5 / w / jnp.cosh(phi / w) ** 2 * norm
    return -(delta * p)[:, None] * n


NEWTON_REACH = 8.0  # half-widths of the smoothed delta kept (sech^2(8) = 5e-7)


@jax.jit
def _newtonian_forces(coef, ls, x, keep, w):
    """``sum`` of :func:`_newtonian_terms` over the points ``x`` weighted by ``keep``."""
    terms = _newtonian_terms(dataclasses.replace(ls, coef=coef), x, w)
    return jnp.sum(terms * keep[:, None], axis=0)


def _newtonian_points(ls, lo, hi):
    """:func:`levelset.body_perimeter`'s sub-grid points within :data:`NEWTON_REACH`
    half-widths of the surface (the integrand is negligible beyond), padded with zero-weight
    copies to a power of two (few recompilations), the cell volume and the half-width."""
    x, cell = L._subgrid(ls, lo, hi, 4)
    w = ls.h / 2.0
    phi = np.concatenate([np.asarray(L.value(ls, c)) for c in np.array_split(x, 64)])
    near = np.asarray(x)[np.abs(phi) < NEWTON_REACH * w]
    size = 1 << int(np.ceil(np.log2(max(len(near), 1))))
    pad = np.broadcast_to(near[:1], (size - len(near), near.shape[1]))
    keep = np.r_[np.ones(len(near)), np.zeros(size - len(near))]
    return jnp.asarray(np.concatenate((near, pad))), jnp.asarray(keep), float(cell), w


def surrogate_terms(cfg, ls, lo, hi):
    """:func:`averaged_terms`' fields for ``cfg["surrogate"] == "newtonian"``: the Newtonian
    drag (or ``-L / D`` with ``objective lift_drag``) of the body and its exact coefficient
    gradient -- no particles, a deterministic objective."""
    if cfg["surrogate"] != "newtonian":
        raise ValueError(f"surrogate {cfg['surrogate']}")
    t0 = time.time()
    x, keep, cell, w = _newtonian_points(ls, lo, hi)
    forces, vjp = jax.vjp(functools.partial(_newtonian_forces, ls=ls, x=x, keep=keep, w=w), ls.coef)
    f = np.asarray(forces, dtype=float) * cell
    weight = np.zeros_like(f)
    if cfg["objective"] == "lift_drag":
        value = -f[1] / f[0]
        weight[0], weight[1] = f[1] / f[0] ** 2, -1.0 / f[0]
    else:
        value, weight[0] = f[0], 1.0
    (grad,) = vjp(jnp.asarray(weight * cell))
    return {
        "frames": None,
        "gradient": np.asarray(grad),
        "gradient_seed_sd": float("nan"),
        "objective": float(value),
        "objectives": [float(value)],
        "objective_se": float("nan"),
        "hits": 0.0,
        "stuck": 0.0,
        "seconds": time.time() - t0,
        "phase_seconds": dict.fromkeys(PHASES, float("nan")),
        "replay_sizes": [0, 0],
        "forces": f.tolist(),
    }


def visible_devices():
    """The GPU ids this job may use: SLURM's ``ROCR_VISIBLE_DEVICES`` (AMD) /
    ``CUDA_VISIBLE_DEVICES`` (NVIDIA) or, unset, every device JAX sees."""
    for var in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        if os.environ.get(var):
            return os.environ[var].split(",")
    try:
        n = len(jax.devices("gpu"))
    except RuntimeError:
        n = 1
    return [str(i) for i in range(max(n, 1))]


def parallel_terms(cfg, ls, seeds, out: Path, k: int, argv):
    """:func:`averaged_terms` with the seeds split over ``cfg["workers"]`` subprocesses, one
    GPU each (``visible_devices()`` round-robin): every worker re-runs this script with the
    same arguments plus ``--eval-coef/--eval-seeds/--eval-out`` and writes its
    :func:`seed_terms` to an ``.npz``; the parent combines them.  The seeds a worker gets
    are fixed by its index, so the CRN property across iterates is kept."""
    workers = min(cfg["workers"], len(seeds))
    devices = visible_devices()
    coef_path = out / f"coef_{k}.npy"
    np.save(coef_path, np.asarray(ls.coef))
    procs = []
    for w in range(workers):
        mine = [str(i) for i in seeds[w::workers]]
        part = out / f"eval_{k}_w{w}.npz"
        env = dict(os.environ)
        dev = devices[w % len(devices)]
        for var in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            env[var] = dev
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        cmd = [
            sys.executable,
            "-m",
            "examples.mesh.optimize",
            *argv,
            "--workers",
            "1",
            "--eval-coef",
            str(coef_path),
            "--eval-out",
            str(part),
            "--eval-frames-for",
            str(seeds[0]),
            "--eval-seeds",
            *mine,
        ]
        # which seeds go to which GPU (the job's GPU monitor shows the worker processes there)
        print(f"  worker {w}: seeds {mine} on GPU {dev} of {devices}", flush=True)
        log = open(out / f"eval_{k}_w{w}.log", "w")  # noqa: SIM115 -- closed after wait
        procs.append(
            (subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log, part)
        )
    parts = []
    for proc, log, part in procs:
        code = proc.wait()
        log.close()
        if code != 0:
            raise RuntimeError(f"worker failed (exit {code}), see {log.name}")
        z = np.load(part)
        parts.append({key: z[key] for key in z.files})
        part.unlink()
    return _combine(parts)


def evaluate_worker(cfg, coef_path: str, seeds, out_path: str, frames_for=None, out=None):
    """Worker entry: the level set of ``coef_path`` on the seeds ``seeds`` -> ``out_path``
    (the field movie too if ``frames_for`` is one of them)."""
    print(f"worker seeds {seeds}: CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} "
          f"jax {jax.devices()}", flush=True)  # fmt: skip
    _grid, ls = initial_levelset(cfg)
    ls = dataclasses.replace(ls, coef=jnp.asarray(np.load(coef_path)))
    np.savez(out_path, **seed_terms(cfg, ls, seeds, frames_for, out))


def surface_polyline(ls: LevelSet, lo, hi, n: int = 400):
    """Zero-set contour of ``phi`` (2-D) as a list of ``[M, 2]`` arrays, for the figures."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    xs = np.linspace(lo[0], hi[0], n)
    ys = np.linspace(lo[1], hi[1], n)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    pts = jnp.asarray(np.stack([xx.ravel(), yy.ravel()], axis=1))
    phi = np.asarray(L.value(ls, pts)).reshape(n, n)
    fig, ax = plt.subplots()
    cs = ax.contour(xx, yy, phi, levels=[0.0])
    paths = [np.asarray(seg) for seg in cs.allsegs[0]]
    plt.close(fig)
    return paths


def keep_inside(ls: LevelSet, lo, hi, margin: float) -> tuple[LevelSet, int]:
    """The level set with the body kept ``margin`` away from every box face: ``phi`` at the
    knots floored at ``margin - d_face`` (``d_face`` the distance to the nearest face,
    negative outside the box), so the zero set cannot come nearer a face than ``margin``.
    The optc runs of 2026-09-23 had no such bound: the Adam bodies grew through the outflow
    face and one reached the inflow face (``inflow_shortfall``, S8 iterate 37).  Returns
    the new level set and the number of knots the floor moved (0: inactive)."""
    x = L.knots(ls)
    d_face = jnp.min(jnp.minimum(x - jnp.asarray(lo), jnp.asarray(hi) - x), axis=1)
    values = L.value(ls, x)
    floored = jnp.maximum(values, margin - d_face)
    moved = int(jnp.sum(floored > values))
    if not moved:
        return ls, 0
    coef = L.interpolate(floored.reshape(ls.coef.shape))
    return dataclasses.replace(ls, coef=coef), moved


def parse_region(text: str, centre):
    """``(kind, numbers)`` of a ``design_region`` / ``solid_region`` setting (``None`` for
    ""), the cylinder's axis through ``centre``."""
    if not text:
        return None
    kind, _, body = text.partition(":")
    numbers = [float(v) for v in body.replace(",", "_").split("_")]
    if kind == "box" and len(numbers) % 2 == 0:
        return kind, np.asarray(numbers).reshape(-1, 2)
    if kind == "cylinder" and len(numbers) == 3:
        return kind, (numbers, np.asarray(centre, float))
    raise ValueError(f"region {text!r}: box:x0_x1_y0_y1[_z0_z1] or cylinder:x0_x1_r")


def region_distance(region, x):
    """Signed distance of the points ``x`` (``f64[N, D]``) to ``region`` (negative inside;
    exact outside a box or cylinder up to the corner rounding of the max)."""
    kind, data = region
    if kind == "box":
        lo, hi = data[:, 0], data[:, 1]
        return np.max(np.maximum(lo - x, x - hi), axis=1)
    (x0, x1, radius), centre = data
    r = np.linalg.norm(x[:, 1:] - centre[1:], axis=1)
    return np.maximum(np.maximum(x0 - x[:, 0], x[:, 0] - x1), r - radius)


def hold_regions(ls: LevelSet, design, solid) -> tuple[LevelSet, int]:
    """The level set with the body inside ``design`` and containing ``solid`` (regions of
    :func:`parse_region`, either ``None``): ``phi`` at the knots floored at the signed distance
    to ``design`` and capped at the signed distance to ``solid``, each bound clipped to one
    knot spacing (farther out only the sign matters; the far field's clamped values stay).
    Returns the level set and the number of knots moved."""
    if design is None and solid is None:
        return ls, 0
    x = np.asarray(L.knots(ls))
    values = np.asarray(L.value(ls, jnp.asarray(x)))
    held = values
    h = float(ls.h)
    if design is not None:
        held = np.maximum(held, np.minimum(region_distance(design, x), h))
    if solid is not None:
        held = np.minimum(held, np.maximum(region_distance(solid, x), -h))
    moved = int(np.sum(held != values))
    if not moved:
        return ls, 0
    coef = L.interpolate(jnp.asarray(held.reshape(ls.coef.shape)))
    return dataclasses.replace(ls, coef=coef), moved


def constrain(ls, area0, lo, hi, margin, shift, passes: int = 12):
    """Area and face margin together: alternate :func:`keep_inside` and
    :func:`project_area` (the floor removes area next to a face, the uniform shift restores
    it elsewhere) until the floor no longer moves a knot, ending on the floor (the margin is
    exact, the area to the last pass's residual).  Returns ``(ls, total shift, knots the
    first floor moved)``."""
    ls, first = keep_inside(ls, lo, hi, margin)
    moved = first
    for _ in range(passes):
        if not moved:
            break
        ls, extra = project_area(ls, area0, lo, hi)
        shift += extra
        ls, moved = keep_inside(ls, lo, hi, margin)
    return ls, shift, first


FLOOR_BAND = 0.05  # the floor is active within this fraction of the floor area above it


def floor_active(g, g_area, area, area0, rule):
    """``area_mode floor``'s ``(g_area, g, multiplier)``: MMA (``rule``) takes the inequality
    itself (the true ``g_area``, ``g`` unchanged); for the optax rules the constraint is active
    -- the step and the moments tangent to the area, as ``tangent`` -- only within
    :data:`FLOOR_BAND` of the floor and when the descent step removes area (``g . g_area > 0``),
    else ``g_area`` is ``None`` (as ``none``)."""
    if rule:
        return g_area, g, 0.0
    if area > area0 * (1.0 + FLOOR_BAND) or float(np.sum(g * g_area)) <= 0.0:
        return None, g, 0.0
    g, nu = constrained_gradient(g, g_area)
    return g_area, g, nu


GUARD_MARGIN = 0.25
"""The topology guard's held knot value, in knot spacings (``phi`` units)."""


def knot_values(ls) -> np.ndarray:
    """``phi`` at the knots, ``f64[m_1, ..., m_D]``."""
    return np.asarray(L.value(ls, L.knots(ls))).reshape(ls.coef.shape)


def topology_guard(old, new):
    """``new`` with its inside's face-connected components on the knots kept as ``old``'s
    (:func:`jax_dsmc.mesh.topology.guard`): returns the level set and the guard's counts."""
    values, counts = T.guard(knot_values(old), knot_values(new), GUARD_MARGIN * float(new.h))
    del counts["pieces"]  # the row's own count, after the recentring
    if counts["held_inside"] or counts["held_outside"]:
        new = dataclasses.replace(new, coef=L.interpolate(jnp.asarray(values)))
    return new, counts


def thickness_min(cfg, ls) -> float:
    """The thickness penalty's depth: ``thickness_min``, 0 = two knot spacings."""
    return cfg["thickness_min"] or 2.0 * float(ls.h)


def thinness_and_gradient(cfg, ls, lo, hi, iterate):
    """``(T, dT/dcoef)``: :func:`levelset.body_thinness` (on the surface band) for
    ``thickness_method`` "probe", the spread-skeleton penalty (:mod:`jax_dsmc.mesh.skeleton`,
    ``r_s`` half of :func:`thickness_min`, the threshold ramped to 1) for "skeleton"."""
    depth = thickness_min(cfg, ls)
    if cfg["thickness_method"] == "skeleton":
        threshold = (SK.ramp(iterate, cfg["thickness_ramp_start"], cfg["thickness_ramp_end"])
                     if cfg["thickness_ramp_end"] > 0 else 1.0)  # fmt: skip
        t, g = SK.penalty_and_gradient(
            ls, lo, hi, threshold, SK.settings(0.5 * depth, cfg["thickness_tip_angle"])
        )
        return t, np.asarray(g)
    if cfg["thickness_method"] != "probe":
        raise ValueError(f"unknown thickness_method {cfg['thickness_method']!r}")
    t, g = L.thinness_and_gradient(ls, lo, hi, depth, 4)
    return t, np.asarray(g)


def after_step(stepped, mode, area0, lo, hi, keepout, centroid0=None, reinit=True):
    """Reinitialise the stepped level set (``reinit``), then the constraints: ``projection``
    restores the area by a uniform shift (with the face margin, :func:`constrain`);
    ``lagrangian`` / ``penalty`` only apply the face margin (the area is in the differentiated
    objective); ``floor`` restores the area only when the step left it below ``area0``.
    Returns ``(ls, area shift, knots the face floor moved)``."""
    # reinitialise first: the uniform shift of the projection keeps |grad phi| = 1 (without,
    # the shift is uniform in phi, a normal displacement c / |grad phi|)
    new = L.reinitialise(stepped) if reinit else stepped
    if centroid0 is not None:
        new, _err = project_centroid(new, centroid0, lo, hi)
    if mode in ("lagrangian", "penalty", "none", "floor"):
        clipped = 0
        if keepout > 0.0:
            new, clipped = keep_inside(new, lo, hi, keepout)
        if mode != "floor" or float(L.body_volume(new, lo, hi, 4)) >= area0:
            return new, 0.0, clipped
        # floor: a step that undershot it, restored by the uniform shift (and the margin)
        new, shift = project_area(new, area0, lo, hi)
        if keepout > 0.0:
            return constrain(new, area0, lo, hi, keepout, shift)
        return new, shift, clipped
    new, shift = project_area(new, area0, lo, hi)
    if keepout > 0.0:
        return constrain(new, area0, lo, hi, keepout, shift)
    return new, shift, 0


def run(cfg, out: Path, argv=()):  # noqa: PLR0912, PLR0915 -- one optimiser loop, kept whole
    out.mkdir(parents=True, exist_ok=True)
    hist_path = out / "history.json"
    saved = json.loads(hist_path.read_text()) if hist_path.exists() else None
    history = saved["rows"] if saved else []
    grid, ls = initial_levelset(cfg)
    lo, hi = np.asarray(grid.lo), np.asarray(grid.hi)
    centre = F.CASES[cfg["case"]]["centre"]
    design = parse_region(cfg["design_region"], centre)
    solid = parse_region(cfg["solid_region"], centre)
    if (design or solid) and cfg["recentre"]:
        raise ValueError("--design-region / --solid-region fix the body's place: --recentre 0")
    if history:
        # coef_k.npy is the level set *entering* iterate k
        ls = dataclasses.replace(ls, coef=jnp.asarray(np.load(out / f"coef_{len(history)}.npy")))
    else:
        if cfg["start_shift"]:
            ls = translate(ls, np.array([cfg["start_shift"]] + [0.0] * (ls.coef.ndim - 1)))
        ls, _ = hold_regions(ls, design, solid)  # the start body in its regions too
        np.save(out / "coef_0.npy", np.asarray(ls.coef))
    area0 = saved["area_target"] if saved else float(L.body_volume(ls, lo, hi, 4))
    if not saved and cfg["area_ref"] > 0.0:
        area0 = float(cfg["area_ref"])  # a fixed reference volume (the sphere's)
    if not saved and cfg["area_mode"] == "floor":
        area0 *= cfg["area_floor"]
    # the initial body's (coef_0), also for a run resumed with the constraint newly on
    coef0 = jnp.asarray(np.load(out / "coef_0.npy"))
    centroid0 = (saved or {}).get("centroid_target") or np.asarray(
        _centroid_of_coef(coef0, ls, lo, hi)
    ).tolist()
    seeds = list(range(cfg["seeds_per_iterate"]))
    t_start = time.time()
    k = len(history)
    adam_state = (np.zeros(np.asarray(ls.coef).shape), np.zeros(np.asarray(ls.coef).shape))
    if history and cfg["optimizer"] == "adam" and (out / "adam_state.npz").exists():
        z = np.load(out / "adam_state.npz")
        adam_state = (z["m"], z["v"])
    rule = cfg["optimizer"] in OZ.RULES
    # the optax arms (optax_rules, 2026-10-21): their state is optax's, saved as its leaves
    ox = cfg["optimizer"].startswith("ox_")
    ox_path = out / "optax_state.npz"
    ox_ctx = ox_tx = ox_state = None
    if ox:
        import optax_rules as OX  # noqa: PLC0415 -- optax is needed by these arms only

        ox_ctx = OX.Context()
        ox_tx = OX.build(cfg["optimizer"], ox_ctx, cfg["step"])
        fresh = ox_tx.init(jnp.asarray(ls.coef))
        ox_state = OX.load_state(ox_path, fresh) if history else fresh
    state_path = out / "opt_state.npz"
    rule_state = OZ.load_state(state_path) if history else {}
    rule_state["area0"] = area0
    perimeter_ref = saved.get("perimeter_ref") if saved else None
    thickness_ref = saved.get("thickness_ref") if saved else None
    lam = cfg["thickness"]  # the thickness multiplier
    if history:
        lam = history[-1].get("thickness_multiplier_next", lam)
    heat_on = cfg["heat_cap"] > 0.0
    if heat_on and (cfg["heat_patch"] <= 0.0 or cfg["workers"] > 1 or cfg["surrogate"]):
        raise ValueError("--heat-cap needs --heat-patch > 0, --workers 1 and the DSMC objective")
    mu_heat = cfg["heat_multiplier"]
    heat_ref = saved.get("heat_ref") if saved else None
    heat_g0 = saved.get("heat_g0") if saved else None
    if heat_g0 is None and cfg["heat_g_ref"] > 0.0:
        heat_g0 = float(cfg["heat_g_ref"])  # a fixed G_0 (the sphere's)
    q_prev = None  # the previous iterate's seed-mean node heat rates (heat_<k>.npy)
    if history and heat_on:
        mu_heat = history[-1].get("heat_multiplier_next", mu_heat)
        if (out / f"heat_{len(history) - 1}.npy").exists():
            q_prev = np.load(out / f"heat_{len(history) - 1}.npy")
    lift_on = cfg["lift_min"] > 0.0
    if lift_on and (cfg["objective"] != "drag_lift" or cfg["surrogate"] or cfg["workers"] > 1):
        raise ValueError(
            "--lift-min needs --objective drag_lift, --workers 1 and the DSMC objective"
        )
    nu_lift = cfg["lift_multiplier"]
    if history:
        nu_lift = history[-1].get("lift_multiplier_next", nu_lift)
    lift_ref = saved.get("lift_ref") if saved else None  # D_0
    if lift_ref is None and cfg["lift_ref"] > 0.0:
        lift_ref = float(cfg["lift_ref"])  # a fixed D_0 (the sphere's)
    if heat_ref is None and lift_ref is not None:
        heat_ref = lift_ref
    constrained = cfg["constraints"] != "penalty"
    check_constraints(cfg, lift_on, heat_on)
    if constrained:  # the constraints are the optimiser's: no multiplier terms
        nu_lift = mu_heat = 0.0
    mode = cfg["area_mode"]
    if cfg["fix_centroid"] and mode != "tangent":
        raise ValueError("--fix-centroid needs --area-mode tangent")
    if (rule or ox) and mode not in ("tangent", "none", "floor"):
        raise ValueError(f"--optimizer {cfg['optimizer']} needs --area-mode tangent, none or floor")
    if mode == "floor" and not (ox or cfg["optimizer"] in ("mma", "mma_s")):
        raise ValueError("--area-mode floor needs an ox_* rule or mma / mma_s")
    if saved and saved["config"].get("area_mode", "projection") != mode:
        raise ValueError(f"{out} was run with area_mode {saved['config'].get('area_mode')}")
    if mode not in ("projection", "lagrangian", "penalty", "tangent", "none", "floor"):
        raise ValueError(f"area_mode {mode}")
    if cfg["filter"] != "band" and not (ox or cfg["optimizer"] in ("mma", "mma_s")):
        raise ValueError(f"--filter {cfg['filter']} needs an ox_* rule or mma / mma_s")
    price = area_price(cfg)
    mu = cfg["area_penalty"] * price / area0
    nu = history[-1]["area_multiplier_next"] if history and mode == "lagrangian" else -price
    if mode == "penalty":
        nu = cfg["area_linear"] * price
    while k < cfg["iterations"] and not converged_objective(cfg, history):
        t0 = time.time()
        # the trust region's re-evaluation on new seeds after a rejection at its floor
        # (optimizers.judge) moves every later iterate to the next seeds; the warm starts of
        # the new seed indices begin from the empty box
        shift = int(rule_state.get("seed_shift", 0)) if rule else 0
        iterate_seeds = [shift + i for i in seeds]
        if cfg["surrogate"]:
            avg = surrogate_terms(cfg, ls, lo, hi)
        elif cfg["workers"] > 1:
            avg = parallel_terms(cfg, ls, iterate_seeds, out, k, argv)
        else:
            heat_weights = None
            if constrained:
                # the drag, the lift and the heat measure G each with its own gradient, one
                # backward; G's node weights dG/dQ at the previous iterate's heat (lagged; the
                # first iterate has none: its heat constraint is taken without a gradient)
                separate = ("drag",) + (("lift",) if lift_on else ())
                if heat_on and q_prev is not None:
                    separate += ("heat",)
                    heat_weights = heat_terms(cfg, ls, lo, hi, q_prev)[2]
                avg = averaged_terms({**cfg, "lift_weight": 0.0}, ls, iterate_seeds, out,
                                     heat_weights, separate)  # fmt: skip
            else:
                if heat_on and q_prev is not None and heat_ref is not None:
                    # dJ/dQ of the penalty at the previous iterate's heat (lagged, seed-averaged)
                    heat_weights = mu_heat * heat_ref * heat_terms(cfg, ls, lo, hi, q_prev)[2]
                # the lift multiplier's weight in this iterate's objective D - nu L
                avg = averaged_terms({**cfg, "lift_weight": nu_lift}, ls, iterate_seeds, out,
                                     heat_weights)  # fmt: skip
        g = avg["gradient"]
        if cfg["save_gradient"]:
            np.save(out / f"grad_{k}.npy", np.asarray(g, dtype=np.float32))
        # stop rather than step: one nan spreads over the whole field through the filter,
        # and the run then spends its remaining iterates on nan (2026-10-27, a flat patch)
        if not (np.all(np.isfinite(np.asarray(g))) and np.isfinite(avg["objective"])):
            raise FloatingPointError(f"iterate {k}: non-finite objective or shape gradient")
        objective = avg["objective"]
        objectives = np.asarray(avg["objectives"], float)
        lift_now = None
        if lift_on:
            drag_now, lift_now = (float(f) for f in avg["forces"][:2])
            if lift_ref is None:
                lift_ref = drag_now
            lift_cap = cfg["lift_min"] * lift_ref
            nu_lift_next = max(0.0, nu_lift + cfg["lift_rate"] * (lift_cap - lift_now) / lift_ref)
            if constrained:
                nu_lift_next = 0.0
            # the Lagrangian D + nu (L_min - L): the seeds' D - nu L plus the constant
            objective = objective + nu_lift * lift_cap
            objectives = objectives + nu_lift * lift_cap
        perimeter = None
        if cfg["perimeter"] > 0.0:
            perimeter, g_perimeter = perimeter_and_gradient(ls, lo, hi)
            if perimeter_ref is None:
                perimeter_ref = [avg["objective"], perimeter]
            weight = cfg["perimeter"] * perimeter_ref[0] / perimeter_ref[1]
            objective = objective + weight * perimeter
            objectives = objectives + weight * perimeter
            g = g + weight * g_perimeter
        thinness = None
        if cfg["thickness"] > 0.0 or cfg["thickness_rate"] > 0.0:
            thinness, g_thin = thinness_and_gradient(cfg, ls, lo, hi, k)
            if thickness_ref is None:
                lift = cfg["objective"] == "lift_drag"
                thickness_ref = 1.0 if lift else float(lift_ref or avg["objective"])
            weight = lam * thickness_ref
            lam_next = (lam if cfg["thickness_method"] == "skeleton" else
                        max(0.0, lam + cfg["thickness_rate"] * (thinness - cfg["thickness_tol"])))
            objective = objective + weight * thinness
            objectives = objectives + weight * thinness
            g = g + weight * g_thin
        heat_g = None
        if heat_on:
            q_heat = np.asarray(avg["patch_heat"])
            np.save(out / f"heat_{k}.npy", q_heat)
            heat_g, g_heat_area, _dq = heat_terms(cfg, ls, lo, hi, q_heat)
            if heat_ref is None:
                heat_ref = float(lift_ref or avg["objective"])  # D_0
            weight = mu_heat * heat_ref
            if heat_g0 is None:
                heat_g0 = heat_g
            cap = cfg["heat_cap"] * (heat_g0 if cfg["heat_cap_relative"] else 1.0)
            mu_heat_next = (
                0.0 if constrained else max(0.0, mu_heat + cfg["heat_rate"] * (heat_g - cap))
            )
            objective = objective + weight * heat_g
            objectives = objectives + weight * heat_g
            g = g + weight * g_heat_area
            q_prev = q_heat
        cons = []
        if constrained:
            cons = constraint_set(
                cfg, avg["gradients"],
                None if lift_now is None else (lift_now, lift_cap, lift_ref),
                None if heat_g is None else (heat_g, cap, g_heat_area),
            )  # fmt: skip
        g_full = g
        area_err = 0.0
        if mode in ("lagrangian", "penalty"):
            area_now, g_area = area_and_gradient(ls, lo, hi)
            area_err = area_now - area0
            g = g + (nu + mu * area_err) * g_area
        elif mode == "tangent":
            area_now, g_area = area_and_gradient(ls, lo, hi)
            area_err = area_now - area0
            # with fix_centroid the area and centroid rows and their correction directions
            g_area = constraint_gradients(ls, lo, hi, g_area, cfg)
            # the KKT gradient: Adam's moments then track the constrained gradient too
            g, nu = constrained_gradient(g, g_area)
        elif mode == "floor":
            area_now, g_area = area_and_gradient(ls, lo, hi)
            area_err = area_now - area0
            g_area, g, nu = floor_active(g, g_area, area_now, area0, rule)
        else:
            g_area = None  # area_mode none (projection: the step's shift after it)
        extra = {}
        kcfg = dict(cfg, step=decayed_step(cfg, k))  # the iterate's step
        if rule:
            from_ls, delta, predicted, rule_state, extra = rule_step(
                kcfg, ls, g, g_full, g_area, objectives, rule_state, k, lo, hi, cons
            )
            OZ.save_state(state_path, rule_state)
            scale, eta = float(np.abs(delta).max()), 1.0
            stepped = dataclasses.replace(from_ls, coef=from_ls.coef + jnp.asarray(delta))
            direction = None
        elif ox:
            active, restore = [], None
            if cfg["filter"] == "helmholtz":
                # the constraints projected in the design space (smoothing's rows), none after
                rows = constraint_rows(g_area, ls.coef.ndim)
                if cons:  # --constraints project: the active lift / heat rows beside
                    rows, active = with_active_rows(rows, cons, g, cfg["constraint_band"])
                sm, g_tangent = smoothing(cfg, ls, lo, hi, rows), None
            else:
                sm, g_tangent = smoothing(cfg, ls, lo, hi), g_area
            delta, ox_state = OX.step(ox_tx, ox_state, ox_ctx, g, ls, g_tangent, kcfg, sm)
            OX.save_state(ox_path, ox_state)
            if cons:
                restore = restoration_step(cfg, ls, lo, hi, cons, kcfg["step"])
                delta = delta + restore
            scale, eta = float(np.abs(delta).max()), 1.0
            stepped = dataclasses.replace(ls, coef=ls.coef + jnp.asarray(delta))
            direction = None
            predicted = float(np.sum(g * delta))
            extra = {"step_max": scale}
            if cons:
                extra.update(active_constraints=active,
                             restore_max=float(np.abs(restore).max()))  # fmt: skip
        else:
            direction = smoothed_direction(g, ls, cfg["smooth"], cfg["band"] + ls.h)
        if cfg["optimizer"] == "adam":
            # Adam's elementwise-normalised step has unit scale: `step` is its learning
            # rate, i.e. the largest coefficient change per iterate, like the GD step
            direction, adam_state = adam_direction(
                direction, adam_state, k, cfg["adam_beta1"], cfg["adam_beta2"]
            )
            np.savez(out / "adam_state.npz", m=adam_state[0], v=adam_state[1])
            # the elementwise normalisation undoes the H1 smoothing (at k = 0 it is exactly
            # sign(g): +-step jumps where g changes sign, overhangs a particle bounces in
            # until the tracker's event budget runs out -- `wall_recrossed` on every optc Adam
            # run, 2026-09-23), so the step itself is smoothed again
            direction = smoothed_direction(direction, ls, cfg["smooth"], cfg["band"] + ls.h)
        if mode == "tangent" and not (rule or ox):
            # the step itself: first-order area preserving
            direction, _ = tangent_component(direction, g_area)
        if not (rule or ox):
            scale = float(np.abs(direction).max())
            eta = kcfg["step"] / max(scale, 1e-300)
            stepped = dataclasses.replace(ls, coef=ls.coef - eta * jnp.asarray(direction))
            # predicted first-order decrease: g . delta coef (before the area projection)
            predicted = float(-eta * np.sum(g * direction))
        reinit = cfg["reinit_every"] > 0 and (k + 1) % cfg["reinit_every"] == 0
        new, shift, clipped = after_step(
            stepped, mode, area0, lo, hi, cfg["keepout"],
            centroid0 if cfg["fix_centroid"] else None, reinit,
        )  # fmt: skip
        new, region_knots = hold_regions(new, design, solid)
        topology = {}
        if cfg["topology_guard"]:
            new, topology = topology_guard(ls, new)
        recentred = [0] * new.coef.ndim
        if cfg["recentre"]:
            new, n = recentre(new, centroid0, lo, hi)
            recentred = n.tolist()
            if n.any():
                # the optimiser's per-coefficient state moves with the body
                shape = np.asarray(new.coef).shape
                if ox:
                    ox_state = shift_state(ox_state, n, shape)
                    OX.save_state(ox_path, ox_state)
                if rule:
                    rule_state = shift_state(rule_state, n, shape)
                    OZ.save_state(state_path, rule_state)
                if cfg["optimizer"] == "adam":
                    adam_state = shift_state(adam_state, n, shape)
                    np.savez(out / "adam_state.npz", m=adam_state[0], v=adam_state[1])
        area = float(L.body_volume(new, lo, hi, 4))
        nu_next = nu + mu * (area - area0) if mode == "lagrangian" else nu
        row = {
            "iterate": k,
            "optimizer": cfg["optimizer"],
            "objective": avg["objective"],
            "objective_se": avg["objective_se"],
            "objectives": avg["objectives"],
            "seeds": iterate_seeds,
            "gradient_seed_sd": avg["gradient_seed_sd"],
            "hits": avg["hits"],
            "stuck": avg["stuck"],
            "area": float(L.body_volume(ls, lo, hi, 4)),
            "area_after_step": area,
            "centroid": np.asarray(_centroid_of_coef(ls.coef, ls, lo, hi)).tolist(),
            "grad_norm": float(np.linalg.norm(g)),
            "direction_max": scale,
            "eta": eta,
            "area_shift": shift,
            "keepout_knots": clipped,
            "region_knots": region_knots,
            "reinitialised": reinit,
            "surface_grad_norm": surface_grad_norm(new),
            "recentred_knots": recentred,
            "predicted_decrease": predicted,
            "step_size": kcfg["step"],
            "seconds": time.time() - t0,
            "phase_seconds": avg["phase_seconds"],
            "replay_sizes": avg["replay_sizes"],
            **extra,
        }
        if perimeter is not None:
            row.update(perimeter=perimeter, penalised_objective=objective)
        if thinness is not None:
            row.update(thinness=thinness, penalised_objective=objective, thickness_multiplier=lam,
                       thickness_multiplier_next=lam_next)  # fmt: skip
            lam = lam_next
        if lift_now is not None:
            row.update(drag=drag_now, lift=lift_now, lift_target=lift_cap,
                       penalised_objective=objective, lift_multiplier=nu_lift,
                       lift_multiplier_next=nu_lift_next)  # fmt: skip
            nu_lift = nu_lift_next
        if heat_g is not None:
            row.update(heat_measure=heat_g, penalised_objective=objective,
                       heat_multiplier=mu_heat, heat_multiplier_next=mu_heat_next)  # fmt: skip
            mu_heat = mu_heat_next
        if cons:
            row.update(constraint_values={name: c for name, c, _ in cons},
                       constraints=cfg["constraints"])  # fmt: skip
        row.update(pieces=T.pieces(knot_values(new)), **topology)
        if mode in ("tangent", "floor"):
            row.update(area_multiplier=nu, area_error=area_err)
        if mode in ("lagrangian", "penalty"):
            row.update(
                area_multiplier=nu,
                area_multiplier_next=nu_next,
                area_penalty_mu=mu,
                area_error=area_err,
                lagrangian=avg["objective"] + nu * area_err + 0.5 * mu * area_err**2,
            )
        history.append(row)
        np.save(out / f"coef_{k + 1}.npy", np.asarray(new.coef))
        if avg["frames"] is not None:
            np.savez(out / f"frames_{k}.npz", **avg["frames"])
        hist_path.write_text(
            json.dumps(
                {
                    "config": cfg,
                    "backward_basis": ensemble_backward.VIRTUAL_BASIS,
                    "area_target": area0,
                    "centroid_target": centroid0,
                    "perimeter_ref": perimeter_ref,
                    "thickness_ref": thickness_ref,
                    "heat_ref": heat_ref,
                    "heat_g0": heat_g0,
                    "lift_ref": lift_ref,
                    "converged": converged_objective(cfg, history),
                    "rows": history,
                    "elapsed": time.time() - t_start,
                },
                indent=1,
            )
            + "\n"
        )
        print(
            f"iterate {k}: J = {row['objective']:.5g} ± {row['objective_se']:.2g}  area {row['area']:.4f} "
            f"-> {area:.4f} (shift {shift:+.4f})  |g| {row['grad_norm']:.3g}  predicted dJ {predicted:+.3g}  "
            f"hits {row['hits']:.0f}  stuck {row['stuck']:.0f}  {row['seconds']:.0f}s",
            flush=True,
        )
        ls, nu = new, nu_next
        k += 1
    if converged_objective(cfg, history):
        print(f"converged after {len(history)} iterates", flush=True)


def plot(cfg, out: Path, path_fig: str):
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    hist = json.loads((out / "history.json").read_text())
    rows = hist["rows"]
    grid, ls0 = initial_levelset(cfg)
    lo, hi = np.asarray(grid.lo), np.asarray(grid.hi)
    n = len(rows)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    cmap = plt.get_cmap("viridis")
    shown = sorted({0, n, *range(0, n + 1, max(1, n // 6))})
    for k in shown:
        p = out / f"coef_{k}.npy"
        if not p.exists():
            continue
        ls = dataclasses.replace(ls0, coef=jnp.asarray(np.load(p)))
        for j, seg in enumerate(surface_polyline(ls, lo, hi)):
            axes[0].plot(
                seg[:, 0],
                seg[:, 1],
                color=cmap(k / max(n, 1)),
                lw=1.2,
                label=f"iterate {k}" if j == 0 else None,
            )
    axes[0].set_aspect("equal")
    axes[0].set_xlim(lo[0], hi[0])
    axes[0].set_ylim(lo[1], hi[1])
    axes[0].set_title("zero set of phi (flow from the left)", fontsize=9)
    axes[0].legend(fontsize=6)
    it = [r["iterate"] for r in rows]
    axes[1].errorbar(
        it,
        [r["objective"] for r in rows],
        yerr=[r["objective_se"] for r in rows],
        fmt="o-",
        ms=3,
        capsize=2,
    )
    axes[1].set_xlabel("iterate")
    axes[1].set_ylabel("windowed drag J (N/m)")
    axes[1].set_title(f"drag, {cfg['seeds_per_iterate']} CRN seeds per iterate", fontsize=9)
    axes[2].plot(it, [r["area"] for r in rows], "o-", ms=3, label="area")
    axes[2].axhline(hist["area_target"], color="0.5", ls="--", label="target")
    axes[2].set_xlabel("iterate")
    axes[2].set_ylabel("body area")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path_fig, dpi=130)
    plt.close(fig)
    print("wrote", path_fig)


PRE_CUBIC_BASIS = "cell:quad:adapt1.5:align0.9:both"
"""The backward basis of the histories written before ``backward_basis`` was recorded
(2026-10-11 .. 10-12; older finished runs used the per-query ``quadratic_full``)."""


def resumed_basis(out: Path, asked):
    """The backward basis of run ``out``: a resumed run keeps the one it started with (its
    history's ``backward_basis``, :data:`PRE_CUBIC_BASIS` if it predates the record) and
    asking for another raises; a new run takes ``asked`` or the shipped default."""
    path = out / "history.json"
    if not path.exists():
        return asked or ensemble_backward.CELL_BASIS
    basis = json.loads(path.read_text()).get("backward_basis", PRE_CUBIC_BASIS)
    if asked not in (None, basis):
        raise ValueError(f"{out} was run with backward basis {basis}, not {asked}")
    return basis


def parse_bool(text: str) -> bool:
    """A boolean flag's value (``type=bool`` would read ``"false"`` as True)."""
    if text.lower() in ("1", "true", "yes"):
        return True
    if text.lower() in ("0", "false", "no"):
        return False
    raise argparse.ArgumentTypeError(f"not a boolean: {text}")


def cli_type(default):
    """The argparse ``type`` of a config entry with this default."""
    return parse_bool if isinstance(default, bool) else type(default)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    cfg = default_config()
    for k, v in cfg.items():
        p.add_argument(f"--{k.replace('_', '-')}", type=cli_type(v), default=v)
    p.add_argument("--pullback", default="virtual", choices=("virtual", "sequential"))
    # the SPARTA circle is collisionless (Natt = 0): the virtual pull-back's partners do no
    # work there, so the cheap setting of the phase-D artifacts (1 x 2) is the default
    p.add_argument("--substeps", type=int, default=1)
    p.add_argument("--partners", type=int, default=2)
    p.add_argument(
        "--backward-basis",
        default=None,
        help="field fit of the virtual pull-back (jax_dsmc.cell_fit; quadratic_full: per query); "
        "default: a resumed run's own, else ensemble_backward.CELL_BASIS",
    )
    p.add_argument("--plot", action="store_true", help="only draw the figure from the artifacts")
    # worker mode of `parallel_terms` (internal): evaluate one level set on some seeds
    p.add_argument("--eval-coef", default=None, help=argparse.SUPPRESS)
    p.add_argument("--eval-seeds", type=int, nargs="*", default=None, help=argparse.SUPPRESS)
    p.add_argument("--eval-out", default=None, help=argparse.SUPPRESS)
    p.add_argument("--eval-frames-for", type=int, default=None, help=argparse.SUPPRESS)
    argv = list(sys.argv[1:] if argv is None else argv)
    args = p.parse_args(argv)
    cfg = {k: getattr(args, k) for k in cfg}
    out = Path(RESULTS) / cfg["tag"]
    basis = resumed_basis(out, args.backward_basis)
    ensemble_backward.configure(args.pullback, args.substeps, args.partners, "staged", basis)
    if args.eval_coef is not None:
        evaluate_worker(
            cfg, args.eval_coef, args.eval_seeds, args.eval_out, args.eval_frames_for, out
        )
        return
    if args.plot:
        plot(cfg, out, figure_path("optc", f"optimize_{cfg['tag']}.png"))
        return
    run(cfg, out, argv)


if __name__ == "__main__":
    main()
    # everything is on disk (history.json, coef_k, opt_state); leave without the interpreter's
    # teardown: the converged M 10 optrules jobs (2026-10-19, H200 MIG) printed "converged"
    # and then hung in it until the job's time limit
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
