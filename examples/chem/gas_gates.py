"""The remaining gas-phase gates of the chemistry plan (F1-F4a), one sub-command each.

    python3 -m examples.chem.gas_gates GATE [--seeds 16] [--output DIR]

============  ====================================================================================
``diffusion``  Ar self and Ar-He mutual diffusion, against SPARTA and Bird's measured values
``rates``      every dissociation, exchange and recombination rate, counted and not performed
``relax``      rotational and vibrational relaxation, CO2 level populations
``reactor``    reacting 0-D boxes (air, N2, recombination), also with ``two_stage``
``options``    ``channel_choice = "normalised"`` takes the same decisions while total P <= 1
``tube``       the coldest tenth of the shock tube, new seeds (pre-registered, see ``cold``)
``inflow``     per-species inflow fluxes against theory; reacting tube with inflow and outflow
``devices``    GPU against CPU decisions; ``vmap`` over seeds against a loop
``sparta``     the new SPARTA references, many processes at a time
``report``     every comparison again from the stored samples; runs nothing
============  ====================================================================================

Each gate stores per-seed samples in ``DIR`` as it goes (a finished seed is not run again) and
prints verdicts where the reference exists.  Pass: means within 2 combined standard errors and
standard errors of at most 1 % (``reference/compare.py``).  With some hundred quantities a few
fail by chance.  An invalid run raises.  A reference in ``DIR/sparta`` (the ``sparta``
sub-command) replaces the one in ``sparta/results``.  ``--tiny`` exercises the code only.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import os
import sys
import time
from math import erf, exp, pi, sqrt
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "sparta"), str(HERE / "reference")]

import bird  # noqa: E402
import cases  # noqa: E402
import compare  # noqa: E402
import gas_boxes as gb  # noqa: E402
import shock_tube as st  # noqa: E402

from jax_dsmc import inflow, initialize  # noqa: E402
from jax_dsmc.chem import energy, rounds  # noqa: E402
from jax_dsmc.constants import K_BOLTZ  # noqa: E402
from jax_dsmc.state import species_mass  # noqa: E402
from jax_dsmc.validation import require_valid  # noqa: E402

OUTPUT = "examples/mesh/cluster/logs/chemfwd"
MIN_SEEDS = 8
"""Below this the standard errors are too rough for a verdict: only differences are printed."""
RESULTS = HERE / "sparta" / "results"

RATE_CASES = tuple(
    f"chem_rates_{gas}_{word}"
    for gas in ("n2_10k", "no_o_5k", "air_10k", "air_20k", "recomb_5k", "recomb_10k")
    for word in ("partial", "total")
)
RELAX_CASES = (
    "relax_const",
    "relax_const_maxwell",
    "relax_variable",
    *(f"vib_rate_{t}k_{style}" for t in (3, 6, 12) for style in ("smooth", "discrete")),
)
REACTORS = {  # arm: (SPARTA case, options)
    "air": ("reactor_air", {}),
    "air_two_stage": ("reactor_air", {"dissociation_scatter": "two_stage"}),
    "n2": ("reactor_n2", {}),
    "n2_two_stage": ("reactor_n2", {"dissociation_scatter": "two_stage"}),
    "recomb": ("reactor_recomb", {}),
    "recomb_two_stage": ("reactor_recomb", {"dissociation_scatter": "two_stage"}),
}
SPARTA_RUNS = {  # case: (seeds, first seed index, profile keys stored per seed)
    **{f"chem_rates_recomb_{t}k_{w}": (16, 0, ()) for t in (5, 10) for w in ("partial", "total")},
    "reactor_recomb": (16, 0, ()),
    "inflow_tube": (32, 0, ()),
    "shock_tube_reacting": (256, 200, ("temp",)),
    "shock_tube_inert": (128, 200, ("temp",)),
    # more seeds of cases that disagreed slightly (chemfwd, 25 December)
    **{
        f"chem_rates_{g}_{w}": (64, 0, ())
        for g in ("no_o_5k", "n2_10k")
        for w in ("partial", "total")
    },
    "diffusion_ar": (64, 0, ()),
    "diffusion_arhe": (64, 0, ()),
}
TUBE_SEEDS = {"reacting": 256, "inert": 128}
TUBE_FIRST = 100000


# --- samples and verdicts -----------------------------------------------------------------


def store(path, settings, seeds, batch, runner):
    """Per-seed dictionaries of ``runner``, appended to ``path`` batch by batch."""
    data = {"settings": settings, "seeds": [], "samples": {}}
    if path.exists():
        old = json.loads(path.read_text())
        if old["settings"] == json.loads(json.dumps(settings)):
            data = old
    missing = [s for s in seeds if s not in data["seeds"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    for first in range(0, len(missing), batch):
        part = missing[first : first + batch]
        t0 = time.time()
        # the last batch is padded so that one program serves all
        padded = part + [part[-1]] * (batch - len(part)) if first else part
        for seed, row in zip(padded[: len(part)], runner(padded), strict=False):
            data["seeds"].append(seed)
            for key, value in row.items():
                data["samples"].setdefault(key, []).append(np.asarray(value).tolist())
        scratch = path.with_suffix(".tmp")
        scratch.write_text(json.dumps(data) + "\n")
        os.replace(scratch, path)
        print(f"{path.stem}: seeds {part} in {time.time() - t0:.1f} s", flush=True)
    wanted = [data["seeds"].index(s) for s in seeds]
    return {k: np.array(v)[wanted] for k, v in data["samples"].items()}


def load(path):
    if not path.exists():
        return None
    return {k: np.array(v) for k, v in json.loads(path.read_text())["samples"].items()}


def table(args, name):
    """The SPARTA results of a case, or ``None``."""
    for folder in (Path(args.output) / "sparta", RESULTS):
        path = folder / f"{name}.json"
        if path.exists():
            return json.loads(path.read_text())
    return None


def verdicts(args, title, ours, reference, rel_errors=None):
    """Compare, print, and keep the rows in ``DIR/verdicts``."""
    if ours is None:
        return None
    reference = {k: v for k, v in reference.items() if np.any(np.asarray(v["mean"]) != 0)}
    n = len(next(iter(ours.values())))
    if n < MIN_SEEDS:
        print(f"\n== {title}: {n} seeds, no verdict; largest difference over largest reference")
        for key, ref in reference.items():
            if key in ours:
                mean, ref_mean = ours[key].mean(0), np.asarray(ref["mean"])
                if mean.shape == ref_mean.shape:
                    print(f"{key:<40}{np.abs(mean - ref_mean).max() / np.abs(ref_mean).max():.4f}")
        return None
    rows = compare.compare(ours, reference, rel_errors=rel_errors)
    count = {w: sum(r["verdict"] == w for r in rows.values()) for w in ("pass", "fail")}
    print(f"\n== {title}: {count['pass']} pass, {count['fail']} fail of {len(rows)}")
    print(compare.format_report(rows), flush=True)
    folder = Path(args.output) / "verdicts"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{title.replace(' ', '_')}.json").write_text(json.dumps(rows, indent=1) + "\n")
    return rows


def seeds_of(args, default=16, first=0):
    n = args.seeds or default
    return list(range(first + args.first_seed, first + args.first_seed + n))


FAILED = []
"""Cases that raised; the others still run, and the command then exits nonzero."""


def chosen(args, names):
    return [n for n in names if not args.cases or n in args.cases]


def each(args, names, run):
    """``run(args, name)`` for the chosen cases; an invalid one is recorded and skipped."""
    for name in chosen(args, names):
        try:
            run(args, name)
        except RuntimeError as error:
            FAILED.append(name)
            print(f"INVALID {name}: {error}", flush=True)


def shrunk(args, value, tiny, least=1):
    return max(least, int(value * tiny)) if args.tiny else value


# --- diffusion ----------------------------------------------------------------------------


def _diffusion_row(name, run):
    grid = {"xc": run["x"]} | {f"f_gav[{i + 1}]": run["grid"][:, i] for i in range(5)}
    out = cases.derive_diffusion(cases.CASES[name], {"grid": grid})
    out["nrho_A"] = run["grid"][:, 0].reshape(-1, 10).mean(1)
    return out | {"Np": run["Np"]}


def _diffusion_runner(seeds, name, cell, use_rounds):
    return [_diffusion_row(name, r) for r in gb.run_cell(cell, seeds, use_rounds)]


def diffusion_case(args, name):
    cell = gb.make_cell(name, 0.005 if args.tiny else 1.0)
    settings = {"tiny": args.tiny, "rounds": args.rounds, "vars": cases.CASES[name]["vars"]}
    runner = functools.partial(_diffusion_runner, name=name, cell=cell, use_rounds=args.rounds)
    store(
        Path(args.output) / "diffusion" / f"{name}.json", settings, seeds_of(args),
        args.batch or 16, runner,
    )  # fmt: skip
    diffusion_report(args, name)


def diffusion(args):
    each(args, ("diffusion_ar", "diffusion_arhe"), diffusion_case)


def diffusion_report(args, name):
    ours = load(Path(args.output) / "diffusion" / f"{name}.json")
    ref = table(args, name)
    keys = ("diffusion_stp", "diffusion_stp_uncorrected")
    reference = {k: ref["derived"][k] for k in keys} | {"nrho_A": ref["grid"]["nrho_A"]}
    verdicts(args, f"{name} vs SPARTA", ours, reference)
    key = "ar_self_diffusion_stp" if name == "diffusion_ar" else "ar_he_diffusion_stp"
    _, measured, error, source = bird.MEASURED[key]
    mean = ours["diffusion_stp"].mean()
    print(
        f"{name}: {mean:.4g} / Bird's measured {measured:.4g} = {mean / measured:.4f}"
        f" (quoted error {error}, {source})"
    )


# --- boxes --------------------------------------------------------------------------------


def _box_row(run, box, derive, case):
    """SPARTA's stats columns from one box run, and the case's derived quantities."""
    n = len(run["Np"])
    stats = {"Step": box.every * np.arange(n), "Np": run["Np"], "Ncoll": run["Ncoll"]}
    for key in ("c_temp", "c_Ttrans", "c_Trot", "c_evib"):
        stats[key] = run[key]
    stats["c_ttr"], stats["c_trot"] = run["c_Ttrans"], run["c_Trot"]
    for s in range(run["count"].shape[1]):
        stats[f"c_count[{s + 1}]"] = run["count"][:, s]
        stats[f"c_evib[{s + 1}]"] = run["c_evib_s"][:, s]
    rx = box.setup.chem[1]
    gas = {} if rx is None else dict(zip(rx.formula, run["reactions"], strict=True))
    return derive(case, {"stats": stats, "gas": gas})


def _rate_runner(seeds, box, fn, case):
    out = []
    for run in gb.run_box(box, seeds, fn):
        run["f_avg"] = run["c_temp"][1:].mean()
        stats = {f"c_count[{s + 1}]": run["count"][:, s] for s in range(5)}
        stats["f_avg"] = np.array([run["f_avg"]])
        rx = box.setup.chem[1]
        gas = dict(zip(rx.formula, run["reactions"], strict=True))
        row = case["derive"](case, {"stats": stats, "gas": gas})
        out.append(row | {"above_one": run["above_one"]})
    return out


def rate_box(args, name):
    """The box of a ``chem_rates`` case: a quarter of SPARTA's steps, nothing performed."""
    case = cases.CASES[name]
    v = dict(case["vars"])
    v["steps"] = shrunk(args, v["steps"] // 4, 0.1, 10)
    npart, ncell = shrunk(args, v["npart"], 0.05), shrunk(args, 1000, 0.05)
    reactions = v.get("tce", "air.tce")
    chem = gb.species_of(cases.NAMES, "air.species", "air.vss", reactions)
    cfg = energy.ChemStatic(
        vibrate=v["vibrate"],
        partial_energy=v["partial"] == "yes",
        recomb_boost=v.get("rboost", 1000.0),
        tally_only=True,
    )
    every = max(1, v["steps"] // 10)
    v["steps"] = every * (v["steps"] // every)
    box = gb.make_box(
        chem, cfg, npart=npart, fnum=v["fnum"] * v["npart"] / npart, nrho=cases.NRHO,
        ncell=ncell, dt=v["dt"], fraction=[v[f"f{n}"] for n in cases.NAMES],
        temps=(v["temp"],) * 3, steps=v["steps"], every=every,
    )  # fmt: skip
    v["fnum"] = v["fnum"] * v["npart"] / npart
    return box, case | {"vars": v}


def rates_case(args, name):
    box, case = rate_box(args, name)
    fn = gb.compiled(functools.partial(gb.box_run, box=box, lanes=gb.WIDE, histogram=False))
    runner = functools.partial(_rate_runner, box=box, fn=fn, case=case)
    settings = {"tiny": args.tiny, "vars": case["vars"]}
    store(
        Path(args.output) / "rates" / f"{name}.json", settings, seeds_of(args),
        args.batch or 4, runner,
    )  # fmt: skip
    rates_report(args, name)


def rates(args):
    each(args, RATE_CASES, rates_case)


def rates_report(args, name):
    ref = table(args, name)
    if ref is None:
        print(f"{name}: no SPARTA reference yet (run `sparta`, then `report`)")
        return
    reference = {k: v for k, v in ref["derived"].items() if not k.startswith("over_")}
    verdicts(args, name, load(Path(args.output) / "rates" / f"{name}.json"), reference)


# --- relaxation ---------------------------------------------------------------------------


def relax_box(args, name):
    """The box of a relaxation case; ``histogram`` for the CO2 one."""
    case = cases.CASES[name]
    v = case["vars"]
    fraction, temps = [1.0], None
    if name.startswith("relax"):
        chem = gb.species_of(("N2",), "n2.species", v["vssfile"])
        cfg = energy.ChemStatic(relax=v["relax"])
        npart, ncell, dt, every = v["npart"], 27, 1e-9, 2
        fnum, temps, nrho = v["fnum"], (10000.0, 100.0, 10000.0), cases.NRHO
    elif name.startswith("vib_rate"):
        chem = gb.species_of(("N2",), "air.species", "air.vss")
        cfg = energy.ChemStatic(vibrate=v["vibrate"], relax="variable")
        npart, ncell, dt, every = v["npart"], 4096, v["dt"], v["every"]
        fnum, temps, nrho = v["fnum"], (v["temp"], v["temp"], 1.0), cases.NRHO
    else:
        chem = gb.species_of(("N2", "CO2"), "co2.species", "co2.vss", vib_file="co2.species.vib")
        cfg = energy.ChemStatic(vibrate="discrete")
        npart, ncell, dt, every, fraction = 100000, 8, 5e-9, v["every"], [0.1, 0.9]
        fnum, temps, nrho = v["fnum"], (20000.0, 20000.0, 10.0), 1e22
    steps = v["steps"]
    if args.tiny:
        fnum, npart, ncell = fnum * 20, npart // 20, max(1, ncell // 20)
        least = 101 if name.startswith("relax") else 10  # t_rot_200 needs 200 steps
        steps = every * max(least, steps // every // 10)
    box = gb.make_box(
        chem, cfg, npart=npart, fnum=fnum, nrho=nrho, ncell=ncell, dt=dt, fraction=fraction,
        temps=temps, steps=steps, every=every,
    )  # fmt: skip
    return box, case


def level_rows(run, temp):
    """CO2 level populations of the late samples, and Boltzmann's at the equilibrium ``temp``."""
    hist = run["levels"][-10:, 1].sum(0)  # [modes, levels]
    theta = np.array([959.66, 959.66, 1918.7, 3382.1])
    out = {}
    if hist.shape[1] <= 20:
        raise ValueError("the level histogram must reach past the tail that is reported")
    for m, th in enumerate(theta):
        p = hist[m] / hist[m].sum()
        q = np.exp(-th / temp)
        for n in range(6):
            out[f"p_mode{m}_n{n}"], out[f"boltzmann_mode{m}_n{n}"] = p[n], (1 - q) * q**n
        for n in (10, 20):
            out[f"p_mode{m}_from{n}"], out[f"boltzmann_mode{m}_from{n}"] = p[n:].sum(), q**n
    return out


def _relax_runner(seeds, box, fn, case, histogram):
    out = []
    for run in gb.run_box(box, seeds, fn):
        row = _box_row(run, box, case["derive"], case)
        if histogram:
            row |= level_rows(run, row["t_equilibrium"])
        out.append(row)
    return out


def relax_case(args, name):
    box, case = relax_box(args, name)
    histogram = name == "vibrate"
    fn = gb.compiled(
        functools.partial(gb.box_run, box=box, lanes=rounds.DEFAULT_LANES, histogram=histogram)
    )
    runner = functools.partial(_relax_runner, box=box, fn=fn, case=case, histogram=histogram)
    settings = {"tiny": args.tiny, "vars": case["vars"], "levels": gb.LEVELS}
    batch = args.batch or (1 if name.startswith("vib_rate") else 4)
    store(Path(args.output) / "relax" / f"{name}.json", settings, seeds_of(args), batch, runner)
    relax_report(args, name)


def relax(args):
    each(args, (*RELAX_CASES, "vibrate"), relax_case)


def relax_report(args, name):
    ours = load(Path(args.output) / "relax" / f"{name}.json")
    ref = table(args, name)
    if name.startswith("relax"):
        keys = [f"t_rot_{k}" for k in (20, 50, 100, 200)] + ["t_rot", "t_tr"]
        keys += ["rate_times_z"] if "rate_times_z" in ref["derived"] else []
    elif name.startswith("vib_rate"):
        keys = list(ref["derived"])
    else:
        keys = list(ref["derived"])
    if ours is None or len(ours[keys[0]]) < 2:
        return
    same = [k for k in keys if ours[k][0].shape == np.shape(ref["derived"][k]["mean"])]
    if len(same) < len(keys):
        print(f"{name}: histories differ in length (tiny run); not compared")
        keys = same
    verdicts(args, name, ours, {k: ref["derived"][k] for k in keys})
    if name == "vibrate":
        ours_p = {k: v for k, v in ours.items() if k.startswith("p_mode")}
        theory = {
            k: dict(zip(("mean", "sem"), _mean_sem(ours["boltzmann" + k[1:]]), strict=True))
            for k in ours_p
        }
        verdicts(args, "CO2 level populations vs Boltzmann", ours_p, theory)


def _mean_sem(x):
    return x.mean(0), x.std(0, ddof=1) / np.sqrt(len(x))


# --- reacting boxes -----------------------------------------------------------------------


def reactor_box(args, arm):
    name, options = REACTORS[arm]
    case = cases.CASES[name]
    v = case["vars"]
    chem = gb.species_of(cases.NAMES, "air.species", "air.vss", v.get("tce", "air.tce"))
    cfg = energy.ChemStatic(vibrate=v["vibrate"], recomb_boost=v.get("rboost", 1000.0), **options)
    npart, ncell, steps = v["npart"], 1000, v["steps"]
    if args.tiny:
        npart, ncell, steps = npart // 10, ncell // 10, steps // 10
    fraction = [v.get(f"f{n}", 0.0) for n in cases.NAMES]
    box = gb.make_box(
        chem, cfg, npart=npart, fnum=v["fnum"] * v["npart"] / npart, nrho=cases.NRHO,
        ncell=ncell, dt=v["dt"], fraction=fraction, temps=(v["temp"],) * 3, steps=steps,
        every=v["every"], headroom=2.05,
    )  # fmt: skip
    return box, case


def late_temperatures(run):
    """Species translational and rotational temperatures over the mean translational one, last
    fifth of a run: 1 each at equipartition."""
    late = slice(-(len(run["Np"]) // 5), None)
    count = run["count"][late]
    weight = count / count.sum(1, keepdims=True)
    mean = (run["t_tr_s"][late] * weight).sum(1)
    out = {}
    for s, name in enumerate(cases.NAMES):
        if count[:, s].min() > 100:
            out[f"eq:T_tr_{name}"] = (run["t_tr_s"][late, s] / mean).mean()
    molecules = count[:, (0, 1, 4)]
    t_rot = (run["t_rot_s"][late][:, (0, 1, 4)] * molecules).sum(1) / molecules.sum(1)
    out["eq:T_rot"] = (t_rot / mean).mean()
    return out


def _reactor_runner(seeds, box, fn):
    out = []
    for run in gb.run_box(box, seeds, fn):
        row = _box_row(run, box, cases.derive_reactor, {})
        row |= late_temperatures(run)
        row |= {"reactions": run["reactions"], "above_one": run["above_one"]}
        out.append(row)
    return out


def reactor_arm(args, arm):
    box, case = reactor_box(args, arm)
    fn = gb.compiled(functools.partial(gb.box_run, box=box, lanes=gb.WIDE, histogram=False))
    runner = functools.partial(_reactor_runner, box=box, fn=fn)
    settings = {"tiny": args.tiny, "vars": case["vars"], "arm": arm}
    store(
        Path(args.output) / "reactor" / f"{arm}.json", settings, seeds_of(args),
        args.batch or 4, runner,
    )  # fmt: skip
    reactor_report(args, arm)


def reactor(args):
    each(args, REACTORS, reactor_arm)


def _history_reference(derived, keys, stride):
    out = {}
    for k in keys:
        mean, sem = (np.array(derived[k][x]) for x in ("mean", "sem"))
        if mean.ndim:
            mean, sem = mean[stride::stride], sem[stride::stride]
        out[k] = {"mean": mean, "sem": sem}
    return out


def reactor_report(args, arm):
    ours = load(Path(args.output) / "reactor" / f"{arm}.json")
    if ours is None or len(ours["temp"]) < 2:
        return
    name = REACTORS[arm][0]
    ref = table(args, name)
    keys = [f"n_{n}" for n in cases.NAMES] + ["temp"]
    ends = [f"n_{n}_end" for n in cases.NAMES] + ["temp_end"]
    stride = 10
    if ref is not None and len(ref["derived"]["temp"]["mean"]) == ours["temp"].shape[1]:
        mine = {k: ours[k][:, stride::stride] for k in keys} | {k: ours[k] for k in ends}
        verdicts(args, f"reactor {arm} vs SPARTA", mine,
                 _history_reference(ref["derived"], keys + ends, stride))  # fmt: skip
    else:
        print(f"reactor {arm}: no SPARTA reference of this length")
    base = load(Path(args.output) / "reactor" / f"{arm.removesuffix('_two_stage')}.json")
    if arm.endswith("_two_stage") and base is not None:
        reference = {
            k: dict(zip(("mean", "sem"), _mean_sem(base[k][:, stride::stride]), strict=True))
            for k in keys
        }
        reference["reactions"] = dict(
            zip(("mean", "sem"), _mean_sem(base["reactions"]), strict=True)
        )
        mine = {k: ours[k][:, stride::stride] for k in keys} | {"reactions": ours["reactions"]}
        for k in ours:
            if k.startswith("eq:") and k in base:  # temperature ratios of the last fifth
                reference[k] = dict(zip(("mean", "sem"), _mean_sem(base[k]), strict=True))
                mine[k] = ours[k]
        verdicts(args, f"reactor {arm} vs default", mine, reference)
    if arm.startswith("n2"):  # its reactions die out; the others stay away from equilibrium
        ratios = {k: ours[k] for k in ours if k.startswith("eq:")}
        one = {k: {"mean": 1.0, "sem": 0.0} for k in ratios}
        verdicts(args, f"reactor {arm} equipartition of the last fifth", ratios, one)


# --- options ------------------------------------------------------------------------------


def _choice_runs(args, arm, choice, seeds):
    box, _ = reactor_box(args, arm)
    steps = 400 if not args.tiny else 40
    setup = box.setup._replace(cfg=dataclasses.replace(box.setup.cfg, channel_choice=choice))
    box = box._replace(setup=setup, samples=steps // box.every)
    fn = gb.compiled(functools.partial(gb.box_run, box=box, lanes=gb.WIDE, histogram=False))
    return gb.run_box(box, seeds, fn)


def options(args):
    """While no pair's total exceeds 1 the two channel choices must agree to the last decision."""
    seeds = seeds_of(args, default=4)
    out = {}
    for arm, temp in (("n2", 10000.0), ("n2", 20000.0), ("air", 20000.0)):
        name = REACTORS[arm][0]
        saved = cases.CASES[name]["vars"]
        cases.CASES[name]["vars"] = saved | {"temp": temp}
        sparta, normalised = (_choice_runs(args, arm, c, seeds) for c in ("sparta", "normalised"))
        cases.CASES[name]["vars"] = saved
        above = int(sum(r["above_one"] for r in sparta + normalised))
        same = [
            int(np.sum(a["checksum"] == b["checksum"]))
            for a, b in zip(sparta, normalised, strict=True)
        ]
        steps = len(sparta[0]["checksum"])
        verdict = "not applicable (P > 1 met)" if above else "pass"
        if not above and min(same) < steps:
            verdict = "FAIL"
        label = f"{arm} from {temp:g} K"
        out[label] = {"above_one": above, "identical_steps": same, "of": steps, "verdict": verdict}
        print(f"normalised, {label}: {out[label]}", flush=True)
    path = Path(args.output) / "options.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")


# --- the cold end of the shock tube -------------------------------------------------------

COLD = slice(90, 100)
"""The points of the coldest tenth, x in [0.9, 1] of the 100-point temperature profile."""


def cold(args, chemistry):
    """Pre-registered.  Statistic: the mean temperature of the last tenth of the tube at 1
    microsecond, per seed.  New seeds for both codes (ours from 100000, SPARTA's indices from
    200).  With d = ours / SPARTA - 1 and its combined standard error s: the discrepancy is
    ``real`` if |d| > 3 s, ``absent`` if |d| < 2 s and s <= 1.5 %, else ``inconclusive``.
    The inert tube is run the same way to separate the chemistry."""
    ours = load(Path(args.output) / "tube" / f"{chemistry}.json")
    ref = table(args, f"shock_tube_{chemistry}")
    if ours is None or ref is None or "samples" not in ref:
        print(f"tube {chemistry}: waiting for both codes' new seeds")
        return
    a = ours["temp"][:, COLD].mean(1)
    b = np.array(ref["samples"]["temp"])[:, COLD].mean(1)
    d = a.mean() / b.mean() - 1.0
    s = sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) / b.mean()
    verdict = "real" if abs(d) > 3 * s else "absent" if abs(d) < 2 * s and s <= 0.015 else None
    out = {
        "seeds": [len(a), len(b)], "ours_K": a.mean(), "sparta_K": b.mean(),
        "relative_difference": d, "standard_error": s, "verdict": verdict or "inconclusive",
    }  # fmt: skip
    print(f"tube {chemistry}, coldest tenth: {out}")
    path = Path(args.output) / "verdicts"
    path.mkdir(parents=True, exist_ok=True)
    (path / f"cold_{chemistry}.json").write_text(json.dumps(out, indent=1) + "\n")
    whole = {k: v for k, v in ref["grid"].items() if k in st.PROFILES}
    verdicts(args, f"tube {chemistry} profiles", {k: ours[k] for k in whole}, whole)


def _tube_runner(seeds, setup, v, block):
    out = []
    for run in st.simulate_batch(seeds, setup, v, block):
        row = run[0] | {"Np": run[1], "above_one": run[3], "energy_error": run[4]["energy"]}
        if setup.chem[1] is not None:
            row["reactions"] = run[2]
        out.append(row)
    return out


def tube_case_run(args, chemistry):
    name = f"shock_tube_{chemistry}"
    v = dict(cases.CASES[name]["vars"])
    if args.tiny:
        v |= {"steps": 40}
    setup = st.build(name, 384)
    setup = setup._replace(cfg=dataclasses.replace(setup.cfg, cap_margin=gb.CAP))
    steps = functools.partial(st.window, setup=setup, first_tally=v["steps"] - v["window"])
    block = jax.jit(functools.partial(st._alone, one=steps))
    runner = functools.partial(_tube_runner, setup=setup, v=v, block=block)
    seeds = seeds_of(args, TUBE_SEEDS[chemistry], TUBE_FIRST)
    settings = {"tiny": args.tiny, "vars": v}
    store(Path(args.output) / "tube" / f"{chemistry}.json", settings, seeds, 1, runner)
    if not args.tiny:
        cold(args, chemistry)


def tube(args):
    each(args, ("reacting", "inert"), tube_case_run)


# --- inflow -------------------------------------------------------------------------------


def flux_theory(tube_case):
    """Entrants per step of each species, and the mean internal energies they carry."""
    t, v = tube_case.setup.chem[0], tube_case.v
    out = {}
    for s, x in enumerate(st.FRACTION):
        if x == 0.0:
            continue
        mass = float(t.vss.mass[s])
        c = sqrt(2.0 * K_BOLTZ * v["temp"] / mass)
        ratio = v["vx"] / c
        flux = x * v["nrho"] * c / (2.0 * sqrt(pi))
        flux *= exp(-(ratio**2)) + sqrt(pi) * ratio * (1.0 + erf(ratio))
        name = cases.NAMES[s]
        theta = float(t.vibtemp[s, 0])
        out[f"flux_{name}"] = flux * 1e-4 * v["dt"] / v["fnum"]
        out[f"erot_{name}"] = K_BOLTZ * v["temp"]
        out[f"evib_{name}"] = K_BOLTZ * theta / np.expm1(theta / v["temp"])
    return out


def _inject_once(tally, key, tube_case, empty):
    s = tube_case.setup
    internal_fn = functools.partial(gb.entrant_energy, cfg=s.cfg)
    state, _, short = inflow.inject(
        empty, s.grid, gb.Faces((gb.BC.INFLOW, gb.BC.OUTFLOW)), tube_case.res,
        species_mass(s.chem[0].vss), s.params.fnum[0], s.params.dt, key, tube_case.capacity,
        internal_fn=internal_fn, internal_params=s.chem,
    )  # fmt: skip
    at = jnp.where(state.alive, state.species, s.static.S)
    row = jnp.column_stack([jnp.ones(s.static.N), state.erot, state.evib])
    return tally.at[at].add(row, mode="drop"), short


def _flux_run(key, tube_case, empty, steps):
    step = functools.partial(_inject_once, tube_case=tube_case, empty=empty)
    zero = jnp.zeros((tube_case.setup.static.S, 3))
    return jax.lax.scan(step, zero, jax.random.split(key, steps))


def flux_runs(tube_case, seeds, steps):
    """Per seed: entrants per step and mean internal energies of ``steps`` injections."""
    s = tube_case.setup
    state = gb.tube_state(jax.random.key(0), tube_case)
    empty = jax.tree.map(jnp.zeros_like, state)
    one = functools.partial(_flux_run, tube_case=tube_case, empty=empty, steps=steps)
    tally, short = jax.jit(jax.vmap(one))(jax.vmap(jax.random.key)(jnp.asarray(seeds)))
    if np.any(np.asarray(short) != 0):
        raise RuntimeError("inflow shortfall")
    out = []
    for row in np.asarray(tally):
        values = {}
        for i, x in enumerate(st.FRACTION[: s.static.S]):
            if x == 0.0:
                continue
            name = cases.NAMES[i]
            values[f"flux_{name}"] = row[i, 0] / steps
            values[f"erot_{name}"] = row[i, 1] / row[i, 0]
            values[f"evib_{name}"] = row[i, 2] / row[i, 0]
        out.append(values)
    return out


def inflow_gate(args):
    tube_case = gb.make_tube(0.1 if args.tiny else 1.0, 0.2 if args.tiny else 1.0)
    settings = {"tiny": args.tiny, "vars": tube_case.v}
    folder = Path(args.output) / "inflow"
    steps = shrunk(args, 4000, 0.05)
    flux = store(
        folder / "flux.json", settings, seeds_of(args), args.seeds or 16,
        functools.partial(flux_runs, tube_case, steps=steps),
    )  # fmt: skip
    theory = {k: {"mean": v, "sem": 0.0} for k, v in flux_theory(tube_case).items()}
    verdicts(args, "inflow fluxes vs theory", flux, theory)
    store(
        folder / "tube.json", settings, seeds_of(args), args.batch or 8,
        functools.partial(gb.run_tube, tube_case),
    )  # fmt: skip
    inflow_report(args)


def inflow_report(args):
    ours = load(Path(args.output) / "inflow" / "tube.json")
    ref = table(args, "inflow_tube")
    if ref is None or ours is None:
        print("inflow tube: no SPARTA reference yet (run `sparta`, then `report`)")
        return
    reference = {k: ref["grid"][k] for k in st.PROFILES}
    if ours["temp"].shape[1] != len(reference["temp"]["mean"]):
        print("inflow tube: profile length differs from the reference")
        return
    np_ref = ref["stats"]["Np"]
    reference["Np"] = {k: np_ref[k][-1] for k in ("mean", "sem")}
    verdicts(args, "inflow tube profiles vs SPARTA", ours, reference)
    formulas = gb.species_of(cases.NAMES, "air.species", "air.vss", "air.tce")[1].formula
    often = {
        f: ref["gas_tally"][f] for f in formulas
        if f in ref["gas_tally"] and ref["gas_tally"][f]["mean"] > 100
    }  # fmt: skip
    mine = {f: ours["reactions"][:, formulas.index(f)] for f in often}
    verdicts(args, "inflow tube reaction counts vs SPARTA", mine, often)


# --- devices and vmap ---------------------------------------------------------------------


def _tube_steps(state, cstate, key, setup, n_steps):
    return st.advance(state, cstate, 0, key, setup, n_steps)


def _start(seed):
    """Setup, state and collide state of the reacting tube on the current default device."""
    setup = st.build("shock_tube_reacting", 384)
    v = st.variables("shock_tube_reacting")
    key = jax.random.key(seed)
    state = st.initial_state(key, setup, v)
    cstate = initialize.initial_collide_state(
        setup.flow, setup.grid, setup.chem[0].vss, setup.static
    )
    return setup, state, cstate, key


def device_run(device, n_steps):
    with jax.default_device(device):
        setup, state, cstate, key = _start(1)
        run = jax.jit(functools.partial(_tube_steps, setup=setup, n_steps=n_steps))
        state, _, diag = run(state, cstate, key)
        require_valid(diag)
        return jax.tree.map(np.asarray, (state, diag))


def compare_devices(n_steps):
    gpu, cpu = jax.devices()[0], jax.devices("cpu")[0]
    (a, da), (b, db) = (device_run(d, n_steps) for d in (gpu, cpu))
    exact = ("species", "alive", "vlevel")
    drift = {
        f: float(np.max(np.abs(getattr(a, f) - getattr(b, f))) / np.max(np.abs(getattr(a, f))))
        for f in ("x", "v", "erot", "evib")
    }
    out = {
        "devices": [gpu.platform, cpu.platform],
        "steps": n_steps,
        "checksums_equal": int(np.sum(da.decision_checksum == db.decision_checksum)),
        "collisions": int(da.chem["collisions"].sum()),
        "reactions": int(da.chem["reactions"].sum()),
        "integers_equal": all(np.array_equal(getattr(a, f), getattr(b, f)) for f in exact),
        "relative_value_differences": drift,
    }
    ok = out["checksums_equal"] == n_steps and out["integers_equal"] and max(drift.values()) < 1e-9
    if gpu.platform == cpu.platform:
        out["verdict"] = "no second device: nothing shown"
    else:
        out["verdict"] = "pass" if ok else "FAIL"
    return out


def compare_vmap(n_seeds, n_steps):
    """``vmap`` over seeds against a loop: same decisions, and the wall time of each."""
    starts = [_start(seed) for seed in range(n_seeds)]
    setup = starts[0][0]
    one = functools.partial(_tube_steps, setup=setup, n_steps=n_steps)
    alone, batched = jax.jit(one), jax.jit(jax.vmap(one))
    stacked = jax.tree.map(_stack, *[s[1:] for s in starts])
    jax.block_until_ready(alone(*starts[0][1:]))
    jax.block_until_ready(batched(*stacked))
    t0 = time.time()
    loop = [jax.block_until_ready(alone(*s[1:])) for s in starts]
    t1 = time.time()
    both = jax.block_until_ready(batched(*stacked))
    t2 = time.time()
    require_valid(both[2])
    same = all(
        np.array_equal(both[2].decision_checksum[i], loop[i][2].decision_checksum)
        for i in range(n_seeds)
    )
    return {
        "seeds": n_seeds, "steps": n_steps, "loop_s": t1 - t0, "vmap_s": t2 - t1,
        "vmap_over_loop": (t2 - t1) / (t1 - t0), "same_decisions": same,
        "verdict": "pass" if same else "FAIL",
    }  # fmt: skip


def _stack(*leaves):
    return jnp.stack(leaves)


def devices(args):
    out = {"device_comparison": compare_devices(3 if args.tiny else 20)}
    print(out["device_comparison"], flush=True)
    for n in (4,) if args.tiny else (4, 16):
        out[f"vmap_{n}"] = compare_vmap(n, 5 if args.tiny else 100)
        print(out[f"vmap_{n}"], flush=True)
    path = Path(args.output) / "devices.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")


# --- SPARTA and the report ----------------------------------------------------------------


def sparta(args):
    import run as sparta_run  # noqa: PLC0415

    sparta_run.LOCK = os.environ.get("RUN_LOCKED", "")
    work = args.work or str(Path(args.output) / "sparta_work")
    results = str(Path(args.output) / "sparta")
    for name in chosen(args, SPARTA_RUNS):
        seeds, first, keep = SPARTA_RUNS[name]
        seeds = args.seeds or seeds
        if args.tiny:
            seeds = 2
        t0 = time.time()
        sparta_run.run_case(name, seeds, work, first, args.jobs, results, keep)
        print(f"sparta {name}: {seeds} seeds in {time.time() - t0:.0f} s", flush=True)


def report(args):
    out = Path(args.output)
    for name in ("diffusion_ar", "diffusion_arhe"):
        if (out / "diffusion" / f"{name}.json").exists():
            diffusion_report(args, name)
    for name in RATE_CASES:
        if (out / "rates" / f"{name}.json").exists():
            rates_report(args, name)
    for name in (*RELAX_CASES, "vibrate"):
        if (out / "relax" / f"{name}.json").exists():
            relax_report(args, name)
    for arm in REACTORS:
        reactor_report(args, arm)
    for chemistry in ("reacting", "inert"):
        cold(args, chemistry)
    if (out / "inflow" / "tube.json").exists():
        inflow_report(args)


GATES = {
    "diffusion": diffusion, "rates": rates, "relax": relax, "reactor": reactor,
    "options": options, "tube": tube, "inflow": inflow_gate, "devices": devices,
    "sparta": sparta, "report": report,
}  # fmt: skip


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("gate", choices=GATES)
    p.add_argument("--cases", nargs="*", help="only these cases (or arms) of the gate")
    p.add_argument("--seeds", type=int, default=0, help="default: the gate's own, at least 16")
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=0, help="seeds side by side")
    p.add_argument("--output", default=OUTPUT)
    p.add_argument("--work", default=None, help="sparta: run directories")
    p.add_argument("--jobs", type=int, default=32, help="sparta: processes at a time")
    p.add_argument("--rounds", action="store_true", help="diffusion: rounds.collide, not NTC")
    p.add_argument("--tiny", action="store_true", help="exercise the code; verdicts mean nothing")
    args = p.parse_args(argv)
    t0 = time.time()
    GATES[args.gate](args)
    print(f"{args.gate}: {time.time() - t0:.0f} s")
    if FAILED:
        sys.exit(f"invalid: {', '.join(FAILED)}")


if __name__ == "__main__":
    main()
