"""Chemistry job groups of ``examples/mesh/cluster/study.py`` (kept apart: main edits that file).

``chemprof``: where the reacting tube's time goes on an A100, one line per GPU.  All lines go to
one node (``PACK=8``); its four lanes take them in order:

    CHECK=1 PACK=8 bash examples/mesh/cluster/submit_pm.sh chemprof

``chemfwd``: every forward check against SPARTA, theory and Bird, on one node.  The lanes take the
lines in order: the SPARTA references (CPU cores) first, then the longest.  Lines that end before
their reference exists print none; after pulling, ``gas_gates report`` compares everything.

    CHECK=1 HOURS=2 PACK=20 bash examples/mesh/cluster/submit_pm.sh chemfwd

``chemadj``: the reacting adjoint against finite differences, and more seeds of the forward checks
that failed, were cut short or were invalid.  Three one-node jobs of like size:

    CHECK=1 HOURS=3 PACK=9 bash examples/mesh/cluster/submit_pm.sh chemadj

Every line saves as it goes (``shape_fd`` at its end), so one that runs out of time keeps what it
has.  ``gas_gates report --output .../chemadj/gas`` compares the forward ones after pulling.
"""

from __future__ import annotations

RUN = "python3 -m examples.chem.bench.profile_gpu"
NO_CMDBUF = "XLA_FLAGS=--xla_gpu_enable_command_buffer="
"""Command buffers hide the kernels of a loop from the tracer, so traces switch them off."""
OUT = "examples/mesh/cluster/logs/chemprof"  # ignored by git, fetched by pull_results.sh


def _line(mode, tag, args, env=""):
    return f"{env} {RUN} {mode} {args} --output {OUT}/{tag}.json".strip()


def _chemprof_jobs(gpus_per_node: int) -> dict[str, str]:
    del gpus_per_node
    sparta = "bash examples/chem/bench/sparta_tube.sh"
    lines = {
        "trace_x1": _line("trace", "trace_x1", "--cases reacting inert --scales 1", NO_CMDBUF),
        "trace_x16": _line("trace", "trace_x16", "--cases reacting inert --scales 16", NO_CMDBUF),
        "time_reacting": _line("time", "time_reacting", "--cases reacting --scales 1 4 16 64"),
        "sparta": f"{sparta} {OUT}/sparta",
        "time_inert": _line("time", "time_inert", "--cases inert --scales 1 4 16 64"),
        "time_nocmdbuf": _line(
            "time", "time_nocmdbuf", "--cases reacting --scales 1 16", NO_CMDBUF
        ),
        "lanes_x1": _line("lanes", "lanes_x1", "--cases reacting --scales 1"),
        "lanes_x16": _line("lanes", "lanes_x16", "--cases reacting --scales 16"),
    }
    return {f"chemprof_{k}": v for k, v in lines.items()}


FWD = "examples/mesh/cluster/logs/chemfwd"
SPARTA_ENV = (
    "module load PrgEnv-gnu cudatoolkit craype-accel-nvidia80 cray-mpich; "
    "export MPICH_GPU_SUPPORT_ENABLED=0 "
    "SPA=${SPA:-$PSCRATCH/sparta-scaling/builds/sparta-pm-gpu-default/spa} "
    'SPA_LAUNCH="srun --overlap -N 1 -n 1 -c 2";'
)
"""The GPU build of SPARTA on the host cores (no ``-k on``)."""


def _circle(case):
    out = f"{FWD}/circle_{case}.json"
    return f"python3 -m examples.chem.circle {case} --seeds 16 --output {out}"


def _chemfwd_jobs(gpus_per_node: int) -> dict[str, str]:
    del gpus_per_node
    gas = "python3 -m examples.chem.gas_gates"
    lines = {
        "gas_sparta": f"{SPARTA_ENV} {gas} sparta --jobs 32 --work $PSCRATCH/chemfwd_sparta",
        "gas_rates": f"{gas} rates",
        "adsorb": f"python3 -m examples.chem.adsorb_case --cases all --seeds 32 "
        f"--out {FWD}/adsorb.json",
        "h2o2": f"bash examples/chem/h2o2/job.sh {FWD}",
        "gas_diffusion": f"{gas} diffusion",
        "gas_reactor": f"{gas} reactor",
        "gas_tube": f"{gas} tube",
        **{f"circle_{c}": _circle(c) for c in ("both", "gas", "surface", "inert")},
        "gas_inflow": f"{gas} inflow",
        "gas_options": f"{gas} options",
        "gas_relax": f"{gas} relax",
        "circle_sticking": _circle("sticking"),
        "gas_devices": f"JAX_PLATFORMS=cuda,cpu {gas} devices",
        "trace_x64": f"{NO_CMDBUF} {RUN} trace --cases inert reacting --scales 64 "
        f"--output {FWD}/trace_x64.json",
    }
    return {f"chemfwd_{k}": v for k, v in lines.items()}


ADJ = "examples/mesh/cluster/logs/chemadj"
SHAPE_CASES = ("single", "inert", "gas", "surface", "both")


def _shape(mode, case, seeds):
    out = f"{ADJ}/shape_{mode}_{case}.json"
    return f"python3 -m examples.chem.shape_gate {mode} {case} --seeds {seeds} --output {out}"


def _boxes():
    """The sweep in reactors, a tube and air with rare species."""
    box = "python3 -u -m examples.chem.adjoint_box both"
    rare = f"{box} --case trace10,trace1 --partners 4 --seeds 2048 --batch 32"
    return {
        "box": f"{box} --case inert,exchange,dissociation,recombination --field fit --partners 4 "
        f"--seeds 4096 --batch 128 --out {ADJ}/box_%.json",
        "tube": f"{box} --case tube --partners 4 --seeds 2048 --batch 64 --out {ADJ}/box_%.json",
        "relax": " && ".join(
            f"{box} --case relaxation --per_cell {n} --field fit --partners 4 --seeds {seeds} "
            f"--batch 8 --out {ADJ}/relax_{n}.json"
            for n, seeds in ((200, 512), (500, 256), (1000, 128))
        ),
        "rare_majority": f"{rare} --field fit --out {ADJ}/%_majority.json",
        "rare_fit": f"{rare} --field fit:reference=none --out {ADJ}/%_fit.json",
        "rare_history": f"{rare} --field fit:own_below=40 --out {ADJ}/%_history.json",
    }


def _walls():
    wall = "python3 -m examples.chem.wall_ensemble"
    slabs = {
        f"wall_{c}": f"{wall} --case {c} --seeds 4096 --batch 64 --out {ADJ}/wall_{c}.json"
        for c in ("couette", "fourier", "catalytic")
    }
    circle = f"{wall} --case circle --seeds 256 --batch 1 --out {ADJ}/wall_circle.json"
    deck = "python3 -m examples.chem.adsorb_adjoint"
    decks = {
        f"adsorb_{c}_{s}": f"{deck} --cases {c}_gs_ps --h 0.1 --seeds 32 --seed0 {s} "
        f"--out {ADJ}/adsorb_{c}_{s}.json"
        for c in ("cover1", "cover2")
        for s in (1, 33)
    }
    beam = f"{deck} --cases beam_gs --h 0.1 --seeds 32 --out {ADJ}/adsorb_beam.json"
    return {**slabs, "wall_circle": circle, **decks, "adsorb_beam": beam}


def _forward_again():
    gas, out = "python3 -m examples.chem.gas_gates", f"--output {ADJ}/gas"
    rates = "chem_rates_no_o_5k_partial chem_rates_no_o_5k_total chem_rates_n2_10k_partial "
    rates += "chem_rates_n2_10k_total"
    circle = "python3 -m examples.chem.circle"
    return {
        "sparta": f"{SPARTA_ENV} {gas} sparta --cases diffusion_ar diffusion_arhe {rates} "
        f"reactor_recomb --seeds 64 --jobs 32 --work $PSCRATCH/chemadj_sparta {out}",
        "diffusion_arhe": f"{gas} diffusion --cases diffusion_arhe --seeds 64 {out}",
        "diffusion_rounds": f"{gas} diffusion --cases diffusion_arhe --seeds 32 --rounds {out}_rounds",
        "diffusion_ar": f"{gas} diffusion --cases diffusion_ar --seeds 32 {out}",
        "gas_more": f"{gas} rates --cases {rates} chem_rates_air_10k_partial --seeds 64 {out}; "
        f"{gas} reactor --cases recomb --seeds 64 {out}; {gas} inflow --seeds 128 {out}; "
        f"{gas} relax --cases vibrate relax_const relax_variable --seeds 64 {out}",
        "circles": "; ".join(
            f"{circle} {c} --seeds 32 --first-seed 100 --output {ADJ}/circle_{c}.json"
            for c in ("surface", "inert", "both", "gas")
        ),
    }


def _chemadj_jobs(gpus_per_node: int) -> dict[str, str]:
    del gpus_per_node
    # the shape adjoint itself waits: at this size its noise is above the gradient (30 December)
    lines = {f"shape_fd_{c}": _shape("fd", c, 16) for c in SHAPE_CASES}
    lines |= _boxes() | _walls() | _forward_again()
    # deal the lines out so that each of the three jobs gets a share of every kind
    names = [name for first in range(3) for name in list(lines)[first::3]]
    return {f"chemadj_{k}": lines[k] for k in names}


CHEM_GROUPS = {"chemprof": _chemprof_jobs, "chemfwd": _chemfwd_jobs, "chemadj": _chemadj_jobs}
