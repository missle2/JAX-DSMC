"""Chemistry job groups of ``examples/mesh/cluster/study.py`` (kept apart: main edits that file).

``chemprof``: where the reacting tube's time goes on an A100, one line per GPU.  All lines go to
one node (``PACK=8``); its four lanes take them in order:

    CHECK=1 PACK=8 bash examples/mesh/cluster/submit_pm.sh chemprof

``chemfwd``: every forward check against SPARTA, theory and Bird, on one node.  The lanes take the
lines in order: the SPARTA references (CPU cores) first, then the longest.  Lines that end before
their reference exists print none; after pulling, ``gas_gates report`` compares everything.

    CHECK=1 HOURS=2 PACK=20 bash examples/mesh/cluster/submit_pm.sh chemfwd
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


CHEM_GROUPS = {"chemprof": _chemprof_jobs, "chemfwd": _chemfwd_jobs}
