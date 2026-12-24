"""Chemistry job groups of ``examples/mesh/cluster/study.py`` (kept apart: main edits that file).

``chemprof``: where the reacting tube's time goes on an A100, one line per GPU.  All lines go to
one node (``PACK=8``); its four lanes take them in order:

    CHECK=1 PACK=8 bash examples/mesh/cluster/submit_pm.sh chemprof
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


CHEM_GROUPS = {"chemprof": _chemprof_jobs}
