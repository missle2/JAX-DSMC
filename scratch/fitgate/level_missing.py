"""Which leveldensity / leveldiffuse tasks have a result, by position in their node's pack of 4."""
import re
import sys
from pathlib import Path

sys.path.insert(0, "examples/mesh/cluster")
import study  # noqa: E402

ROOT = Path("examples/mesh/results/fitgate/level")
for group, build in (("leveldensity", study._leveldensity_jobs), ("leveldiffuse", study._leveldiffuse_jobs)):
    jobs = build(4)
    done = [0] * 4
    for i, (tag, cmd) in enumerate(jobs.items()):
        case, mode, f, seed = re.search(r"level_gate.py (\w+) (\w+).*--fnum (\S+) --seeds (\d+)", cmd).groups()
        folder = f"density_f{f}" + ("_pool1" if "--pooled" in cmd else "")
        name = f"{case}_{mode}" + ("_diffuse" if "--diffuse" in cmd else "") + f"_{seed}.json"
        ok = (ROOT / folder / name).exists()
        rejected = (ROOT / folder / "rejected" / name).exists()
        done[i % 4] += ok or rejected
        if i % 4 == 0 or ok or rejected:
            print(group, i, "slot", i % 4, tag, "done" if ok else "rejected" if rejected else "MISSING")
    print(group, len(jobs), "tasks; results by slot", done)
