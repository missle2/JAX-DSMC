"""Summarise repeated wall_response.py logs. Only draws change across seeds."""

from pathlib import Path
import sys

import numpy as np


def load(path):
    fields = {}
    for line in Path(path).read_text().splitlines():
        if len(line.split()) == 4:
            key, *values = line.split()
            if key.isidentifier():
                fields[key] = np.asarray(values, float)
    base = fields["base_error"]
    fields["endpoint_error"] = base - fields["endpoint_to_wall_fit"]
    fields["fix_position"] = -fields["position_error"]
    fields["endpoint_fit_error"] = fields["position_error"] + (
        fields["endpoint_to_wall_exact"] - fields["endpoint_to_wall_fit"]
    )
    return fields


if __name__ == "__main__":
    samples = [load(path) for path in sys.argv[1:]]
    for name in samples[0]:
        data = np.stack([item[name] for item in samples])
        print(name, data.mean(0).round(4), "SE", (data.std(0, ddof=1) / len(data) ** 0.5).round(4))
    mean = {key: np.mean([s[key] for s in samples], axis=0) for key in samples[0]}
    base = mean["base_error"]
    for key in (
        "fix_position",
        "couple_out",
        "couple_both",
        "projection",
        "projection_coupled",
        "jump",
        "jump_coupled",
    ):
        reduction = 1 - np.linalg.norm(base + mean[key]) / np.linalg.norm(base)
        print(key, "synthetic error reduction", f"{reduction:.1%}")
