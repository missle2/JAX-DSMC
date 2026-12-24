"""Write ``heatbath_qk.json`` from the histories shipped with hyStrath's heatBath-5species.

    python make_heatbath.py /path/to/heatBath-5species

Trend comparison only: the case uses the QK model, so its rates are not TCE's.  Each history of
10000 samples is reduced to 60 bins, logarithmic in time; the bin means smooth the noise.
"""

import json
import os
import sys

import numpy as np

NAMES = ("rhoN_N2", "rhoN_O2", "rhoN_NO", "rhoN_N", "rhoN_O")
TEMPS = ("Tov_mixture", "Ttra_mixture", "Trot_mixture", "Tvib_mixture")


def main():
    src = os.path.join(sys.argv[1], "gnuplot", "solution")
    data = {n: np.loadtxt(os.path.join(src, n)) for n in NAMES + TEMPS}
    time = data["rhoN_N2"][:, 0]
    edges = np.geomspace(time[0] * 0.999, time[-1] * 1.001, 61)
    index = np.digitize(time, edges) - 1
    used = np.unique(index)
    out = {
        "source": "hyStrath (OpenFOAM v1706) run/hyStrath/dsmcFoam+/heatBath-5species",
        "model": "QK chemistry, VHS with Larsen-Borgnakke, all relaxation numbers 1",
        "use": "trend only: the reaction model is not TCE",
        "initial": {
            "temperature_K": 30000.0,
            "rhoN_N2": 1.21753030168e22,
            "rhoN_O2": 3.23647295384e21,
        },
        "time_s": [float(f"{time[index == b].mean():.5g}") for b in used],
    }
    for name, d in data.items():
        out[name] = [float(f"{d[index == b, 1].mean():.5g}") for b in used]
    with open(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "heatbath_qk.json"), "w"
    ) as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
