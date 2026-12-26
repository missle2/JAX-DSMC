"""The preheated reacting H2/O2/Ar tube against SPARTA on the same files (``in.tube``).

    python3 -m examples.chem.h2o2.tube --seeds 16 --reference REF.json \
        --output examples/mesh/cluster/logs/chemfwd/h2o2_tube.json

A closed 1-D tube, specular ends, 0.5 mm, 500 cells of 1 um.  H2 : O2 : H : Ar =
0.50 : 0.25 : 0.05 : 0.20 at one pressure (0.34 atm): the left half at 2500 K and 1e24 m^-3, the
right half at 2000 K and 1.25e24 m^-3.  dt = 0.2 ns, 5000 steps (1 us), 200 particles per cell
on the left (about 112,000 per tube).  Initial mean free path 1.3-1.6 um (cell 0.6-0.8 of it),
collision time about 0.9 ns (dt about 0.22 of it).  The hot half ignites first (0-D ODE: half
of the H2 gone at 0.9 us at 2500 K, 1.8 us at 2000 K).  Profiles of T, Trot, Tvib, u and every
species in 50 blocks every 0.2 us, pooled over the 100 steps before.  Criterion: see
``reactor.py``.
"""

from __future__ import annotations

from examples.chem.h2o2 import reactor

if __name__ == "__main__":
    reactor.main(cases=("tube",), description=__doc__)
