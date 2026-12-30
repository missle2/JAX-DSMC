"""Perlmutter comparison matrix. Keep seed ranges identical in plans and reports."""

DISKS = (
    "c10_hot_m2",
    "c10_diff_M3_kn02",
    "c25_diff_m2",
    "c10_diff_kn10_m2",
    "c10_spec",
    "c10_spec_M3_kn02",
    "c25_spec_m2",
    "c10_spec_kn10",
    "c10_spec_h1000",
    "c10_diff_M032_h1000",
    "c10_spec_M032_h1000",
    "c10_diff",
    "c03_diff_m2",
    "c03_spec_m2",
)
NEW_FD = ("c10_diff", "c03_diff_m2", "c03_spec_m2")
SPHERES = ("sphere_spec", "sphere_diffuse")
OUTPUT = "examples/mesh/results/fitgate/level_pair"


def cases(group):
    if group == "sphere":
        return SPHERES
    if group == "disk":
        return DISKS
    if group == "all":
        return SPHERES + DISKS
    if group not in SPHERES + DISKS:
        raise ValueError(group)
    return (group,)


def plan(group, n):
    for gate in cases(group):
        for seed in range(2048, 2048 + n):
            yield f"pair_{gate}_s{seed}", f"scratch/flank/level_pair_gate.py {gate} {seed}"
    for gate in cases(group):
        for seed in range(2048, 2048 + n):
            if gate in NEW_FD:
                yield (
                    f"pair_fd_{gate}_s{seed}",
                    f"scratch/fitgate/reference_fd.py --gate {gate} --signed-ladder --out {OUTPUT} --seeds {seed} {seed + 1}",
                )
            if gate in SPHERES:
                # Existing specular f2 shape FDs cover expand, stretch and bend.
                for mode in ("fd", "shift") if gate == "sphere_diffuse" else ("shift",):
                    flags = "--diffuse --fnum 0.4" if gate == "sphere_diffuse" else "--fnum 2"
                    yield (
                        f"pair_{mode}_{gate}_s{seed}",
                        f"scratch/fitgate/level_gate.py sphere {mode} {flags} --bounces 256 --out {OUTPUT} --seeds {seed} {seed + 1}",
                    )


if __name__ == "__main__":
    import sys

    n = int(sys.argv[2])
    if n < 4 or n % 4:
        raise ValueError("Use a positive multiple of four histories")
    for row in plan(sys.argv[1], n):
        print(*row, sep="\t")
