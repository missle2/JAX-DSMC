"""Fixed physical durations for the M10 Kn=.5 specular resolution study."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    horizon: int
    fnum: int = 2
    grid: int = 1
    time_factor: float = 1
    archived: bool = False

    def overrides(self):
        k = self.time_factor
        return {
            "grid_scale": self.grid,
            "fnum_scale": float(self.fnum),
            "dt": 2.5e-5 / k,
            "warmup": int((3100 - self.horizon) * k),
            "steps": int(self.horizon * k),
            "window": int(200 * k),
            "timing_band": 10.0 * k,
            "a_max": max(128, int(512 / self.fnum / k)),
        }

    @property
    def particles(self):
        return self.grid**2 * 2 / self.fnum

    @property
    def ppc(self):
        return 250 / self.fnum

    @property
    def fd_steps(self):
        # Both primary controls at both steps already exist on the baseline.
        return {c: hs for c, hs in STEPS.items() if not self.archived or c.startswith("bump_")}


STEPS = {"radius": (0.05, 0.1), "mode2": (0.05, 0.1), "bump_nose": (0.05,), "bump_side": (0.05,)}
CASES = {
    "s_base": Case(300, archived=True),
    "s_sparse": Case(300, 4),
    "s_dense": Case(300, 1),
    "s_grid": Case(300, 4, 2),
    "s_halfdt": Case(300, time_factor=2),
    "s_twicedt": Case(300, time_factor=0.5),
    "l_base": Case(1000, archived=True),
    "l_sparse": Case(1000, 4),
    "l_thin": Case(1000, 8),
    "l_grid": Case(1000, 8, 2),
    "l_halfdt": Case(1000, 4, time_factor=2),
}
N_ADJ = 8
N_FD = 32


def configure(cfg, name, fd):
    case = CASES[name]
    if cfg["case"] != "circle_long" or cfg["mach"] != 10 or cfg["acc"] or cfg["knudsen"] != 0.5:
        raise ValueError("expected M10 Kn=.5 specular circle")
    if case.archived and not fd:
        raise ValueError("use the archived mapped-flight adjoints")
    cfg.update(case.overrides())
    # Split independent ensembles. Reuse seed indices within each arm across resolutions.
    return 10032 if fd else 1032
