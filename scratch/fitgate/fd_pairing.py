"""FD pairing and per-realisation convergence (2026-12-16).

Every FD in the fit gate pairs the two sides by the random key (common random numbers): the
error bar is the seed-to-seed spread of the per-seed difference.  Here, from the stored sides:

* paired vs UNPAIRED error bars: each side treated as an independent sample (every + side
  against every - side), se = sqrt(s+^2 + s-^2) / (n^0.5 * step), and the correlation of the
  two sides that pairing exploits;
* per-realisation convergence in eps / h: for a fixed key, FD(h) at several h -- the mean's
  drift (bias, O(h^2) central / O(h) one-sided), the per-seed correlation of FD across h, and
  the spread of the raw difference dJ = J+ - J- against h (sd dJ ~ h^p: p = 1 a realisation
  smooth in the parameter, p = 0 fully decorrelated, the per-seed FD then not converging);
* consistency: the leave-one-out runs' J(R + h) against the switched FD's (the same key and
  start state, another script), and the three-point stencil per seed (forward / backward
  one-sided vs central at h 0.05).

Tables to scratch/fitgate/out/fd_pairing.{csv,tsv} / fd_convergence.{csv,tsv} and sheets
4-5 of adjoint_error_accounting.xlsx; figures to examples/mesh/figures/fitgate/fd_*.png.

    python3 scratch/fitgate/fd_pairing.py
"""

from __future__ import annotations

import csv
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from openpyxl import load_workbook  # noqa: E402
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402

RES = "examples/mesh/results/fitgate"
OUT = Path("scratch/fitgate/out")
FIG = Path("examples/mesh/figures/fitgate")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")


def merged(*patterns):
    rows = {}
    for pattern in patterns:
        for p in sorted(glob.glob(f"{RES}/{pattern}")):
            for line in open(p):
                r = json.loads(line)
                rows.setdefault(r["seed"], {}).update(r)
    return rows


# --- datasets: {name: {h: {seed: (j_plus, j_minus, step)}}} --------------------------------
# central: (J(+h), J(-h), 2h); one-sided: (J(+eps), J0, eps)


def switched(pattern, key="L300"):
    out = {}
    for s, r in merged(pattern).items():
        if f"j_{key}" in r:
            out[s] = (r[f"j_{key}"][0], r[f"j_{key}"][1], 2 * r["h"])
    return out


def one_sided(rows, jkey, step, j0="objective"):
    return {s: (r[jkey], r[j0], step) for s, r in rows.items() if jkey in r and j0 in r}


def central_keys(rows, plus, minus, step):
    return {s: (r[plus], r[minus], step) for s, r in rows.items() if plus in r and minus in r}


def central_list(rows, key, step):
    return {s: (r[key][0], r[key][1], step) for s, r in rows.items() if key in r}


def datasets():
    d = {}
    sw = {"Switched FD, specular M10 radius": [("splitsw_c10_spec_s*", 0.1),
                                               ("splitsw_c10_spec_h0.05_s*", 0.05),
                                               ("splitsw_c10_spec_h0.025_s*", 0.025)],
          "Switched FD, specular M10 cos 2θ": [("splitsw_c10_spec_m2_s*", 0.1),
                                               ("splitsw_c10_spec_m2_h0.05_s*", 0.05)],
          "Switched FD, diffuse M10 radius": [("splitsw_c10_diff_s*", 0.1),
                                              ("splitsw_c10_diff_h0.05_s*", 0.05)],
          "Switched FD, diffuse M10 cos 2θ": [("splitsw_c10_diff_m2_s*", 0.1),
                                              ("splitsw_c10_diff_m2_h0.05_s*", 0.05)],
          "Switched FD, specular nose bump": [("splitsw_c10_spec_bn_s*", 0.1)],
          "Switched FD, specular side bumps": [("splitsw_c10_spec_bs_s*", 0.1)]}  # fmt: skip
    for m in ("M032", "M1", "M3", "M5", "M20", "M3_kn02"):
        sw[f"Switched FD, specular {m.replace('_kn02', ' Kn0.2')} radius"] = [
            (f"splitsw_c10_spec_{m}_h0.05_s*", 0.05)]
    for name, parts in sw.items():
        d[name] = {h: switched(p) for p, h in parts}
    d["Switched FD, specular M10 radius, L1000"] = {
        h: switched(p, "L1000") for p, h in sw["Switched FD, specular M10 radius"]}
    shift = merged("shift_c10_spec_s*", "shift4_c10_spec_s*", "shiftx_c10_spec_s*",
                   "shiftf_c10_spec_s*")  # fmt: skip
    d["Shift route, radius (one-sided)"] = {
        e: one_sided(shift, f"j_radius_{e}", e) for e in (0.4, 0.2, 0.1, 0.05)}
    d["Shift route, nose (one-sided)"] = {
        e: one_sided(shift, f"j_nose_{e}", e) for e in (0.4, 0.2, 0.1)}
    vel = merged("vel_c10_spec_s*")
    d["Velocity route, radius (one-sided)"] = {
        e: one_sided(vel, f"j_vel_radius_{e}", e) for e in (0.2, 0.1, 0.05)}
    slip = merged("vslip_c10_spec_s*", "slipt_c10_spec_s*")
    d["Order (slip) route, radius (central)"] = {
        e: central_keys(slip, f"j_slipt_radius_{e}", f"j_slipt_radius_{-e}", 2 * e)
        for e in (0.1, 0.05)}
    d["Velocity gas response (vgas, central)"] = {
        e: central_keys(slip, f"j_vgas_radius_{e}", f"j_vgas_radius_{-e}", 2 * e)
        for e in (0.1, 0.05)}
    volo = merged("volo_c10_spec_s*")
    d["Volume only (volo, central)"] = {
        h: central_list(volo, f"j_volo_{h}", 2 * h) for h in (0.05, 0.025)}
    volh2 = merged("volh2_c10_spec_s*")
    d["Frozen wall-only (volh2, central)"] = {
        h: central_list(volh2, f"j_frozen_{h}", 2 * h) for h in (0.05, 0.025)}
    sel = merged("sel_c10_spec_s*")
    d["Shift route, all hits (hitsel, one-sided)"] = {
        e: one_sided(sel, f"j_sel_all_{e}", e) for e in (0.2, 0.1)}
    seld = merged("sel_c10_diff_s*")
    d["Diffuse shift route, all hits (one-sided)"] = {
        e: one_sided(seld, f"j_sel_all_{e}", e) for e in (0.2, 0.1)}
    loo = merged("loo_c10_spec_s*")
    d["Leave-one-out true move (one-sided)"] = {0.05: one_sided(loo, "j_true", 0.05)}
    d["Leave-one-out route composite (one-sided)"] = {0.05: one_sided(loo, "j_comp", 0.05)}
    return {k: {h: v for h, v in hs.items() if len(v) > 2} for k, hs in d.items()}


def unswitched():
    """The variant gates' unswitched central FDs: per seed at h 0.1 / 0.05 (no sides
    stored: convergence only)."""
    out = {}
    for g, label in (("c10_spec", "specular M10 radius"), ("c10_spec_m2", "specular M10 cos 2θ"),
                     ("c10_diff", "diffuse M10 radius"), ("c10_diff_m2", "diffuse M10 cos 2θ"),
                     ("c10_spec_kn2", "specular M10 Kn2 radius"),
                     ("c10_spec_dt2", "specular M10 dt/2 radius"),
                     ("c10_spec_2dt", "specular M10 2dt radius")):  # fmt: skip
        rs = {}
        for p in glob.glob(f"{RES}/{g}_base*_s*.jsonl"):
            for line in open(p):
                r = json.loads(line)
                if r.get("gate") == g and r.get("fd"):
                    rs[r["seed"]] = dict(zip(r["fd_steps"], r["fd"], strict=True))
        if rs:
            out[f"Unswitched FD, {label}"] = rs
    return out


# --- statistics ----------------------------------------------------------------------------


def pairing_row(name, h, data):
    a = np.array(list(data.values()))
    jp, jm, step = a[:, 0], a[:, 1], a[0, 2]
    n = len(a)
    fd = (jp - jm) / step
    se_p = fd.std(ddof=1) / n**0.5
    se_u = np.sqrt(jp.var(ddof=1) + jm.var(ddof=1)) / (n**0.5 * step)
    rho = np.corrcoef(jp, jm)[0, 1]
    return [name, h, n, f"{fd.mean():+.5g}", f"{se_p:.3g}", f"{se_u:.3g}", f"{se_u / se_p:.2f}",
            f"{rho:.4f}", f"{(se_u / se_p) ** 2:.0f}"]  # fmt: skip


def convergence_rows(name, hs):
    rows = []
    keys = sorted(hs, reverse=True)
    for i, h1 in enumerate(keys):
        for h2 in keys[i + 1 :]:
            common = sorted(set(hs[h1]) & set(hs[h2]))
            if len(common) < 3:
                continue
            a = np.array([hs[h1][s] for s in common])
            b = np.array([hs[h2][s] for s in common])
            f1, f2 = (a[:, 0] - a[:, 1]) / a[:, 2], (b[:, 0] - b[:, 1]) / b[:, 2]
            d1, d2 = a[:, 0] - a[:, 1], b[:, 0] - b[:, 1]
            p = np.log(d1.std(ddof=1) / d2.std(ddof=1)) / np.log(h1 / h2)
            diff = f1 - f2
            rows.append([name, f"{h1} vs {h2}", len(common), f"{f1.mean():+.4g}",
                         f"{f2.mean():+.4g}", f"{diff.mean():+.4g} ± "
                         f"{diff.std(ddof=1) / len(diff) ** 0.5:.2g}",
                         f"{np.corrcoef(f1, f2)[0, 1]:.2f}", f"{f1.std(ddof=1):.3g}",
                         f"{f2.std(ddof=1):.3g}", f"{p:.2f}"])  # fmt: skip
    return rows


def unswitched_rows(name, rs):
    s = [x for x in rs.values() if 0.1 in x and 0.05 in x]
    f1 = np.array([x[0.1] for x in s])
    f2 = np.array([x[0.05] for x in s])
    diff = f1 - f2
    # dJ = 2 h FD
    p = np.log((0.2 * f1).std(ddof=1) / (0.1 * f2).std(ddof=1)) / np.log(2.0)
    return [name, "0.1 vs 0.05", len(s), f"{f1.mean():+.4g}", f"{f2.mean():+.4g}",
            f"{diff.mean():+.4g} ± {diff.std(ddof=1) / len(diff) ** 0.5:.2g}",
            f"{np.corrcoef(f1, f2)[0, 1]:.2f}", f"{f1.std(ddof=1):.3g}", f"{f2.std(ddof=1):.3g}",
            f"{p:.2f}"]  # fmt: skip


def consistency():
    """The leave-one-out J(R + h) vs the switched FD's at h 0.05 (same key, same start state,
    another script), and per seed the three-point stencil."""
    loo = merged("loo_c10_spec_s*")
    sw = merged("splitsw_c10_spec_h0.05_s*")
    common = sorted(set(loo) & set(sw))
    jp_loo = np.array([loo[s]["j_true"] for s in common])
    jp_sw = np.array([sw[s]["j_L300"][0] for s in common])
    jm = np.array([sw[s]["j_L300"][1] for s in common])
    j0 = np.array([loo[s]["objective"] for s in common])
    h = 0.05
    fwd, bwd, cen = (jp_sw - j0) / h, (j0 - jm) / h, (jp_sw - jm) / (2 * h)
    curv = (jp_sw - 2 * j0 + jm) / h**2

    def ms(x):
        return f"{x.mean():+.4f} ± {x.std(ddof=1) / len(x) ** 0.5:.4f}"

    return {
        "n": len(common),
        "max |J+ loo - J+ switched|": float(np.abs(jp_loo - jp_sw).max()),
        "forward one-sided": ms(fwd), "backward one-sided": ms(bwd), "central": ms(cen),
        "forward - backward (= h J'')": ms(fwd - bwd), "J'' per seed": ms(curv),
        "per-seed sd forward / backward / central": f"{fwd.std(ddof=1):.3f} / "
        f"{bwd.std(ddof=1):.3f} / {cen.std(ddof=1):.3f}",
        "corr(forward, backward) per seed": f"{np.corrcoef(fwd, bwd)[0, 1]:.2f}",
        "_arrays": (fwd, bwd, cen),
    }  # fmt: skip


# --- figures -------------------------------------------------------------------------------


def style(ax, zero=True):
    ax.set_facecolor("white")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)
    if zero:
        ax.axhline(0.0, color=INK2, lw=0.8)


def fig_pairing(rows):
    rows = sorted(rows, key=lambda r: float(r[6]))
    fig, ax = plt.subplots(figsize=(10, 0.32 * len(rows) + 1.6))
    style(ax, zero=False)
    y = np.arange(len(rows))
    ratio = np.array([float(r[6]) for r in rows])
    ax.hlines(y, 1.0, ratio, color=GRID, lw=2)
    ax.plot(ratio, y, "o", ms=7, color="#257de0", mec="white", mew=1.2)
    ax.set_yticks(y, [f"{r[0]}, h {r[1]} (n {r[2]})" for r in rows], fontsize=8)
    ax.set_xlim(0.95, max(2.0, ratio.max() * 1.05))
    ax.axvline(1.0, color=INK2, lw=0.8)
    ax.set_xlabel("unpaired / paired standard error  (seeds needed unpaired = ratio² × paired)",
                  color=INK)  # fmt: skip
    ax.set_title("What pairing the two sides by random key buys, per FD", loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "fd_pairing.png", dpi=150, facecolor="white")
    plt.close(fig)


def fig_convergence(d, cons):
    panels = (("Switched FD, specular M10 radius", "central"),
              ("Switched FD, specular M10 cos 2θ", "central"),
              ("Switched FD, diffuse M10 radius", "central"),
              ("Switched FD, diffuse M10 cos 2θ", "central"),
              ("Shift route, radius (one-sided)", "one-sided"),
              ("Velocity route, radius (one-sided)", "one-sided"))  # fmt: skip
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    rng = np.random.default_rng(0)
    for ax, (name, kind) in zip(axes.flat, panels, strict=True):
        style(ax)
        hs = d[name]
        keys = sorted(hs)
        common = sorted(set.intersection(*(set(hs[h]) for h in keys)))
        while len(common) < 3 and len(keys) > 2:  # drop the step run on other seeds
            keys = max(([k for k in keys if k != h] for h in keys),
                       key=lambda ks: len(set.intersection(*(set(hs[k]) for k in ks))))
            common = sorted(set.intersection(*(set(hs[h]) for h in keys)))
        show = rng.choice(common, size=min(40, len(common)), replace=False)
        for s in show:
            f = [(hs[h][s][0] - hs[h][s][1]) / hs[h][s][2] for h in keys]
            ax.plot(keys, f, "-", color="#9dc8f7", lw=0.8, alpha=0.8)
        means, ses = [], []
        for h in keys:
            a = np.array(list(hs[h].values()))
            f = (a[:, 0] - a[:, 1]) / a[:, 2]
            means.append(f.mean())
            ses.append(f.std(ddof=1) / len(f) ** 0.5)
        ax.errorbar(keys, means, yerr=2 * np.array(ses), fmt="o-", color=INK, ms=7, mec="white",
                    mew=1.2, elinewidth=2, capsize=0, zorder=5, label="mean ± 2σ (all seeds)")  # fmt: skip
        ax.set_xscale("log")
        ax.set_xticks(keys, [str(h) for h in keys])
        ax.minorticks_off()
        ax.set_title(f"{name}\n{len(show)} of {len(common)} seeds at every h ({kind})",
                     loc="left", fontsize=10, color=INK)  # fmt: skip
        ax.set_xlabel("h / ε", color=INK)
    axes[0, 0].legend(frameon=False, fontsize=8, labelcolor=INK)
    axes[0, 0].set_ylabel("FD per seed (thin lines: one key each)", color=INK)
    axes[1, 0].set_ylabel("FD per seed (thin lines: one key each)", color=INK)
    fig.suptitle("Per-realisation FD against the step: a fixed key does not converge "
                 "(spread grows ~1/h); the mean does", x=0.01, ha="left", color=INK, fontsize=13)  # fmt: skip
    fig.tight_layout()
    fig.savefig(FIG / "fd_convergence.png", dpi=150, facecolor="white")
    plt.close(fig)


def fig_spread(d):
    names = [n for n in d if len(d[n]) >= 2]
    fig, ax = plt.subplots(figsize=(9, 6))
    style(ax, zero=False)
    hh = np.array([0.02, 0.5])
    for k, name in enumerate(names):
        keys = sorted(d[name])
        sd = []
        for h in keys:
            a = np.array(list(d[name][h].values()))
            sd.append((a[:, 0] - a[:, 1]).std(ddof=1))
        sd = np.array(sd)
        ax.plot(keys, sd / sd[-1], "o-", color=COLOURS[k % len(COLOURS)], ms=6,
                mec="white", mew=1.0, label=name, lw=2, ls="-" if k < 8 else "--")  # fmt: skip
    ax.plot(hh, np.ones(2), ":", color=INK2, lw=1.2)
    ax.text(0.021, 1.05, "p = 0: decorrelated (dJ independent of h)", color=INK2, fontsize=8)
    ax.plot(hh, hh / hh[-1] * 1.0, ":", color=INK2, lw=1.2)
    ax.text(0.025, 0.06, "p = 1: smooth per realisation (dJ ∝ h)", color=INK2, fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("h / ε", color=INK)
    ax.set_ylabel("sd over seeds of dJ = J₊ − J₋, relative to the largest h", color=INK)
    ax.set_title("How the per-seed difference shrinks with the step", loc="left", color=INK)
    ax.legend(frameon=False, fontsize=7, labelcolor=INK, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fd_spread_vs_h.png", dpi=150, facecolor="white")
    plt.close(fig)


def fig_stencil(cons):
    fwd, bwd, cen = cons["_arrays"]
    fig, ax = plt.subplots(figsize=(6, 5.5))
    style(ax)
    ax.plot(fwd, bwd, "o", ms=3, color="#257de0", alpha=0.6)
    lo, hi = np.percentile(np.r_[fwd, bwd], [0.5, 99.5])
    pad = 0.05 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    ax.plot([lo, hi], [lo, hi], ":", color=INK2)
    ax.plot(fwd.mean(), bwd.mean(), "D", ms=9, color="#f47230", mec=INK, label="means")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("forward one-sided (J(R+h) − J(R)) / h", color=INK)
    ax.set_ylabel("backward one-sided (J(R) − J(R−h)) / h", color=INK)
    ax.set_title(f"Specular M10 radius, h 0.05, {cons['n']} keys:\nthree-point stencil per seed "
                 f"(corr {cons['corr(forward, backward) per seed']})", loc="left", color=INK,
                 fontsize=10)  # fmt: skip
    ax.legend(frameon=False, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(FIG / "fd_stencil.png", dpi=150, facecolor="white")
    plt.close(fig)


# --- output --------------------------------------------------------------------------------


def write(name, head, rows, sheet):
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8-sig") as fh:
        csv.writer(fh).writerows([head, *rows])
    with open(OUT / f"{name}.tsv", "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh, delimiter="\t").writerows([head, *rows])
    path = OUT / "adjoint_error_accounting.xlsx"
    wb = load_workbook(path)
    if sheet in wb.sheetnames:
        del wb[sheet]
    ws = wb.create_sheet(sheet)
    ws.append(head)
    for r in rows:
        ws.append(r)
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="191919")
        c.alignment = Alignment(wrap_text=True, vertical="top")
    for col in ws.columns:
        ws.column_dimensions[col[0].column_letter].width = min(
            48, max(len(str(c.value or "")) for c in col) + 2)
    ws.freeze_panes = "B2"
    wb.save(path)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    d = datasets()
    pair = [pairing_row(n, h, v) for n, hs in d.items() for h, v in sorted(hs.items())]
    write("fd_pairing", ["FD", "h / ε", "Seeds", "Mean FD", "Paired se", "Unpaired se",
                         "Unpaired / paired", "corr(J+, J−)", "Seed factor (ratio²)"], pair,
          "4 FD pairing")  # fmt: skip
    conv = [r for n, hs in d.items() for r in convergence_rows(n, hs)]
    conv += [unswitched_rows(n, rs) for n, rs in unswitched().items()]
    write("fd_convergence", ["FD", "Steps compared", "Common seeds", "Mean FD (larger h)",
                             "Mean FD (smaller h)", "Paired difference", "Per-seed corr",
                             "Per-seed sd (larger h)", "Per-seed sd (smaller h)",
                             "p in sd(dJ) ~ h^p"], conv, "5 FD convergence")  # fmt: skip
    cons = consistency()
    fig_pairing(pair)
    fig_convergence(d, cons)
    fig_spread(d)
    fig_stencil(cons)
    for r in pair:
        print("  ".join(str(x) for x in r))
    print()
    for r in conv:
        print("  ".join(str(x) for x in r))
    print()
    for k, v in cons.items():
        if not k.startswith("_"):
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()
