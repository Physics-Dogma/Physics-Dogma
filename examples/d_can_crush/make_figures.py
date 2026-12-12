"""Figures and tables of the can crush example from results/studies (run studies.py first).

    python examples/d_can_crush/make_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import plotting as P  # noqa: E402
import studies as S  # noqa: E402

RES = HERE / "results"
EXP_PEAK = (1263.0, 1300.0)       # N, Hanafusa 1996 Table 6-2, empty 202/211 cans (130.35, 132.50, 129.00 kgf)
SPEC_BAND = (890.0, 1335.0)       # N, US industry column strength specification (200 to 300 lbf)
THEORY_MEAN = (250.0, 460.0)      # N, estimate window of references.md (Alexander, Abramowicz-Jones, diamond mode lower)


def load(**cfg):
    name = S.name_of({**S.BASE, **cfg})
    j = S.OUT / f"{name}.json"
    if not j.exists():
        return None, None
    return json.loads(j.read_text()), np.load(S.OUT / f"{name}.npz")


def metrics(d):
    """Peak load etc. from the force-displacement arrays, smoothed over 0.2 mm of platen travel (the raw force
    oscillates at the element wave frequency)."""
    D, F = d["disp"] * 1e3, d["force"]
    g = np.arange(0.0, D.max(), 0.02)
    f = np.interp(g, D, F)
    fs = np.convolve(np.pad(f, (5, 4), mode="edge"), np.ones(10) / 10, mode="valid")
    i = int(np.argmax(fs))
    post = (g > g[i]) & (g < g[i] + 3.0)
    m = lambda a, b: float(f[(g >= a) & (g <= b)].mean())
    return dict(peak=float(fs[i]), peak_disp=float(g[i]), min_after=float(fs[post].min()) if post.any() else float("nan"),
                mean_5_20=m(5, 20), mean_10_20=m(10, 20))


def fd(ax, d, color, label, lw=1.2, n=25):
    D, F = d["disp"] * 1e3, d["force"]
    ax.plot(D, P.smooth(F, n), color=color, lw=lw, label=label)


def exp_marks(ax, xmax):
    ax.errorbar([0.0], [np.mean(EXP_PEAK)], yerr=[[np.mean(EXP_PEAK) - EXP_PEAK[0]], [EXP_PEAK[1] - np.mean(EXP_PEAK)]], color=P.BLACK, marker="D",
                ms=5, capsize=3, lw=1.2, label="experiment: peak load, 3 lots (Hanafusa 1996)", clip_on=False)
    for y in SPEC_BAND:
        ax.hlines(y, 0, xmax, colors=P.BLACK, linestyles=":", lw=0.9)
    ax.text(xmax, SPEC_BAND[1] + 15, "US specification band for the peak", ha="right", va="bottom", fontsize=8, color=P.BLACK)
    for y in THEORY_MEAN:
        ax.hlines(y, 0, xmax, colors=P.BLACK, linestyles="--", lw=0.9)
    ax.text(xmax, THEORY_MEAN[1] + 10, "theory window of the mean crush load (not a measurement)", ha="right", va="bottom", fontsize=8, color=P.BLACK)


def fig_force_displacement():
    meshes = [(dict(h_circ=1.0, h_ax=0.5), P.BLUE, "1.0 x 0.5 mm (finest)"), (dict(h_circ=1.0, h_ax=1.0), P.GREEN, "1.0 x 1.0 mm"),
              (dict(h_circ=2.0, h_ax=1.0), P.CYAN, "2.0 x 1.0 mm"), (dict(h_circ=2.0, h_ax=2.0), P.MAGENTA, "2.0 x 2.0 mm (real-time target)")]
    fig, ax = plt.subplots(figsize=(11.2, 4.4))
    for cfg, col, lab in meshes:
        s, d = load(**cfg)
        if s is not None:
            fd(ax, d, col, f"{lab}, {s['elements']} elements", lw=1.5 if col == P.BLUE else 1.0)
    exp_marks(ax, 20.0)
    ax.set_xlabel("platen displacement (mm)")
    ax.set_ylabel("platen force (N)")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 1500)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.set_title("355 ml can, axial crush at 1 m/s (3004-H19 body, 5182 lid), this work: Warp, mesh sequence", fontsize=9)
    fig.tight_layout()
    fig.savefig(RES / "force_displacement.png")
    plt.close(fig)


def fig_convergence():
    rows = []
    for cfg in S.STUDIES["mesh"]:
        s, d = load(**cfg)
        if s is not None:
            rows.append({**s, **{"m_" + k: v for k, v in metrics(d).items()}})
    if not rows:
        return
    rows.sort(key=lambda s: -s["h_circ"] * s["h_ax"])
    lab = [f"{s['h_circ']:g} x {s['h_ax']:g}" for s in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.6))
    ax[0].plot(x, [s["m_peak"] for s in rows], "o-", color=P.BLUE, label="this work")
    ax[0].axhspan(EXP_PEAK[0], EXP_PEAK[1], color=P.BLACK, alpha=0.25, lw=0, label="experiment")
    ax[0].set_ylabel("peak load (N)")
    ax[0].set_ylim(0, 1500)
    ax[1].plot(x, [s["m_mean_5_20"] for s in rows], "o-", color=P.BLUE, label="this work")
    ax[1].axhspan(*THEORY_MEAN, color=P.BLACK, alpha=0.15, lw=0, label="theory window (not a measurement)")
    ax[1].set_ylabel("mean load, platen travel 5 to 20 mm (N)")
    ax[1].set_ylim(0, 900)
    for a in ax:
        a.set_xticks(x)
        a.set_xticklabels(lab, rotation=30, fontsize=8)
        a.set_xlabel("element size, circumferential x axial (mm)")
        a.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(RES / "mesh_convergence.png")
    plt.close(fig)


def fig_sensitivity():
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.8), sharey=True)
    sets = [("platen speed", [dict(speed=2.0), dict(speed=1.0), dict(speed=0.5), dict(speed=0.25)], lambda c: f"{c['speed']:g} m/s"),
            ("uniform mass scaling factor", [dict(mass_factor=1.0), dict(mass_factor=4.0), dict(mass_factor=16.0), dict(mass_factor=64.0)],
             lambda c: f"x{c['mass_factor']:g}"),
            ("hourglass coefficients", [dict(eps=(0.005, 0.0125, 0.0125)), dict(eps=(0.02, 0.05, 0.05)), dict(eps=(0.08, 0.2, 0.2))],
             lambda c: f"x{c['eps'][0] / 0.02:g}")]
    base = (dict(speed=1.0), dict(mass_factor=1.0), dict(eps=(0.02, 0.05, 0.05)))
    for ax, (title, cfgs, lab) in zip(axs, sets):
        var = iter(P.VARIANTS)
        for cfg in cfgs:
            s, d = load(**cfg)
            if s is None:
                continue
            col = P.BLUE if cfg in base else next(var)
            fd(ax, d, col, lab({**S.BASE, **cfg}) + f" (peak {metrics(d)['peak']:.0f}, mean {metrics(d)['mean_5_20']:.0f} N)", lw=1.5 if col == P.BLUE else 1.0)
        ax.set_xlabel("platen displacement (mm)")
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, 20)
        ax.set_ylim(0, 1500)
        ax.legend(fontsize=8, loc="upper right")
    axs[0].set_ylabel("platen force (N)")
    fig.tight_layout()
    fig.savefig(RES / "sensitivity.png")
    plt.close(fig)


def fig_foot():
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for cfg, col in [(dict(foot=5.0), P.GREEN), (dict(foot=10.0), P.BLUE), (dict(foot=15.0), P.MAGENTA)]:
        s, d = load(**cfg)
        if s is not None:
            fd(ax, d, col, f"foot height {cfg['foot']:g} mm (peak {metrics(d)['peak']:.0f} N)", lw=1.4 if col == P.BLUE else 1.0)
    exp_marks(ax, 20.0)
    ax.set_xlabel("platen displacement (mm)")
    ax.set_ylabel("platen force (N)")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 2000)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.62), fontsize=9)
    ax.set_title("sensitivity to the assumed height of the can foot (mesh 2.0 x 1.0 mm, 1 m/s)", fontsize=9)
    fig.tight_layout()
    fig.savefig(RES / "foot_sensitivity.png")
    plt.close(fig)


def fig_energy():
    s, d = load(h_circ=2.0, h_ax=1.0)
    if s is None:
        return
    e = d["energies"]
    t = e[:, 0] * 1e3
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.6))
    ax[0].plot(t, e[:, 8], color=P.BLACK, lw=1.4, label="external work (platen)")
    ax[0].plot(t, e[:, 2], color=P.BLUE, lw=1.4, label="internal (elastic + plastic)")
    ax[0].plot(t, e[:, 3], color=P.GREEN, lw=1.0, label="plastic dissipation")
    ax[0].plot(t, e[:, 4], color=P.CYAN, lw=1.0, label="hourglass")
    ax[0].plot(t, e[:, 6], color=P.MAGENTA, lw=1.0, label="friction / contact dissipation")
    ax[0].plot(t, e[:, 1], color="#888888", lw=1.0, label="kinetic")
    ax[0].set_xlabel("simulated time (ms)")
    ax[0].set_ylabel("energy (J)")
    ax[0].legend(fontsize=8, loc="upper left")
    sinks = e[:, 1] + e[:, 2] + e[:, 4] + e[:, 6] + e[:, 7]
    err = (e[:, 8] - sinks) / np.maximum(np.abs(e[:, 8]), 1e-12)
    m = e[:, 8] > 0.05 * e[-1, 8]
    ax[1].plot(t[m], 100 * err[m], color=P.BLUE, lw=1.4, label="energy balance error")
    ax[1].plot(t[m], 100 * e[m, 1] / np.maximum(e[m, 2] + e[m, 4], 1e-12), color=P.GREEN, lw=1.2, label="kinetic / internal")
    ax[1].set_xlabel("simulated time (ms)")
    ax[1].set_ylabel("percent")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "energy_balance.png")
    plt.close(fig)


def fig_snapshots(cfg=dict(h_circ=1.0, h_ax=0.5)):
    s, d = load(**cfg)
    if s is None:
        return
    sd, sx, q = d["snap_disp"] * 1e3, d["snap_x"], d["quads"]
    n = len(sd) + 1
    fig, axs = plt.subplots(1, n, figsize=(1.9 * n, 4.6))
    P.render_can(axs[0], d["x0"], q)
    axs[0].set_title("undeformed", fontsize=8)
    for a, x, dd in zip(axs[1:], sx, sd):
        P.render_can(a, x, q)
        a.set_title(f"platen {dd:.0f} mm", fontsize=8)
    fig.suptitle(f"355 ml can crushed at 1 m/s, mesh {s['h_circ']:g} x {s['h_ax']:g} mm, {s['elements']} elements (front half removed)", fontsize=9)
    fig.tight_layout()
    fig.savefig(RES / "snapshots.png")
    plt.close(fig)


def table_rows():
    out = []
    for st in S.STUDIES:
        for cfg in S.STUDIES[st]:
            s, _ = load(**cfg)
            if s is None:
                continue
            out.append((st, s))
    return out


def write_tables():
    lines = ["| study | mesh circ x ax (mm) | elements | speed (m/s) | mass factor | target dt | hourglass x | imperf. (t) | seed | friction | backend | peak (N) | peak disp (mm) | min after peak (N) | mean 5-20 mm (N) | mean 10-20 mm (N) | max KE/int | hg/int | balance err | steps/s | wall (s) |",
             "|" + "---|" * 21]
    for st, s in table_rows():
        mt = metrics(np.load(S.OUT / f"{s['name']}.npz"))
        lines.append(f"| {st} | {s['h_circ']:g} x {s['h_ax']:g} | {s['elements']} | {s['speed']:g} | {s['mass_factor']:g} | {s['target_dt'] or '-'} | "
                     f"{s['eps'][0] / 0.02:g} | {s['imperfection']:g} {s['imp_kind']} | {s['seed']} | {s['friction']:g} | {s['backend']} | {mt['peak']:.0f} | "
                     f"{mt['peak_disp']:.2f} | {mt['min_after']:.0f} | {mt['mean_5_20']:.0f} | {mt['mean_10_20']:.0f} | {s['kin_over_int_max']:.3f} | {s['hourglass_over_internal']:.2f} | "
                     f"{s['balance_error']:+.3f} | {s['steps_per_s']:.0f} | {s['wall_s']:.0f} |")
    (RES / "tables.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    P.style()
    fig_force_displacement()
    fig_convergence()
    fig_sensitivity()
    fig_foot()
    fig_energy()
    fig_snapshots()
    write_tables()
    print("figures written to", RES)
