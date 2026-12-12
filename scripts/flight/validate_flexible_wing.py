#!/usr/bin/env python
"""Validation of the flexible-wing glider models (src/aero/flexwing) → results/validation/flexwing/.

1. FE beam against analytic cantilever results: bending and torsion frequencies of a uniform beam (Blevins
   1979), static tip deflection under a tip load and a uniform load, tip twist under a torque, and the exact
   coupled bending-torsion frequencies of the Goland wing (transfer-matrix solution of the coupled ODEs);
   convergence with the number of elements.
2. Modal reduced model (ROM) against the full FE beam: static aeroelastic trim at 1 g and 2 g, and the
   free-flight response to a 1-cosine gust (controls held at trim), for 2 to 10 modes per half.
3. Aeroelastic method on the Goland wing: flutter speed and frequency of the time-domain model in strip mode
   (Jones' Wagner approximation) and with the vortex lattice, an independent k-method with the exact
   Theodorsen function, against Goland's 137.2 m/s, 70.7 rad/s; time-domain runs below and above flutter;
   V-g diagram.
4. The glider: section properties along the span, clamped-wing flutter and divergence speeds, aileron
   effectiveness and reversal speed, free-flight elastic-mode damping, static tip deflection and twist at
   1 g and in a 2 g pull-up.
5. Turbulence: Dryden spectra of the filters against MIL-F-8785C; Jones' C(k) against Theodorsen's.
6. Cost per 1 ms step and real-time factor of the physics (ROM and full FE, lattice and strip theory).

Plots: reference black, this work pure blue (#0000FF), DejaVu Sans, left and bottom axes only.

    python scripts/flight/validate_flexible_wing.py           # all (about 1 min)
    python scripts/flight/validate_flexible_wing.py --quick   # fewer points
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.aero.flexwing.aircraft import FlexibleAircraft, GliderControls  # noqa: E402
from src.aero.flexwing.beam import (Beam, BeamProps, cantilever_bending, cantilever_torsion,  # noqa: E402
                                    exact_coupled_frequencies)
from src.aero.flexwing.flutter import (GOLAND, GOLAND_REF, build_goland, critical_speed, eigen_sweep,  # noqa: E402
                                       free_flight_modes, goland_benchmark, theodorsen_k_method)
from src.aero.flexwing.glider import build_glider  # noqa: E402
from src.aero.flexwing.gust import DrydenTurbulence, OneMinusCosineGust  # noqa: E402
from src.aero.flexwing.trim import aileron_effectiveness, trim  # noqa: E402

OUT = ROOT / "results" / "validation" / "flexwing"
BLUE = "#0000FF"


def style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": False, "legend.frameon": False})
    return plt


# ------------------------------------------------------------------ 1. beam
def beam_validation(plt) -> dict:
    L, EI, GJ, m, Ia = 1.2, 15.0, 50.0, 0.1, 3.0e-4
    out = {"uniform_cantilever": {"L_m": L, "EI_Nm2": EI, "GJ_Nm2": GJ, "m_kg_m": m, "I_a_kg_m": Ia}}
    rows = []
    for ne in (2, 4, 8, 16, 32):
        b = Beam(L, BeamProps(EI, 100 * EI, GJ, m, Ia, 0.0), n_el=ne)
        w, V = b.modes(12)
        X = b.nodal(V)
        # classify modes: flapwise bending (w), torsion (phi)
        flap = [w[i] for i in range(len(w)) if np.abs(X[:, 0, i]).max() > 10 * np.abs(X[:, 4, i]).max() * 0.01
                and np.abs(X[:, 2, i]).max() < 1e-6 and np.abs(X[:, 4, i]).max() < 1e-6]
        tors = [w[i] for i in range(len(w)) if np.abs(X[:, 4, i]).max() > 1e-6 and np.abs(X[:, 0, i]).max() < 1e-6]
        P = 1.0
        f = np.zeros(b.ndof)
        f[-5] = P
        tipP = b.nodal(b.static(f))[-1, 0]
        tipq = b.nodal(b.static(b.distributed_load(qw=1.0)))[-1, 0]
        f = np.zeros(b.ndof)
        f[-1] = 1.0
        tipT = b.nodal(b.static(f))[-1, 4]
        rows.append({"n_el": ne, "bending_rad_s": flap[:3], "torsion_rad_s": tors[:2], "tip_load_deflection_m": tipP,
                     "uniform_load_deflection_m": tipq, "tip_torque_twist_rad": tipT})
    ana = {"bending_rad_s": cantilever_bending(EI, m, L, 3).tolist(), "torsion_rad_s": cantilever_torsion(GJ, Ia, L, 2).tolist(),
           "tip_load_deflection_m": L**3 / (3 * EI), "uniform_load_deflection_m": L**4 / (8 * EI),
           "tip_torque_twist_rad": L / GJ}
    out["uniform_cantilever"]["fe"] = rows
    out["uniform_cantilever"]["analytic"] = ana
    r20 = Beam(L, BeamProps(EI, 100 * EI, GJ, m, Ia, 0.0), n_el=20)
    w20, _ = r20.modes(12)
    # Goland coupled frequencies
    g = GOLAND
    d = (g["cg"] - g["ea"]) * g["chord"]
    ex = exact_coupled_frequencies(g["EI"], g["GJ"], g["mass"], g["I_ea"], d, g["half_span"], 400.0)
    gol = []
    for ne in (5, 10, 20, 40):
        b = Beam(g["half_span"], BeamProps(g["EI"], 100 * g["EI"], g["GJ"], g["mass"], g["I_ea"], d), n_el=ne)
        w, V = b.modes(10)
        X = b.nodal(V)
        coupled = [w[i] for i in range(len(w)) if np.abs(X[:, 2, i]).max() < 1e-6][:len(ex)]
        gol.append({"n_el": ne, "rad_s": coupled})
    out["goland_coupled_frequencies"] = {"exact_rad_s": ex.tolist(), "fe": gol}
    # errors at 20 elements
    b20 = Beam(L, BeamProps(EI, 100 * EI, GJ, m, Ia, 0.0), n_el=20)
    del w20, r20, b20
    last = rows[-1]
    out["errors_32_elements"] = {
        "bending_rel": [abs(a / b - 1) for a, b in zip(last["bending_rad_s"], ana["bending_rad_s"])],
        "torsion_rel": [abs(a / b - 1) for a, b in zip(last["torsion_rad_s"], ana["torsion_rad_s"])],
        "tip_load_rel": abs(last["tip_load_deflection_m"] / ana["tip_load_deflection_m"] - 1),
        "uniform_load_rel": abs(last["uniform_load_deflection_m"] / ana["uniform_load_deflection_m"] - 1),
        "tip_torque_rel": abs(last["tip_torque_twist_rad"] / ana["tip_torque_twist_rad"] - 1)}
    gl = gol[2]["rad_s"]
    out["goland_errors_20_elements_rel"] = [abs(a / b - 1) for a, b in zip(gl, ex)]
    # convergence plot
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    ne = [r["n_el"] for r in rows]
    for k, mk in zip(range(3), ("o", "s", "^")):
        err = [abs(r["bending_rad_s"][k] / ana["bending_rad_s"][k] - 1) if len(r["bending_rad_s"]) > k else np.nan
               for r in rows]
        ax[0].loglog(ne, err, color=BLUE, marker=mk, lw=1.0, label=f"bending mode {k + 1}")
    for k, mk in zip(range(2), ("D", "v")):
        err = [abs(r["torsion_rad_s"][k] / ana["torsion_rad_s"][k] - 1) if len(r["torsion_rad_s"]) > k else np.nan
               for r in rows]
        ax[0].loglog(ne, err, color=BLUE, marker=mk, ls="--", lw=1.0, label=f"torsion mode {k + 1}")
    ax[0].set_xlabel("Number of elements")
    ax[0].set_ylabel("Relative frequency error")
    ax[0].set_title("Uniform cantilever against beam theory", fontsize=10)
    ax[0].legend(fontsize=8)
    nes = [r["n_el"] for r in gol]
    for k in range(3):
        ax[1].plot(nes, [r["rad_s"][k] for r in gol], color=BLUE, marker="o", lw=1.0,
                   label="finite elements" if k == 0 else None)
        ax[1].axhline(ex[k], color="k", lw=0.9, ls=":", label="exact (coupled ODEs)" if k == 0 else None)
    ax[1].set_xlabel("Number of elements")
    ax[1].set_ylabel("Natural frequency [rad/s]")
    ax[1].set_title("Goland wing, coupled bending and torsion", fontsize=10)
    ax[1].legend(fontsize=8)
    fig.savefig(OUT / "beam_validation.png", dpi=150)
    plt.close(fig)
    return out


# ------------------------------------------------------------------ 2. ROM
def gust_response(cfg, n_t: float = 3.0, V: float = 11.0, v_m: float = 2.5, d_m: float = 6.0) -> dict:
    """Free flight through a vertical 1-cosine gust, controls held at the 1 g trim."""
    tr = trim(cfg, V, 1.0)
    ac = FlexibleAircraft(cfg)
    al = math.radians(tr["alpha_deg"])
    c, s = math.cos(al), math.sin(al)
    ac.place([0.0, 0.0, 30.0], R=np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]), v=[V, 0.0, 0.0])
    ac.state.eta = tr["eta"].copy()
    ctrl = GliderControls(elevator=math.radians(tr["elevator_deg"]),
                          throttle=float(min(1.0, tr["drag_N"] / ac.thrust(1.0, V))))
    n = ac.aero.n
    _, out, _, _, Vr = ac.loads(ac.state, ctrl, np.zeros((n, 3)))
    ac.state.lag = out.b[None, :] / (ac.aero.lam_coef * Vr)
    g = OneMinusCosineGust(v_m, d_m, 0.0)
    g.arm(ac.state.p, ac.state.v, lead=3.0)
    T, tip, twist, rbm, nz = [], [], [], [], []
    t0 = time.perf_counter()
    for k in range(int(n_t / ac.dt)):
        X = ac.state.p[None] + ac.aero.P @ ac.state.R.T
        ac.step(ctrl, g.velocity(X, ac.t))
        if k % 5 == 0:
            T.append(ac.t)
            w, tw = cfg.wing.tip(0, ac.state.eta)
            tip.append(w)
            twist.append(math.degrees(tw))
            rbm.append(abs(cfg.wing.root_moment(0, ac.state.eta)[0]))
            nz.append(ac.info.load_factor)
    wall = time.perf_counter() - t0
    return {"t": np.array(T), "tip": np.array(tip), "twist": np.array(twist), "rbm": np.array(rbm),
            "n": np.array(nz), "wall_per_step_us": 1e6 * wall / ac.steps, "trim": tr}


def rom_validation(plt, quick: bool) -> dict:
    full = build_glider(n_modes=None)
    modes = (2, 4, 6, 8) if quick else (2, 3, 4, 6, 8, 10)
    out = {"static": [], "gust": [], "modes": list(modes)}
    st_full = {n: trim(full, V, n) for V, n in ((11.0, 1.0), (15.0, 2.0))}
    for N in modes:
        cfg = build_glider(n_modes=N)
        row = {"n_modes": N}
        for (V, n), ref in zip(((11.0, 1.0), (15.0, 2.0)), st_full.values()):
            r = trim(cfg, V, n)
            row[f"{n:g}g"] = {"tip_deflection_rel_err": abs(r["tip_deflection_m"] / ref["tip_deflection_m"] - 1),
                              "tip_twist_abs_err_deg": abs(r["tip_twist_deg"] - ref["tip_twist_deg"]),
                              "root_moment_rel_err": abs(r["root_bending_moment_Nm"] / ref["root_bending_moment_Nm"] - 1),
                              "alpha_abs_err_deg": abs(r["alpha_deg"] - ref["alpha_deg"])}
        out["static"].append(row)
    out["static_full"] = {f"{k[1]:g}g_at_{k[0]:g}m_s": {kk: v for kk, v in r.items() if kk != "eta"}
                          for k, r in zip(((11.0, 1.0), (15.0, 2.0)), st_full.values())}
    gf = gust_response(full)
    out["gust_full_wall_per_step_us"] = gf["wall_per_step_us"]
    res = {}
    for N in modes:
        gr = gust_response(build_glider(n_modes=N))
        res[N] = gr
        dtip = gf["tip"] - gf["tip"][0]
        drbm = gf["rbm"] - gf["rbm"][0]
        out["gust"].append({
            "n_modes": N,
            "tip_peak_rel_err": abs((gr["tip"] - gr["tip"][0]).max() / dtip.max() - 1),
            "tip_history_max_err_rel_to_peak": float(np.abs(gr["tip"] - gf["tip"]).max() / np.abs(dtip).max()),
            "twist_history_max_err_deg": float(np.abs(gr["twist"] - gf["twist"]).max()),
            "root_moment_peak_rel_err": abs((gr["rbm"] - gr["rbm"][0]).max() / drbm.max() - 1),
            "load_factor_max_err": float(np.abs(gr["n"] - gf["n"]).max()),
            "wall_per_step_us": gr["wall_per_step_us"]})
    out["gust_full_peaks"] = {"tip_increment_m": float((gf["tip"] - gf["tip"][0]).max()),
                              "load_factor_max": float(gf["n"].max()),
                              "root_moment_max_Nm": float(gf["rbm"].max())}
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), constrained_layout=True)
    N6 = 6 if 6 in res else modes[-1]
    ax[0].plot(gf["t"], 100 * gf["tip"], color="k", lw=1.4, label="full FE beam (100 DOF per half)")
    ax[0].plot(res[N6]["t"], 100 * res[N6]["tip"], color=BLUE, lw=1.0, ls="--", label=f"{N6} modes per half")
    ax[0].set_xlabel("Time [s]")
    ax[0].set_ylabel("Left tip deflection [cm]")
    ax[0].legend(fontsize=8)
    ax[1].plot(gf["t"], gf["rbm"], color="k", lw=1.4, label="full FE beam")
    ax[1].plot(res[N6]["t"], res[N6]["rbm"], color=BLUE, lw=1.0, ls="--", label=f"{N6} modes per half")
    ax[1].set_xlabel("Time [s]")
    ax[1].set_ylabel("Root bending moment [N m]")
    ax[1].legend(fontsize=8)
    Ns = [r["n_modes"] for r in out["gust"]]
    ax[2].semilogy(Ns, [r["tip_history_max_err_rel_to_peak"] for r in out["gust"]], color=BLUE, marker="o",
                   label="gust: tip deflection history")
    ax[2].semilogy(Ns, [max(r["root_moment_peak_rel_err"], 1e-6) for r in out["gust"]], color=BLUE, marker="s",
                   ls="--", label="gust: peak root bending moment")
    ax[2].semilogy(Ns, [max(r["1g"]["tip_deflection_rel_err"], 1e-9) for r in out["static"]], color=BLUE, marker="^",
                   ls=":", label="1 g trim: tip deflection")
    ax[2].set_xlabel("Modes per half")
    ax[2].set_ylabel("Error relative to the full FE beam")
    ax[2].legend(fontsize=8)
    fig.suptitle("Reduced model against the full FE beam: 1-cosine gust 2.5 m/s, 6 m, at 11 m/s, controls fixed",
                 fontsize=10)
    fig.savefig(OUT / "rom_vs_full.png", dpi=150)
    plt.close(fig)
    return out


# ------------------------------------------------------------------ 3. Goland
def goland_validation(plt, quick: bool) -> dict:
    out = {"data": GOLAND, "reference": GOLAND_REF}
    out["strip_time_domain_model"] = goland_benchmark("strip", 8, 20, 20)
    out["vlm_time_domain_model"] = goland_benchmark("vlm", 8, 20, 20)
    g = GOLAND
    bm = Beam(g["half_span"], BeamProps(g["EI"], 100 * g["EI"], g["GJ"], g["mass"], g["I_ea"],
                                        (g["cg"] - g["ea"]) * g["chord"]), n_el=20)
    a = (0.5 - g["ea"]) / 0.5 * -1.0
    out["k_method_exact_theodorsen"] = theodorsen_k_method(bm, 0.5 * g["chord"], a, g["rho"])
    out["k_method_exact_theodorsen_rho_1.02"] = theodorsen_k_method(bm, 0.5 * g["chord"], a, 1.02)
    for k in ("strip_time_domain_model", "vlm_time_domain_model"):
        r = out[k]
        r["natural_frequencies"] = [float(x) for x in r["natural_frequencies"]]
        r["speed_rel_err"] = r["flutter_speed"] / GOLAND_REF["flutter_speed"] - 1 if r["flutter_speed"] else None
        r["frequency_rel_err"] = r["flutter_frequency"] / GOLAND_REF["flutter_frequency"] - 1 if r["flutter_frequency"] else None
    # V-g diagram (strip)
    cfg = build_goland()
    ac = FlexibleAircraft(cfg, aero_mode="strip", clamped=True, gravity=False)
    Vs = np.linspace(20, 180, 17 if quick else 33)
    sw = eigen_sweep(ac, Vs, n_track=4)
    acv = FlexibleAircraft(build_goland(), aero_mode="vlm", clamped=True, gravity=False)
    swv = eigen_sweep(acv, Vs, n_track=4)
    # time-domain runs at 0.95 and 1.05 of the strip flutter speed
    Vf = out["strip_time_domain_model"]["flutter_speed"]
    runs = {}
    for f in (0.95, 1.05):
        acs = FlexibleAircraft(build_goland(), aero_mode="strip", clamped=True, gravity=False)
        acs.v_clamped = np.array([f * Vf, 0.0, 0.0])
        acs.state.eta_d[:] = 0.0
        acs.state.eta[:] = 0.0
        acs.state.eta[1] = 0.01  # second mode of the left half (torsion-like) excited
        T, tw = [], []
        for k in range(3000):
            acs.step(GliderControls())
            if k % 4 == 0:
                T.append(acs.t)
                tw.append(math.degrees(cfg.wing.tip(0, acs.state.eta)[1]))
        runs[f] = (np.array(T), np.array(tw))
    out["time_domain_growth"] = {f"{f:g}": float(np.abs(tw[-250:]).max() / np.abs(tw[:250]).max())
                                 for f, (T, tw) in runs.items()}
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), constrained_layout=True)
    for j in range(2):
        ax[0].plot(sw["V"], sw["freq"][:, 2 * j], color=BLUE, lw=1.2, label="strip theory (this work)" if j == 0 else None)
        ax[0].plot(swv["V"], swv["freq"][:, 2 * j], color=BLUE, lw=1.0, ls="--", label="vortex lattice (this work)" if j == 0 else None)
        ax[1].plot(sw["V"], sw["zeta"][:, 2 * j], color=BLUE, lw=1.2, label="strip theory (this work)" if j == 0 else None)
        ax[1].plot(swv["V"], swv["zeta"][:, 2 * j], color=BLUE, lw=1.0, ls="--", label="vortex lattice (this work)" if j == 0 else None)
    ax[0].plot([GOLAND_REF["flutter_speed"]], [GOLAND_REF["flutter_frequency"]], "o", color="k", ms=6,
               label="Goland (1945): flutter point")
    ax[1].axvline(GOLAND_REF["flutter_speed"], color="k", lw=1.0, ls=":", label="Goland (1945): flutter speed")
    ax[1].axhline(0.0, color="0.6", lw=0.6)
    ax[0].set_xlabel("Airspeed [m/s]")
    ax[0].set_ylabel("Frequency [rad/s]")
    ax[1].set_xlabel("Airspeed [m/s]")
    ax[1].set_ylabel("Damping ratio")
    ax[0].legend(fontsize=8)
    ax[1].legend(fontsize=8)
    for f, ls in ((0.95, "-"), (1.05, "--")):
        T, tw = runs[f]
        ax[2].plot(T, tw, color=BLUE, lw=0.9, ls=ls, label=f"{f:g} × flutter speed")
    ax[2].set_xlabel("Time [s]")
    ax[2].set_ylabel("Tip twist [deg]")
    ax[2].legend(fontsize=8)
    fig.suptitle("Goland wing (clamped, sea level): eigenvalues and time-domain response", fontsize=10)
    fig.savefig(OUT / "goland_flutter.png", dpi=150)
    plt.close(fig)
    return out


# ------------------------------------------------------------------ 4. glider
def glider_validation(plt, quick: bool) -> dict:
    cfg = build_glider()
    sec = cfg.sections
    out = {"aircraft": {k: v for k, v in cfg.info.items()}, "params": {}}
    from src.aero.flexwing.glider import params_dict

    out["params"] = params_dict(cfg.params)
    out["section_root"] = {k: float(sec[k][0]) for k in ("chord", "EI_flap", "EI_chord", "GJ", "mass", "I_a", "d", "x_sc", "x_cg")}
    out["section_tip"] = {k: float(sec[k][-1]) for k in ("chord", "EI_flap", "EI_chord", "GJ", "mass", "I_a", "d", "x_sc", "x_cg")}
    out["section_parts_root_kg_m"] = {k: float(v) for k, v in sec["parts"].items()}
    out["wing_modes_hz"] = (cfg.wing.halves[0]["w_all"][:8] / (2 * math.pi)).tolist()
    ac = FlexibleAircraft(cfg, aero_mode="vlm", clamped=True, gravity=False)
    out["clamped_flutter"] = critical_speed(ac, 20.0, 300.0, "flutter", n_scan=40 if quick else 60)
    out["clamped_divergence"] = critical_speed(ac, 20.0, 400.0, "divergence", n_scan=30)
    # aileron effectiveness and reversal
    Vs = np.linspace(5, 90, 18)
    eff = np.array([aileron_effectiveness(cfg, V) for V in Vs])
    i = int(np.argmax(eff < 0.0)) if np.any(eff < 0.0) else None
    if i:
        a, b = Vs[i - 1], Vs[i]
        for _ in range(30):
            m = 0.5 * (a + b)
            if aileron_effectiveness(cfg, m) > 0:
                a = m
            else:
                b = m
        out["aileron_reversal_speed"] = 0.5 * (a + b)
    else:
        out["aileron_reversal_speed"] = None
    out["aileron_effectiveness"] = {"V": Vs.tolist(), "ratio": eff.tolist()}
    # free flight
    ff = []
    for V in (8.0, 11.0, 15.0, 20.0, 30.0, 40.0, 60.0):
        r = free_flight_modes(cfg, V)
        ff.append({"V": V, "elastic_min_damping": r["elastic_min_damping"],
                   "at_hz": r["elastic_min_damping_freq_hz"], "rigid_max_real": r["rigid_max_real"]})
    out["free_flight"] = ff
    # static deflection
    st = {}
    for V, n in ((9.0, 1.0), (11.0, 1.0), (15.0, 1.0), (20.0, 1.0), (15.0, 2.0)):
        r = trim(cfg, V, n)
        st[f"{n:g}g_{V:g}m_s"] = {k: v for k, v in r.items() if k != "eta"}
    out["static"] = st
    # V-g of the glider (clamped)
    Vg = np.linspace(5, 160, 21 if quick else 32)
    sw = eigen_sweep(ac, Vg, n_track=8)
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
    a = ax[0, 0]
    a.plot(sec["s"], sec["EI_flap"], color=BLUE, lw=1.2, label="flapwise bending EI")
    a.plot(sec["s"], sec["GJ"], color=BLUE, lw=1.2, ls="--", label="torsion GJ")
    a.set_xlabel("Distance from the wing root [m]")
    a.set_ylabel("Stiffness [N m²]")
    a.legend(fontsize=8)
    a = ax[0, 1]
    zmin = np.nanmin(sw["zeta"], axis=1)
    a.plot(sw["V"], zmin, color=BLUE, lw=1.2, label="least damped wing mode (this work)")
    a.axhline(0.0, color="0.6", lw=0.6)
    if out["clamped_flutter"]["speed"]:
        a.axvline(out["clamped_flutter"]["speed"], color="0.5", lw=0.8, ls=":",
                  label=f"flutter {out['clamped_flutter']['speed']:.0f} m/s")
    a.axvspan(8, 20, color="0.92", zorder=0, label="flight speeds")
    a.set_xlabel("Airspeed [m/s]")
    a.set_ylabel("Damping ratio (clamped wing)")
    a.legend(fontsize=8)
    a = ax[1, 0]
    a.plot(Vs, eff, color=BLUE, lw=1.2)
    a.axhline(0.0, color="0.6", lw=0.6)
    a.axvspan(8, 20, color="0.92", zorder=0)
    a.set_xlabel("Airspeed [m/s]")
    a.set_ylabel("Aileron effectiveness (elastic / rigid)")
    a = ax[1, 1]
    for key, ls in (("1g_11m_s", "-"), ("2g_15m_s", "--")):
        eta = trim(cfg, *((11.0, 1.0) if key.startswith("1g") else (15.0, 2.0)))["eta"]
        X = cfg.wing.nodal_state(0, eta)
        a.plot(cfg.wing.beams[0].s, 100 * X[:, 0], color=BLUE, ls=ls,
               label="1 g at 11 m/s" if key.startswith("1g") else "2 g pull-up at 15 m/s")
    a.set_xlabel("Distance from the wing root [m]")
    a.set_ylabel("Static deflection [cm]")
    a.legend(fontsize=8)
    fig.suptitle("Flexible-wing glider: structure, clamped-wing stability, aileron effectiveness, static deflection",
                 fontsize=10)
    fig.savefig(OUT / "glider_aeroelastic.png", dpi=150)
    plt.close(fig)
    return out


# ------------------------------------------------------------------ 5. turbulence and C(k)
def spectra_validation(plt, quick: bool = False) -> dict:
    import scipy.signal as ss
    import scipy.special as sp

    V, h = 11.0, 32.0
    d = DrydenTurbulence("light", h=h, V=V, dt=1e-3, seed=11)
    n = 400_000 if quick else 2_000_000
    Y = np.zeros((n, 4))
    for k in range(n):
        o = d.step()
        Y[k] = (o["u"], o["v"], o["w"], o["p"])
    out = {"sigma_target": {"u": d.sigma_u, "v": d.sigma_v, "w": d.sigma_w},
           "sigma_sim": {"u": float(Y[:, 0].std()), "v": float(Y[:, 1].std()), "w": float(Y[:, 2].std())},
           "scale_lengths_m": {"u": d.L_u, "w": d.L_w}, "duration_s": n * 1e-3}
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    f, P = ss.welch(Y[:, 2], fs=1000.0, nperseg=2**16)
    om = 2 * math.pi * f[1:]
    Lw, sw = d.L_w, d.sigma_w
    phi = sw**2 * Lw / (math.pi * V) * (1 + 3 * (Lw * om / V) ** 2) / (1 + (Lw * om / V) ** 2) ** 2  # one-sided per rad/s
    ax[0].loglog(om, P[1:] / (2 * math.pi), color=BLUE, lw=0.8, label="filter output (this work)")
    ax[0].loglog(om, phi, color="k", lw=1.2, label="Dryden, MIL-F-8785C")
    ax[0].set_xlim(0.05, 200)
    ax[0].set_xlabel("Frequency [rad/s]")
    ax[0].set_ylabel("Vertical gust spectrum [(m/s)² s/rad]")
    ax[0].legend(fontsize=8)
    k = np.logspace(-2.5, 0.7, 200)
    H1, H0 = sp.hankel2(1, k), sp.hankel2(0, k)
    C = H1 / (H1 + 1j * H0)
    s = 1j * k
    Cj = 1 - 0.165 * s / (s + 0.0455) - 0.335 * s / (s + 0.3)
    ax[1].semilogx(k, np.abs(C), color="k", lw=1.2, label="Theodorsen C(k), |C|")
    ax[1].semilogx(k, np.abs(Cj), color=BLUE, lw=1.0, ls="--", label="Jones' approximation, |C|")
    ax[1].semilogx(k, np.degrees(np.angle(C)) / 20 + 0.5, color="k", lw=0.8, ls=":", label="phase / 20° + 0.5 (Theodorsen)")
    ax[1].semilogx(k, np.degrees(np.angle(Cj)) / 20 + 0.5, color=BLUE, lw=0.8, ls="-.", label="phase / 20° + 0.5 (Jones)")
    ax[1].set_xlabel("Reduced frequency k = ω b / V")
    ax[1].set_ylabel("Lift deficiency function")
    ax[1].legend(fontsize=7)
    out["jones_max_abs_err_C"] = float(np.abs(C - Cj).max())
    fig.savefig(OUT / "turbulence_and_wagner.png", dpi=150)
    plt.close(fig)
    return out


# ------------------------------------------------------------------ 6. cost
def cost(seconds: float = 2.0) -> dict:
    out = {}
    for label, nm, mode in (("rom6_vlm", 6, "vlm"), ("rom6_strip", 6, "strip"), ("rom10_vlm", 10, "vlm"),
                            ("full_fe_vlm", None, "vlm")):
        cfg = build_glider(n_modes=nm)
        ac = FlexibleAircraft(cfg, aero_mode=mode)
        ac.place([0, 0, 50], v=[11.0, 0, 0])
        ctrl = GliderControls(throttle=0.2)
        for _ in range(200):
            ac.step(ctrl)
        n = int(seconds / ac.dt)
        t0 = time.perf_counter()
        for _ in range(n):
            ac.step(ctrl)
        w = (time.perf_counter() - t0) / n
        out[label] = {"wall_per_step_us": 1e6 * w, "physics_rtf": ac.dt / w, "elastic_dofs": ac.ne,
                      "strips": ac.aero.n}
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true")
    args = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    plt = style()
    res = {}
    for name, fn in (("beam", lambda: beam_validation(plt)), ("rom", lambda: rom_validation(plt, args.quick)),
                     ("goland", lambda: goland_validation(plt, args.quick)),
                     ("glider", lambda: glider_validation(plt, args.quick)),
                     ("spectra", lambda: spectra_validation(plt, args.quick)), ("cost", cost)):
        t0 = time.perf_counter()
        res[name] = fn()
        print(f"[validate_flexible_wing] {name}: {time.perf_counter() - t0:.1f} s", flush=True)
    import os

    res["machine"] = {"cpu_count": os.cpu_count(), "load_average": os.getloadavg()}
    (OUT / "summary.json").write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))
    g = res["goland"]
    print(json.dumps({"goland": {k: (g[k]["flutter_speed"], g[k]["flutter_frequency"]) for k in
                                 ("strip_time_domain_model", "vlm_time_domain_model")},
                      "goland_k_method": g["k_method_exact_theodorsen"], "glider_flutter": res["glider"]["clamped_flutter"],
                      "aileron_reversal": res["glider"]["aileron_reversal_speed"], "cost": res["cost"]}, indent=1,
                     default=float))
    print(f"→ {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
