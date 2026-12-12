#!/usr/bin/env python
"""Flexible car body of the rail-joint study: thin-walled shell FEM of the passenger car body, free-free modal analysis,
modal reduced model (mean axes) and its accuracy against the full FEM.

Model
-----
* Geometry: a box car body (floor, two side walls with window openings, roof, two end walls) of length
  ``2 (ls + overhang)`` (bogie centres at +-ls; 33.5 m with ls = 14.57 m, the length of the drawn car), width 3.0 m, from
  1.0 m (floor) to 3.7 m (roof) above the rail top. Windows 1.0 m long, 2.0 m apart, from 1.98 m to 2.96 m above the rail,
  along the whole car but 1.5 m from the ends. No doors, no bolsters (assumption).
* Element: the package's shell element (``src/shell``, Belytschko-Lin-Tsay quadrilateral, 6 DOF per node) linearised
  about the undeformed state (``src/shell/linear.py``: the explicit engines have no stiffness matrix), structured quads
  of about 0.25 m.
* Equivalent wall (assumption): a real car body is a skin on frames, pillars, carlines, cross members and floor
  stringers. Two equivalent quantities replace it, the same for all walls: the membrane stiffness of a steel sheet of
  thickness ``t_m`` (E 210 GPa, nu 0.3, 7850 kg/m^3), which sets the global bending and shear of the box and is tuned
  so that the first free-free vertical bending frequency is ``f_target`` (10 Hz), and the plate bending stiffness
  ``D_panel`` of a framed panel (5 MN m; it keeps the local panel modes of the 3 m wide floor and roof well above the
  global modes; an unstiffened sheet would give local floor modes near 1 Hz). Both are reproduced exactly by an
  isotropic shell of thickness ``t_b = sqrt(12 (1 - nu^2) D / (E t_m))`` with ``E_eq = E t_m / t_b`` and ``rho_eq =
  rho t_m / t_b`` (so the shell's mass is that of the steel sheet).
* Non-structural mass (equipment, interior, passengers' seats; assumption) on the floor and roof nodes in proportion to
  the node's area, with a longitudinal weight ``1 + c (x^2 / (L/2)^2 - mean)``; the floor share, roof share and ``c`` are
  solved so that the total mass is 48.2 t, the centre of mass is 1.88 m above the rail and the pitch inertia about it is
  4.5e6 kg m^2 (Demir 2016).
* Secondary suspension: two air springs per bogie at x = +-ls, y = +-1.0 m; each acts on the floor nodes within 0.4 m of
  its centre, the force shared equally (the measured displacement is the mean over the same nodes, so load and
  displacement are reciprocal).

Reduced model
-------------
Free-free modes of the full FEM (lumped mass, sparse shift-invert Lanczos); the six rigid modes become the floating
frame (the car body of the multibody model) and a few elastic modes are kept. With a lumped mass matrix the elastic
modes are exactly mass-orthogonal to the rigid modes about the centre of mass, so the elastic coordinates have no
linear or angular momentum: the floating frame is a mean-axis frame and the rigid and elastic inertia decouple to first
order (second-order terms of the deformation in the inertia are neglected; Agrawal and Shabana 1985, Schmidt and Waszak
1988). Gravity loads no elastic mode (it is a rigid-mode load); the elastic modes are excited only by the air spring
forces through the mode shapes at the patches. Modal damping 2 % of critical (assumption).

Run:
    python scripts/mechanics/rail_carbody_fem.py            # tune t_m, modes, ROM, accuracy, mode figure -> results/studies/rail_joint/carbody/
Outputs: ``carbody/rom.npz`` (read by run_rail_joint_vibration.py and rail_joint_video.py), ``carbody/carbody.json``,
``carbody/carbody_modes.png``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.shell import ShellModel, elastic  # noqa: E402
from src.shell import linear as SL  # noqa: E402

OUT = ROOT / "results/studies/rail_joint/carbody"
G_STD = 9.80665

SPEC = dict(
    ls=14.57, overhang=2.18, width=3.0, z_floor=1.0, z_roof=3.7, dx=0.25, ny=12, nz=11,
    win_z=(1.95, 3.0), win_len=1.0, win_pitch=2.0, win_margin=1.5,
    E=2.1e11, nu=0.3, rho=7850.0, D_panel=5.0e6, D_bolster=1.0e8, bolster_half=0.5, f_target=10.0,
    y_spring=1.0, r_patch=0.4,
    m_total=48_200.0, H_c=1.88, Iyy=4.5e6,
    zeta=0.02, H_b=0.498, drill=1e-3,
)


# ----------------------------------------------------------------------------- mesh
def ring(spec):
    """Cross-section points (y, z), closed loop: floor (-w/2 -> w/2), right wall up, roof back, left wall down."""
    w, zf, zr, ny, nz = spec["width"], spec["z_floor"], spec["z_roof"], spec["ny"], spec["nz"]
    ys = np.linspace(-w / 2, w / 2, ny + 1)
    zs = np.linspace(zf, zr, nz + 1)
    pts = [(y, zf) for y in ys[:-1]] + [(w / 2, z) for z in zs[:-1]] + [(y, zr) for y in ys[::-1][:-1]] + \
          [(-w / 2, z) for z in zs[::-1][:-1]]
    return np.array(pts)


def build_mesh(spec):
    """Nodes (N, 3) in rail coordinates (x along the car from its centre, y left, z up from the rail top), quads (E, 4),
    and node / element groups."""
    L = 2 * (spec["ls"] + spec["overhang"])
    nxs = int(round(L / spec["dx"]))
    xs = np.linspace(-L / 2, L / 2, nxs + 1)
    rg = ring(spec)
    nr = len(rg)
    ny, nz = spec["ny"], spec["nz"]
    X = np.concatenate([np.c_[np.full(nr, x), rg] for x in xs])
    i, j = np.meshgrid(np.arange(nxs), np.arange(nr), indexing="ij")
    i, j = i.ravel(), j.ravel()
    Q = np.stack([i * nr + j, (i + 1) * nr + j, (i + 1) * nr + (j + 1) % nr, i * nr + (j + 1) % nr], 1)
    # windows in the side walls
    xc = X[Q][:, :, 0].mean(1)
    yc = X[Q][:, :, 1].mean(1)
    zc = X[Q][:, :, 2].mean(1)
    side = np.abs(np.abs(yc) - spec["width"] / 2) < 1e-9
    k = np.round(xc / spec["win_pitch"])
    in_win = (np.abs(xc - k * spec["win_pitch"]) < spec["win_len"] / 2) & \
             (np.abs(k * spec["win_pitch"]) <= L / 2 - spec["win_margin"] - spec["win_len"] / 2)
    win = side & in_win & (zc > spec["win_z"][0]) & (zc < spec["win_z"][1])
    Q = Q[~win]
    # end walls: (ny + 1) x (nz + 1) grid whose boundary is the ring at the end stations
    ends = []
    for s, sgn in ((0, -1), (nxs, 1)):
        base = s * nr
        grid = np.full((ny + 1, nz + 1), -1)
        for kk in range(ny + 1):
            for ll in range(nz + 1):
                if ll == 0:
                    jj = kk
                elif kk == ny:
                    jj = ny + ll
                elif ll == nz:
                    jj = ny + nz + (ny - kk)
                elif kk == 0:
                    jj = (2 * ny + nz + (nz - ll)) % nr
                else:
                    continue
                grid[kk, ll] = base + jj
        new = []
        for kk in range(1, ny):
            for ll in range(1, nz):
                grid[kk, ll] = len(X) + len(new)
                new.append([xs[s], -spec["width"] / 2 + kk * spec["width"] / ny,
                            spec["z_floor"] + ll * (spec["z_roof"] - spec["z_floor"]) / nz])
        X = np.concatenate([X, np.array(new)])
        a, b = np.meshgrid(np.arange(ny), np.arange(nz), indexing="ij")
        a, b = a.ravel(), b.ravel()
        q = np.stack([grid[a, b], grid[a + 1, b], grid[a + 1, b + 1], grid[a, b + 1]], 1)
        ends.append(q if sgn > 0 else q[:, ::-1])
    n_body = len(Q)
    Q = np.concatenate([Q] + ends).astype(np.int32)
    group = np.array(["body"] * n_body + ["end"] * (len(Q) - n_body), dtype="<U8")
    xq, zq = X[Q][:, :, 0].mean(1), X[Q][:, :, 2].mean(1)
    bolster = (np.abs(zq - spec["z_floor"]) < 1e-9) & (np.abs(np.abs(xq) - spec["ls"]) <= spec["bolster_half"])
    group[bolster] = "bolster"
    used = np.unique(Q)                                    # drop the nodes inside the windows, renumber
    new_id = np.full(len(X), -1)
    new_id[used] = np.arange(len(used))
    X, Q = X[used], new_id[Q].astype(np.int32)
    return dict(x=X, quads=Q, L=L, xs=xs, nr=nr, n_station_nodes=(nxs + 1) * nr, elem_group=group, n_windows=int(win.sum()))


def shell_model(mesh, spec, t_m):
    """Equivalent walls (material 0) and the body bolsters (material 1: floor over the bogie centres, the same membrane
    stiffness and mass, bending stiffness ``D_bolster``)."""
    mats, thick = [], []
    for D in (spec["D_panel"], spec["D_bolster"]):
        t_b = np.sqrt(12 * (1 - spec["nu"] ** 2) * D / (spec["E"] * t_m))
        mats.append(elastic(spec["E"] * t_m / t_b, spec["nu"], spec["rho"] * t_m / t_b, name="equivalent wall"))
        thick.append(t_b)
    ids = (mesh["elem_group"] == "bolster").astype(np.int32)
    return ShellModel.build(mesh["x"], mesh["quads"], np.array(thick)[ids], mats, mat_ids=ids), thick[0]


# ----------------------------------------------------------------------------- mass
def node_groups(mesh, spec):
    x = mesh["x"]
    floor = np.abs(x[:, 2] - spec["z_floor"]) < 1e-9
    roof = np.abs(x[:, 2] - spec["z_roof"]) < 1e-9
    return floor, roof


def tune_mass(mesh, spec, m_struct):
    """Non-structural nodal masses (N,): floor share, roof share and longitudinal weight c so that the total mass, the
    centre-of-mass height and the pitch inertia about it are those of the spec. ``m_struct``: structural translational
    mass per node."""
    x = mesh["x"]
    floor, roof = node_groups(mesh, spec)
    L = mesh["L"]
    m_ns_total = spec["m_total"] - m_struct.sum()
    if m_ns_total <= 0:
        raise ValueError("structure heavier than the car body")

    def shape(sel, c):
        a = np.where(sel, m_struct, 0.0)            # tributary area weight
        wgt = a * (1 + c * ((x[:, 0] / (L / 2)) ** 2 - 1 / 3))
        return wgt / wgt.sum()

    def masses(c):
        sf, sr = shape(floor, c), shape(roof, c)
        # total and centre-of-mass height: two linear equations in the floor and roof masses
        zc = spec["H_c"]
        A = np.array([[1.0, 1.0], [sf @ x[:, 2] - zc, sr @ x[:, 2] - zc]])
        bb = np.array([m_ns_total, -(m_struct @ (x[:, 2] - zc))])
        mf, mr = np.linalg.solve(A, bb)
        return mf * sf + mr * sr, mf, mr

    def iyy(c):
        mn, _, _ = masses(c)
        m = m_struct + mn
        cz = (m @ x[:, 2]) / m.sum()
        cx = (m @ x[:, 0]) / m.sum()
        return float(m @ ((x[:, 0] - cx) ** 2 + (x[:, 2] - cz) ** 2))

    from scipy.optimize import brentq
    lo, hi = -1.4, 3.0
    if (iyy(lo) - spec["Iyy"]) * (iyy(hi) - spec["Iyy"]) > 0:
        raise ValueError(f"pitch inertia out of reach: {iyy(lo):.3e} .. {iyy(hi):.3e}")
    c = brentq(lambda c: iyy(c) - spec["Iyy"], lo, hi, xtol=1e-12)
    mn, mf, mr = masses(c)
    if mf < 0 or mr < 0 or np.any(mn < 0):
        raise ValueError(f"negative non-structural mass: floor {mf:.0f} roof {mr:.0f}")
    return mn, dict(c=float(c), m_floor=float(mf), m_roof=float(mr))


# ----------------------------------------------------------------------------- analysis
def patches(mesh, spec):
    """Floor node sets under the air springs: [bogie][side] -> node indices (bogie 0 at +ls, the front)."""
    x = mesh["x"]
    floor, _ = node_groups(mesh, spec)
    out = []
    for xb in (spec["ls"], -spec["ls"]):
        row = []
        for ys in (spec["y_spring"], -spec["y_spring"]):
            d = np.hypot(x[:, 0] - xb, x[:, 1] - ys)
            row.append(np.flatnonzero(floor & (d <= spec["r_patch"] + 1e-9)))
        out.append(row)
    return out


def attach_matrix(mesh, spec, patch):
    """(2, 6 N): row i = the mean vertical displacement over both air spring patches of bogie i (and, transposed, a unit
    upward force of bogie i shared equally by the patch nodes)."""
    N = len(mesh["x"])
    T = np.zeros((2, 6 * N))
    for i in range(2):
        nodes = np.concatenate(patch[i])
        T[i, 6 * nodes + 2] = 1.0 / len(nodes)
    return T


def mid_matrix(mesh, spec):
    """(1, 6 N): vertical displacement of the floor centre line at mid car (mean of the floor nodes at x = 0 within
    1.0 m of the centre line)."""
    x = mesh["x"]
    floor, _ = node_groups(mesh, spec)
    sel = np.flatnonzero(floor & (np.abs(x[:, 0]) < 1e-6) & (np.abs(x[:, 1]) <= 1.0 + 1e-9))
    if len(sel) == 0:   # odd station count: the two stations next to x = 0
        dx = np.abs(x[:, 0])
        sel = np.flatnonzero(floor & (dx <= dx[floor].min() + 1e-6) & (np.abs(x[:, 1]) <= 1.0 + 1e-9))
    T = np.zeros((1, 6 * len(x)))
    T[0, 6 * sel + 2] = 1.0 / len(sel)
    return T


def analyse(spec, t_m, k=40, verbose=False):
    mesh = build_mesh(spec)
    model, t_b = shell_model(mesh, spec, t_m)
    Ke = SL.element_matrices(model, drill=spec["drill"])
    K = SL.assemble(model, Ke)
    m0 = SL.lumped_mass(model)
    m_struct = m0.reshape(-1, 6)[:, 0]
    m_ns, mass_info = tune_mass(mesh, spec, m_struct)
    M = SL.lumped_mass(model, added=m_ns)
    f, phi = SL.free_modes(K, M, k=k)
    return dict(mesh=mesh, model=model, t_b=t_b, Ke=Ke, K=K, M=M, m_struct=m_struct, m_ns=m_ns, mass_info=mass_info,
                f=f, phi=phi)


def classify(an, spec):
    """Per elastic mode: kind ('vertical bending', 'torsion', 'lateral bending', 'local / breathing'), symmetry in x,
    the share of the kinetic energy in the section-mean vertical motion, the generalised forces of the in-phase (bounce)
    and anti-phase (pitch) air spring loads."""
    mesh, M, phi, f = an["mesh"], an["M"], an["phi"], an["f"]
    x = mesh["x"]
    N = len(x)
    st = np.searchsorted(mesh["xs"], x[:, 0] - 1e-9)             # station of every node
    patch = patches(mesh, spec)
    T = attach_matrix(mesh, spec, patch)
    out = []
    for kx in range(6, phi.shape[1]):
        p = phi[:, kx].reshape(N, 6)
        mt = M.reshape(N, 6)[:, 0]
        ke = mt[:, None] * p[:, :3] ** 2
        share = ke.sum(0) / ke.sum()
        # section-mean motion (beam-like): mass-weighted mean of uz and uy per station
        nst = len(mesh["xs"])
        msum = np.bincount(st, weights=mt, minlength=nst)
        wz = np.bincount(st, weights=mt * p[:, 2], minlength=nst) / np.maximum(msum, 1e-30)
        wy = np.bincount(st, weights=mt * p[:, 1], minlength=nst) / np.maximum(msum, 1e-30)
        beam_z = float(np.sum(msum * wz**2) / ke.sum())
        beam_y = float(np.sum(msum * wy**2) / ke.sum())
        # rotation of the section about x (torsion): mass-weighted mean of (y uz - z uy) / r^2
        zc = spec["H_c"]
        r2 = x[:, 1] ** 2 + (x[:, 2] - zc) ** 2
        rot = np.bincount(st, weights=mt * (x[:, 1] * p[:, 2] - (x[:, 2] - zc) * p[:, 1]), minlength=nst)
        Ir = np.bincount(st, weights=mt * r2, minlength=nst)
        tors = float(np.sum(rot**2 / np.maximum(Ir, 1e-30)) / ke.sum())
        g = T @ phi[:, kx]
        # symmetry in x of the vertical section motion
        sym = float(np.sign(wz @ wz[::-1])) if beam_z > 0.05 else 0.0
        if beam_z > 0.5:
            kind = "vertical bending"
        elif beam_y > 0.5:
            kind = "lateral bending"
        elif tors > 0.5:
            kind = "torsion"
        else:
            kind = "local / breathing"
        out.append(dict(index=kx, f=float(f[kx]), kind=kind, share_xyz=share.round(3).tolist(), beam_z=beam_z, beam_y=beam_y,
                        torsion=tors, sym_x=sym, g_inphase=float(g[0] + g[1]), g_antiphase=float(g[0] - g[1])))
    return out


def tune_thickness(spec, lo=4e-3, hi=9e-3):
    """t_m giving the first vertical bending frequency ``f_target``."""
    from scipy.optimize import brentq

    cache = {}

    def f1(t):
        an = analyse(spec, t, k=24)
        cl = classify(an, spec)
        vb = [c for c in cl if c["kind"] == "vertical bending"]
        cache[t] = (an, cl)
        print(f"  t_m {1e3 * t:.4f} mm: t_b {1e3 * an['t_b']:.1f} mm, first vertical bending {vb[0]['f']:.4f} Hz, "
              f"modes {[round(c['f'], 2) for c in cl[:8]]}", flush=True)
        return vb[0]["f"] - spec["f_target"]

    t = brentq(f1, lo, hi, xtol=1e-7, rtol=1e-6)
    return t


def unit_loads(mesh, spec):
    """(6 N, 2) air spring loads: in phase (both bogies, 1 N each, upward on the body) and anti phase (front up, rear down)."""
    patch = patches(mesh, spec)
    F = np.zeros((6 * len(mesh["x"]), 2))
    for i, sgn in ((0, 1.0), (1, -1.0)):
        nodes = np.concatenate(patch[i])
        F[6 * nodes + 2, 0] += 1.0 / len(nodes)
        F[6 * nodes + 2, 1] += sgn / len(nodes)
    return F


def augment(an, spec, keep):
    """ROM basis: the kept free-free modes plus two static correction vectors (the inertia-relief static deflections
    under the in-phase and anti-phase unit air spring loads, which hold the flexibility of all the truncated modes at the
    attachments; modal truncation augmentation, Dickens, Nakagawa and Wittbrodt 1997), made mass and stiffness orthogonal
    by a Rayleigh-Ritz solve on the subspace (the exact modes stay exact). Returns the basis (6 N, m), its frequencies [Hz]
    and a label per vector."""
    import scipy.linalg as sl

    mesh, K, M, phi, f = an["mesh"], an["K"], an["M"], an["phi"], an["f"]
    Phi_r = SL.rigid_modes(mesh["x"], np.array([0.0, 0.0, spec["H_c"]]))
    Fu = unit_loads(mesh, spec)
    R = np.stack([SL.inertia_relief_static(K, M, Fu[:, j], Phi_r) for j in range(2)], 1)
    V = np.c_[phi[:, keep], R]
    lam, Psi = sl.eigh(V.T @ (K @ V), V.T @ (M[:, None] * V))
    B = V @ Psi
    B /= np.sqrt(np.einsum("ik,i,ik->k", B, M, B))[None, :]
    fr = np.sqrt(lam) / (2 * np.pi)
    labels = []
    for kx in range(B.shape[1]):
        near = [k for k in keep if abs(f[k] - fr[kx]) < 1e-6 * f[k]]
        labels.append(f"mode {near[0]}" if near else "static correction")
    return B, fr, labels


def rom_accuracy(an, spec, Pk, fk):
    """Full FEM against the ROM (rigid + the basis ``Pk`` with frequencies ``fk``) for (a) the static deflection under
    weight and the two air spring loads (inertia relief), (b) the steady harmonic response to in-phase and anti-phase air
    spring forces."""
    mesh, K, M, phi, f = an["mesh"], an["K"], an["M"], an["phi"], an["f"]
    x = mesh["x"]
    N = len(x)
    c = np.array([0.0, 0.0, spec["H_c"]])
    Phi_r = SL.rigid_modes(x, c)
    patch = patches(mesh, spec)
    T = attach_matrix(mesh, spec, patch)
    Tm = mid_matrix(mesh, spec)
    W = spec["m_total"] * G_STD
    F = np.zeros(6 * N)
    for i in range(2):
        nodes = np.concatenate(patch[i])
        F[6 * nodes + 2] += W / 2 / len(nodes)
    F[2::6] -= M[2::6] * G_STD                                   # gravity
    t0 = time.time()
    u = SL.inertia_relief_static(K, M, F, Phi_r)
    t_full = time.time() - t0
    wk = (2 * np.pi * np.asarray(fk)) ** 2
    eta0 = (Pk.T @ F) / wk
    u_rom = Pk @ eta0
    all_el = np.arange(6, phi.shape[1])
    u_all = phi[:, all_el] @ ((phi[:, all_el].T @ F) / (2 * np.pi * f[all_el]) ** 2)

    def q(v):
        a = T @ v
        m = (Tm @ v)[0]
        return dict(att_front=float(a[0]), att_rear=float(a[1]), mid=float(m), sag_mid_vs_supports=float(m - a.mean()))

    stat = dict(full=q(u), rom=q(u_rom), rom_all_computed_modes=q(u_all), n_modes_computed=len(all_el),
                full_max_abs_uz=float(np.abs(u[2::6]).max()))
    stat["rel_err"] = {kk: stat["rom"][kk] / stat["full"][kk] - 1 for kk in stat["full"]}
    # gravity has no elastic modal load (mean axes): check
    Fg = np.zeros(6 * N)
    Fg[2::6] = -M[2::6] * G_STD
    stat["gravity_modal_load_rel"] = float(np.abs(Pk.T @ Fg).max() / np.abs(Pk.T @ F).max())
    # harmonic response, elastic part at the patches and mid car
    from scipy.sparse.linalg import spsolve
    import scipy.sparse as sp
    harm = []
    Mr = Phi_r.T @ (M[:, None] * Phi_r)
    for fh in (0.93, 2.0, 5.0, 8.0, 12.0, 15.0):
        w2 = (2 * np.pi * fh) ** 2
        A = (K - w2 * sp.diags(M)).tocsc()
        for name, amp in (("in-phase", (1.0, 1.0)), ("anti-phase", (1.0, -1.0))):
            Fh = np.zeros(6 * N)
            for i in range(2):
                nodes = np.concatenate(patch[i])
                Fh[6 * nodes + 2] += amp[i] / len(nodes)
            uf = spsolve(A, Fh)
            ur = Phi_r @ np.linalg.solve(Mr, Phi_r.T @ Fh) / (-w2)      # rigid response
            ue = uf - ur
            ue_rom = Pk @ ((Pk.T @ Fh) / (wk - w2))
            a_f, a_r = T @ ue, T @ ue_rom
            m_f, m_r = (Tm @ ue)[0], (Tm @ ue_rom)[0]
            harm.append(dict(f_hz=fh, load=name, att_full=a_f.tolist(), att_rom=a_r.tolist(), mid_full=float(m_f), mid_rom=float(m_r),
                             rel_err_att=float(np.abs(a_r - a_f).max() / np.abs(a_f).max()),
                             rel_err_mid=float(abs(m_r - m_f) / max(abs(m_f), np.abs(a_f).max()))))
    return dict(static=stat, harmonic=harm, t_full_static_s=t_full, F=F), eta0


def project_oblique(X, az=-70.0, el=14.0):
    """Orthographic view: 2D screen coordinates and depth (larger = farther) of points X (.., 3)."""
    a, e = np.radians(az), np.radians(el)
    d = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])      # towards the viewer
    right = np.cross([0.0, 0.0, 1.0], d)
    right /= np.linalg.norm(right)
    up = np.cross(d, right)
    return np.stack([X @ right, X @ up], -1), -(X @ d)


def mode_figure(an, spec, info, keep, path):
    """Mode shapes drawn by hand (orthographic projection, faces sorted far to near, mesh lines in one dark colour)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    mesh, phi, f = an["mesh"], an["phi"], an["f"]
    x = mesh["x"] - np.array([0.0, 0.0, spec["H_c"]])
    N = len(x)
    n = len(keep)
    fig, axs = plt.subplots(n, 1, figsize=(10.5, 2.15 * n + 0.4))
    for a, kx in enumerate(keep):
        ax = axs[a]
        u = phi[:, kx].reshape(N, 6)[:, :3]
        sc = 0.9 / np.abs(u[:, 2]).max()
        X = x + sc * u
        e = np.linalg.norm(u, axis=1)
        val = e[mesh["quads"]].mean(1) / e.max()
        cols = np.stack([np.ones_like(val), 1 - val, 1 - val], 1)
        P, depth = project_oblique(X)
        Q = mesh["quads"]
        order = np.argsort(-depth[Q].mean(1))
        # simple shading: faces turned away from the light a little darker
        n_f = np.cross(X[Q[:, 2]] - X[Q[:, 0]], X[Q[:, 3]] - X[Q[:, 1]])
        n_f /= np.linalg.norm(n_f, axis=1, keepdims=True)
        shade = 0.82 + 0.18 * np.abs(n_f @ np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8]))
        pc = PolyCollection(P[Q[order]], facecolors=np.clip(cols[order] * shade[order, None], 0, 1),
                            edgecolors=(0.13, 0.13, 0.13), linewidths=0.12)
        ax.add_collection(pc)
        ax.set_aspect("equal")
        ax.autoscale_view()
        ax.set_axis_off()
        c = [m for m in info if m["index"] == kx][0]
        ax.set_title(f"({chr(97 + a)}) {c['kind']}, {f[kx]:.2f} Hz", loc="left", fontsize=10, weight="bold")
    fig.text(0.5, 0.01, "Free-free modes of the car body FEM kept in the reduced model (shapes scaled for display; "
             "faces: displacement magnitude, white 0, red at the largest)", ha="center", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=200)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t-m", type=float, default=None, help="skip the tuning: membrane thickness [m]")
    ap.add_argument("--ls", type=float, default=SPEC["ls"], help="half distance between the bogie centres [m]")
    ap.add_argument("--keep", type=str, default="auto", help="kept elastic modes (indices) or 'auto'")
    ap.add_argument("--no-correction", dest="correction", action="store_false",
                    help="ROM of the kept modes alone (no static correction vectors)")
    args = ap.parse_args()
    spec = dict(SPEC, ls=args.ls)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    t_m = args.t_m if args.t_m is not None else tune_thickness(spec)
    an = analyse(spec, t_m, k=60)
    info = classify(an, spec)
    mesh, model, M, phi, f = an["mesh"], an["model"], an["M"], an["phi"], an["f"]
    x = mesh["x"]
    N = len(x)
    # rigid properties about the centre of mass (mean axes)
    m_tr = M.reshape(N, 6)[:, 0]
    mtot = float(m_tr.sum())
    com = (m_tr @ x) / mtot
    Phi_r = SL.rigid_modes(x, com)
    Mr = Phi_r.T @ (M[:, None] * Phi_r)
    # elastic modes vs rigid modes: mass orthogonality (mean axes)
    orth = float(np.abs(Phi_r.T @ (M[:, None] * phi[:, 6:])).max() / np.sqrt(np.diag(Mr)).max())
    print(f"t_m {1e3 * t_m:.4f} mm  t_b {1e3 * an['t_b']:.2f} mm  mass {mtot:.1f} kg  COM {com}  Iyy {Mr[4, 4]:.4e}")
    for c in info[:24]:
        print(f"  mode {c['index']:2d} {c['f']:7.3f} Hz  {c['kind']:18s} beam_z {c['beam_z']:.2f} beam_y {c['beam_y']:.2f} "
              f"tors {c['torsion']:.2f} sym {c['sym_x']:+.0f}  g_in {c['g_inphase']:+.3e} g_anti {c['g_antiphase']:+.3e}")
    # mode choice: the static contribution of each mode to the attachment displacement under bounce-like (in-phase)
    # and pitch-like (anti-phase) air spring loads; keep the modes with more than 1 % of the largest
    w2 = (2 * np.pi * f) ** 2
    contrib = {c["index"]: max(c["g_inphase"] ** 2, c["g_antiphase"] ** 2) / w2[c["index"]] for c in info}
    cmax = max(contrib.values())
    if args.keep == "auto":
        keep = [k for k in sorted(contrib) if contrib[k] > 0.01 * cmax and f[k] < 40.0]
    else:
        keep = [int(s) for s in args.keep.split(",")]
    print("kept modes", keep, [round(f[k], 3) for k in keep])
    acc_modes, _ = rom_accuracy(an, spec, phi[:, keep], f[keep])
    Pk, fk, labels = augment(an, spec, keep) if args.correction else (phi[:, keep], f[keep], [f"mode {k}" for k in keep])
    print("ROM basis", labels, np.round(fk, 3))
    acc, eta0 = rom_accuracy(an, spec, Pk, fk)
    for name, a in (("modes only", acc_modes), ("ROM", acc)):
        print(name, json.dumps(a["static"]["rel_err"], default=float))
        for h in a["harmonic"]:
            print(f"  {h['f_hz']:5.2f} Hz {h['load']:10s} att err {h['rel_err_att']:.3e}  mid err {h['rel_err_mid']:.3e}")
    patch = patches(mesh, spec)
    T = attach_matrix(mesh, spec, patch)
    Tm = mid_matrix(mesh, spec)
    nm = Pk.shape[1]
    Xb = x - com                                       # body frame: origin at the centre of mass, axes of the rail frame
    shapes = Pk.reshape(N, 6, nm)[:, :3, :].transpose(2, 0, 1)      # (nm, N, 3)
    np.savez_compressed(
        OUT / "rom.npz", x_body=Xb, quads=mesh["quads"], f_hz=fk, zeta=np.full(nm, spec["zeta"]),
        labels=np.array(labels),
        phi_att=T @ Pk, phi_mid=(Tm @ Pk)[0], eta0=eta0, shapes=shapes.astype(np.float64),
        com_rail=com, mass=mtot, inertia=Mr[3:, 3:], patch_nodes=np.concatenate([np.concatenate(p) for p in patch]),
        spec_json=np.frombuffer(json.dumps(spec).encode(), np.uint8))
    rep = dict(
        spec=spec, t_m=t_m, t_b=an["t_b"], E_eq=spec["E"] * t_m / an["t_b"], rho_eq=spec["rho"] * t_m / an["t_b"],
        mesh=dict(nodes=N, elements=len(mesh["quads"]), dofs=6 * N, length=mesh["L"], window_elements_removed=mesh["n_windows"],
                  element="package shell (Belytschko-Lin-Tsay quad, src/shell) linearised, src/shell/linear.py",
                  element_asymmetry=SL.asymmetry(an["Ke"])),
        mass=dict(total=mtot, structural=float(an["m_struct"].sum()), non_structural=float(an["m_ns"].sum()), **an["mass_info"],
                  com_rail=com.tolist(), inertia_about_com=Mr[3:, 3:].tolist(), Iyy=float(Mr[4, 4]), Ixx=float(Mr[3, 3]),
                  Izz=float(Mr[5, 5]), Ixz=float(Mr[3, 5]), demir=dict(m=48200.0, Ixx=8.167e5, Iyy=4.5e6, Izz=4.5e6)),
        rigid_elastic_mass_orthogonality=orth, modes=info[:30], kept=keep, kept_f_hz=f[keep].tolist(),
        kept_kind=[[c["kind"] for c in info if c["index"] == k][0] for k in keep],
        rom_basis=dict(labels=labels, f_hz=np.asarray(fk).tolist(), static_correction=bool(args.correction)),
        accuracy_modes_only={k: v for k, v in acc_modes.items() if k != "F"},
        static_contribution_rel={str(k): contrib[k] / cmax for k in sorted(contrib) if contrib[k] > 1e-4 * cmax},
        phi_att=(T @ Pk).tolist(), phi_mid=(Tm @ Pk)[0].tolist(), eta0=eta0.tolist(),
        patch_nodes=[[len(p) for p in row] for row in patch], accuracy={k: v for k, v in acc.items() if k != "F"},
        wall_s=time.time() - t0)
    (OUT / "carbody.json").write_text(json.dumps(rep, indent=1, default=float))
    mode_figure(an, spec, info, keep, OUT / "carbody_modes.png")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
