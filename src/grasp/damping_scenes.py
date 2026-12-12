"""Small test scenes for the damping of :class:`~src.grasp.fem_dynamic.DynamicFEMObject`.

Coarse meshes (a few hundred to a few thousand DOFs) and short runs, used by
``scripts/mechanics/verify_damping.py`` and ``tests/test_damping.py`` to check the damping model of the dynamic
FEM object (Rayleigh ``alpha``, legacy rigid-face restitution inputs, the tangential dashpot ``tau_T`` on the stick spring, air drag ``C_d``, impact substeps):

* :func:`run_drop`   ball reaching the support: measured rebound and invariance to legacy face settings;
* :func:`run_sway`   object held between two rigid pads, kicked: decay time of the sway;
* :func:`run_drag`   free fall with air drag: terminal velocity against ``sqrt(2 m g / (rho C_d A))``;
* :func:`run_flight` free flight with spin, no contact or drag: energy lost by the integrator.

The damping parameters are passed only when the installed code knows them (:func:`supports`), so the
scenes also run on a code base without them (then they measure the old behaviour).
"""

from __future__ import annotations

import dataclasses
import inspect
import time

import numpy as np

from ..fem.material import LinearElasticMaterial
from ..nonlinear.hyperelastic import RUBBER, SILICONE
from .fem_dynamic import DynamicFEMObject
from .fem_object import G, FEMObject
from .panda_pads import RigidFace, plane_face

COARSE_SPHERE = {"radius": 0.012, "n_diam": 4}           # 2187 DOFs, element size 5.2 mm
COARSE_BOX = {"size": [0.030, 0.024, 0.020], "n": [4, 3, 3]}  # 1323 DOFs

MATERIALS = {  # name: (model, material)
    "rubber-linear": ("linear", LinearElasticMaterial(1.0e6, 0.45, 1100.0, "rubber")),
    "stiff-linear": ("linear", LinearElasticMaterial(1.0e8, 0.45, 1100.0, "stiff")),  # contact layer softer than the body
    "rubber": ("nonlinear", RUBBER),
    "silicone": ("nonlinear", SILICONE),
}


# ------------------------------------------------------------------ parameters of the installed code
def _init_params() -> set:
    names = set()
    for cls in (DynamicFEMObject, FEMObject):
        names |= set(inspect.signature(cls.__init__).parameters)
    return names


def supports(name: str) -> bool:
    """True if the installed code knows the damping parameter ``name`` ('restitution',
    'tangential_damping_time', 'drag_coefficient', 'drag_area', 'air_density')."""
    if name == "restitution":
        return "restitution" in {f.name for f in dataclasses.fields(RigidFace)}
    if name in _init_params():
        return True
    from ..nonlinear import face_contact

    return name == "tangential_damping_time" and "tangential_damping_time" in inspect.getsource(face_contact)


def support_face(z: float = 0.0, mu: float = 0.5, restitution: float | None = None) -> RigidFace:
    """Infinite table at height ``z`` (inward normal up), with the restitution when the code has one."""
    f = plane_face([0.0, 0.0, z], [0.0, 0.0, 1.0], mu=mu, name="table")
    return with_restitution(f, restitution)


def with_restitution(face: RigidFace, e: float | None) -> RigidFace:
    if e is None or not supports("restitution"):
        return face
    return dataclasses.replace(face, restitution=float(e))


def make_object(shape: str, material: str, *, mesh: dict | None = None, dt: float = 0.01, alpha: float = 0.0,
                tau_T: float | None = None, drag_coefficient: float | None = None, drag_area: float | None = None,
                support: RigidFace | None = None, pads: list | None = None, rom=None, n_fixed: int = 4,
                position_xy=(0.0, 0.0), **kw):
    """Coarse :class:`DynamicFEMObject` placed (rest state under gravity) on ``support``; returns it.
    ``material`` is a key of :data:`MATERIALS`; damping parameters the code does not know are skipped."""
    model, mat = MATERIALS[material]
    mesh = mesh or (COARSE_SPHERE if shape == "sphere" else COARSE_BOX)
    params = _init_params()
    opts = dict(kw)
    for k, v in (("tangential_damping_time", tau_T), ("drag_coefficient", drag_coefficient), ("drag_area", drag_area)):
        if v is not None and k in params:
            opts[k] = v
    if rom is not None:
        opts["rom"], opts["n_fixed"] = rom, n_fixed
    obj = DynamicFEMObject(shape, mat, model=model, mesh=mesh, dt=dt, alpha=alpha, **opts)
    for k, v in (("drag_coefficient", drag_coefficient), ("drag_area", drag_area)):
        if v is not None and k not in params:  # attribute of a code without the constructor option
            setattr(obj, k, v)
    sup = support if support is not None else support_face()
    obj.place(sup, list(pads or []), position_xy, np.eye(3))
    if tau_T is not None:
        obj.contact.tangential_damping_time = float(tau_T)
    return obj


# ------------------------------------------------------------------ state and kinematics
def nodal_masses(obj) -> np.ndarray:
    return obj.m3[0::3]


def nodal_velocity(obj) -> np.ndarray:
    """(N, 3) in the world (the floating frame of the dynamic models turned back)."""
    if hasattr(obj, "world_velocity"):
        return obj.world_velocity()
    v = obj.B @ obj.vr if obj.reduced else obj.v
    return np.asarray(v).reshape(-1, 3)


def positions(obj) -> np.ndarray:
    if hasattr(obj, "world_positions"):
        return obj.world_positions()
    return obj.X + obj.displacement().reshape(-1, 3)


def gravity_weight(obj) -> float:
    """Total gravity force on the object [N] (from the consistent nodal volumes; the lumped mass of the
    dynamic model uses straight-sided element volumes, so ``W / M`` differs from g on curved meshes)."""
    F = np.asarray(obj.f_g).reshape(-1, 3).sum(axis=0)
    if getattr(obj, "floating", False):  # f_g is in the body coordinates
        F = obj.frame_Q @ F
    return float(-F[2])


def g_eff(obj) -> float:
    """Acceleration of the free object under gravity in the dynamic model, ``W / M_lumped``."""
    return gravity_weight(obj) / float(nodal_masses(obj).sum())


def set_rigid_state(obj, d, v, omega=None) -> None:
    """Undeformed object translated by ``d`` from its reference placement, moving with velocity ``v``
    and angular velocity ``omega`` about its centroid; the contact history restarts there."""
    d, v = np.asarray(d, float), np.asarray(v, float)
    if getattr(obj, "floating", False):  # back to the world frame: the state below is given in the world
        Q, p = obj.frame_Q, obj.frame_p
        world = lambda f: f.moved(p + Q @ (np.asarray(f.center, float) - obj.Xc), Q @ np.asarray(f.R, float))
        obj.contact.faces = [world(f) for f in obj.contact.faces]
        obj.contact.targets = [world(f) for f in obj.contact.targets]
        obj.frame_Q, obj.frame_p = np.eye(3), obj.Xc.copy()
        obj._set_gravity()
    r = obj.X - obj.Xc
    vel = np.broadcast_to(v, r.shape).copy()
    if omega is not None:
        vel += np.cross(np.asarray(omega, float), r)
    u = np.broadcast_to(d, r.shape).reshape(-1)
    if obj.reduced:
        B, M = obj.B, obj.m3
        obj.z = np.linalg.solve(obj.Mr, B.T @ (M * u))
        obj.vr = np.linalg.solve(obj.Mr, B.T @ (M * vel.reshape(-1)))
    else:
        obj.z = u.copy()
        obj.v = vel.reshape(-1)
    c = obj.contact
    c.set_targets(list(c.faces))
    try:
        c.commit(obj._local_u(obj.z), 1.0, h=None)
    except TypeError:  # code without the h argument
        c.commit(obj._local_u(obj.z), 1.0)
    obj._finish_step({"solved": True, "iterations": 0, "cuts": 0, "wall_s": 0.0})


def recenter(obj) -> None:
    """Translate the object (state and committed contact history) back by its mean displacement, keeping
    its velocity and deformation: long free falls otherwise reach displacements of tens of metres, where
    the round-off of the internal force exceeds the Newton tolerance."""
    m = nodal_masses(obj)
    d = (m[:, None] * obj.displacement().reshape(-1, 3)).sum(0) / m.sum()
    if obj.reduced:
        obj.z = obj.z.copy()
        obj.z[:3] -= d
    else:
        obj.z = (obj.z.reshape(-1, 3) - d).reshape(-1)
    c = obj.contact
    c.set_targets(list(c.faces))
    c.commit(obj._local_u(obj.z), 1.0, h=None)


def kinematics(obj) -> dict:
    """Mass, centroid, mean velocity, angular momentum and velocity, kinetic energies (total, of the
    translation, of the rigid rotation) of the current state."""
    m = nodal_masses(obj)
    x, v = positions(obj), nodal_velocity(obj)
    M = float(m.sum())
    xc = (m[:, None] * x).sum(0) / M
    vc = (m[:, None] * v).sum(0) / M
    r, w = x - xc, v - vc
    L = (m[:, None] * np.cross(r, w)).sum(0)
    J = np.eye(3) * float((m * (r * r).sum(1)).sum()) - np.einsum("n,ni,nj->ij", m, r, r)
    om = np.linalg.solve(J, L)
    ke = 0.5 * float((m * (v * v).sum(1)).sum())
    ke_t = 0.5 * M * float(vc @ vc)
    ke_r = 0.5 * float(L @ om)
    return {"M": M, "xc": xc, "vc": vc, "L": L, "omega": om, "ke": ke, "ke_trans": ke_t, "ke_rot": ke_r}


def _step(obj, pads, support, rec: dict) -> None:
    n0 = obj.dyn_stats["newton"]
    s0 = obj.dyn_stats["substeps"]
    t0 = time.perf_counter()
    obj.step(pads, support)
    rec["wall"].append(time.perf_counter() - t0)
    rec["newton"].append(obj.dyn_stats["newton"] - n0)
    rec["substeps"].append(obj.dyn_stats["substeps"] - s0)


def _new_record(*keys) -> dict:
    return {k: [] for k in ("t", "wall", "newton", "substeps") + keys}


def _stats(rec: dict) -> dict:
    n = np.asarray(rec["newton"], float)
    s = np.asarray(rec["substeps"], float)
    w = np.asarray(rec["wall"], float)
    return {"steps": int(n.size), "newton_mean": float(n.mean()) if n.size else 0.0,
            "newton_max": int(n.max()) if n.size else 0, "substeps_mean": float(s.mean()) if s.size else 0.0,
            "substeps_max": int(s.max()) if s.size else 0, "wall_mean_ms": 1e3 * float(w.mean()) if w.size else 0.0,
            "newton_per_substep_mean": float(n.sum() / max(s.sum(), 1.0)),
            "newton_per_substep_max": float((n / np.maximum(s, 1.0)).max()) if n.size else 0.0}


# ------------------------------------------------------------------ a. ball drop
def run_drop(material: str = "rubber-linear", e: float = 0.5, v_imp: float = 0.5, dt: float = 0.01, *,
             gravity: bool = True, alpha: float = 0.0, mesh: dict | None = None, gap: float = 1e-3, mu: float = 0.5,
             t_max: float | None = None, rom=None, obj_kw: dict | None = None) -> dict:
    """Sphere reaching the support at ``v_imp``; measured effective restitution ``e_eff``.

    ``gravity=False`` (the restitution of the contact): no gravity, the ball starts ``gap`` above the
    support moving at ``-v_imp``; ``e_eff = v_out / v_imp`` with ``v_out`` the mean velocity after the
    separation (constant in free flight, free of the internal vibration).

    ``gravity=True`` (a bounce): ``e_eff = sqrt(h_rebound / h_drop)``, ``h_drop = v_imp^2 / 2g``, the
    rebound height from the first state after separation (``h = z - z_touch + v_z^2 / 2g``,
    ``z_touch`` the centroid height at which the undeformed ball touches). Backward Euler shifts the
    position of a free flight by about ``v h / 2`` per step, so this is biased at large control steps."""
    kw = dict(obj_kw or {})
    if not gravity:
        kw["gravity"] = (0.0, 0.0, 0.0)
    sup = support_face(0.0, mu, e)
    obj = make_object("sphere", material, mesh=mesh, dt=dt, alpha=alpha, support=sup, rom=rom, **kw)
    n = sup.normal
    g0 = float(((obj.contact.Xq - sup.center) @ n).min())  # lowest quadrature point in the reference placement
    z_touch = float(obj.Xc[2] - g0)
    ga = g_eff(obj) if gravity else 0.0
    v0 = np.sqrt(max(v_imp**2 - 2.0 * ga * gap, 0.0))
    set_rigid_state(obj, (gap - g0) * n, -v0 * n)
    h_drop = v_imp**2 / (2.0 * ga) if gravity else np.inf
    t_max = t_max if t_max is not None else (0.05 + 2.2 * v_imp / G if gravity else 0.05 + 2.0 * gap / v_imp)
    rec = _new_record("z", "vz", "F")
    t, touched, sep, out = 0.0, False, None, {}
    v_in = None if gravity else v_imp
    after = 0
    while t < t_max:
        k_prev = kinematics(obj)
        _step(obj, [], sup, rec)
        t += obj.dt
        k = kinematics(obj)
        F = float(obj.state.forces["table"].normal)
        rec["t"].append(t)
        rec["z"].append(float(k["xc"][2]))
        rec["vz"].append(float(k["vc"][2]))
        rec["F"].append(F)
        # contact can start and end within one control step (impact substeps): a reversal of the mean
        # velocity also counts
        if not touched and (F > 0.0 or (k_prev["vc"][2] < 0.0 and k["vc"][2] > 0.0)):
            touched = True
            if gravity:
                zp, vp = float(k_prev["xc"][2]), float(k_prev["vc"][2])
                v_in = float(np.sqrt(vp**2 + 2.0 * ga * max(zp - z_touch, 0.0)))  # ballistic to the touch height
        if touched and sep is None and F <= 0.0 and k["vc"][2] > 0.0:
            sep = t
            z, vz = float(k["xc"][2]), float(k["vc"][2])
            if gravity:
                h_reb = z - z_touch + vz**2 / (2.0 * ga)
                out = {"t_sep": sep, "h_rebound": h_reb, "v_out": float(np.sqrt(max(2.0 * ga * h_reb, 0.0)))}
            else:
                out = {"t_sep": sep}
        if sep is not None:
            if gravity and k["vc"][2] <= 0.0:
                break
            if not gravity:
                after += 1
                out["v_out"] = float(k["vc"][2])
                if after >= 3:
                    break
    res = {"material": material, "model": obj.name, "n_dof": obj.n_dof, "e": e, "v_imp": v_imp, "dt": dt,
           "gravity": gravity, "alpha": alpha, "g_eff": ga, "h_drop": h_drop, "v_in": v_in, "touched": touched,
           "bounced": sep is not None, "support_factor": obj.support_factor, "E": obj.E,
           "contact_steps": int(sum(1 for f in rec["F"] if f > 0.0)), **_stats(rec), **out}
    if sep is not None and gravity:
        res["height_ratio"] = res["h_rebound"] / h_drop
        res["e_eff"] = float(np.sqrt(max(res["height_ratio"], 0.0)))
    elif sep is not None:
        res["e_eff"] = res["v_out"] / v_imp
    else:
        res["height_ratio"] = res["e_eff"] = 0.0
    res["record"] = rec
    return res


# ------------------------------------------------------------------ b. held object sway
def _rotation_angle_y(obj) -> float:
    R = obj.state.R
    return float(np.arctan2(R[0, 2], R[2, 2]))


def run_sway(material: str = "rubber-linear", *, alpha: float = 0.0, e: float | None = 0.5, tau_T: float | None = 0.0,
             kick: str = "vertical", kick_size: float | None = None, dt: float = 0.01, squeeze: float | None = None,
             mu: float = 0.5, t_kick: float = 0.3, t_after: float = 1.0, shape: str = "box", mesh: dict | None = None,
             grip_offset: float = 0.0, pad_half=(0.0089, 0.0089), obj_kw: dict | None = None) -> dict:
    """Object (default the 30 x 24 x 20 mm box; or the 12 mm sphere) held between two rigid pads (normal
    along y, the Panda pad face size) at ``grip_offset`` above its centroid, after the support is lowered
    away, then kicked: ``kick='vertical'`` (all nodes ``v_z += kick_size`` m/s, default 0.05) or
    ``'rotational'`` (spin about the jaw axis y, ``kick_size`` rad/s, default 2). Measured: the response
    ``x(t)`` (centroid height or rotation angle about y) after the kick, its largest deviation ``A0``
    from the final value, and the times after which it stays within ``A0 / e`` (``t_decay_e``) and
    ``0.1 A0`` (``t_decay_10``); Newton iterations per step."""
    from .fem_object import MESH_TO_GRASP
    from ..nonlinear.mesher import make_object_mesh

    model, mat = MATERIALS[material]
    sq = squeeze if squeeze is not None else (0.1e-3 if mat.youngs_modulus >= 0.5e6 else 0.4e-3)
    mesh = mesh or (COARSE_SPHERE if shape == "sphere" else COARSE_BOX)
    Xg = make_object_mesh(shape, **mesh).nodes @ MESH_TO_GRASP[shape].T
    Xg = Xg - 0.5 * (Xg.max(0) + Xg.min(0))
    near = np.abs(Xg[:, 2] - grip_offset) <= pad_half[1]  # half width of the object over the pad height
    hy = float(np.abs(Xg[near, 1]).max())
    z_c = float(-Xg[:, 2].min()) + grip_offset
    sup = support_face(0.0, mu, e)

    def pads_at(y: float) -> list:
        L = plane_face([0.0, y, z_c], [0.0, -1.0, 0.0], mu=mu, name="left", half=pad_half, band=1e-3,
                       e1=[1.0, 0.0, 0.0])
        R = plane_face([0.0, -y, z_c], [0.0, 1.0, 0.0], mu=mu, name="right", half=pad_half, band=1e-3,
                       e1=[1.0, 0.0, 0.0])
        return [with_restitution(L, e), with_restitution(R, e)]

    obj = make_object(shape, material, mesh=mesh, dt=dt, alpha=alpha, tau_T=tau_T, support=sup,
                      pads=pads_at(hy + 0.5e-3), **(obj_kw or {}))
    # squeeze measured from the contact quadrature points (on a coarse curved mesh they lie inside the nodes)
    xq = obj.contact.Xq.reshape(-1, 3)
    on_pad = np.abs(xq[:, 2] - z_c) <= pad_half[1]
    y0 = hy + 0.5e-3
    hy = float(np.abs(xq[on_pad, 1] - obj.Xc[1]).max())
    rec = _new_record("x", "grip", "F_sup")
    n_sq = 10
    for i in range(1, n_sq + 1):  # squeeze in 10 steps
        y = y0 + (hy - sq - y0) * i / n_sq
        obj.step(pads_at(y), sup)
    pads = pads_at(hy - sq)
    for _ in range(5):
        obj.step(pads, sup)
    for i in range(1, 6):  # support lowered away
        sup = dataclasses.replace(sup, center=np.array([0.0, 0.0, -1e-3 * i]))
        obj.step(pads, sup)
    sup = dataclasses.replace(sup, center=np.array([0.0, 0.0, -0.01]))
    t_hold = max(t_kick, 0.0)
    for _ in range(int(round(t_hold / dt))):
        obj.step(pads, sup)
    grip = float(np.mean([abs(obj.state.forces[nm].normal) for nm in ("left", "right")]))
    held = abs(obj.state.forces["table"].normal) <= 0.0 and grip > 0.0
    if not held:
        return {"material": material, "shape": shape, "model": obj.name, "alpha": alpha, "e": e, "tau_T": tau_T,
                "kick": kick, "dt": dt, "grip_before": grip, "held": False, "failed": "object not held before the kick",
                "record": rec}
    # kick
    if obj.reduced:
        raise NotImplementedError("sway kick: full models only")
    vel = nodal_velocity(obj).copy()
    if kick == "vertical":
        a = 0.05 if kick_size is None else float(kick_size)
        vel[:, 2] += a
        measure = lambda: float(kinematics(obj)["xc"][2])
    else:
        a = 2.0 if kick_size is None else float(kick_size)
        r = positions(obj) - kinematics(obj)["xc"]
        vel += np.cross(np.array([0.0, a, 0.0]), r)
        measure = lambda: _rotation_angle_y(obj)
    if hasattr(obj, "set_world_velocity"):
        obj.set_world_velocity(vel)
    else:
        obj.v = vel.reshape(-1)
    x0 = measure()
    t = 0.0
    failed = None
    while t < t_after - 1e-12:
        try:
            _step(obj, pads, sup, rec)
        except Exception as exc:  # noqa: BLE001 - report the failure of the run
            failed = f"{type(exc).__name__}: {exc}"
            break
        t += dt
        rec["t"].append(t)
        rec["x"].append(measure())
        rec["grip"].append(float(np.mean([abs(obj.state.forces[nm].normal) for nm in ("left", "right")])))
        rec["F_sup"].append(float(obj.state.forces["table"].normal))
    x = np.asarray(rec["x"]) - x0
    tt = np.asarray(rec["t"])
    out = {"material": material, "shape": shape, "model": obj.name, "n_dof": obj.n_dof, "alpha": alpha, "e": e,
           "tau_T": tau_T, "grip_offset": grip_offset, "kick": kick, "kick_size": a, "dt": dt, "squeeze": sq, "grip_before": grip, "held": held,
           "failed": failed, **_stats(rec)}
    if x.size >= 5:
        tail = max(3, x.size // 5)
        xf = float(x[-tail:].mean())
        dev = np.abs(x - xf)
        A0 = float(dev.max())
        out.update(x_final=xf, A0=A0, still_moving=float(np.abs(np.diff(x[-tail:])).max()) / max(A0, 1e-300))
        for key, frac in (("t_decay_e", np.exp(-1.0)), ("t_decay_10", 0.1)):
            above = np.flatnonzero(dev > frac * A0)
            out[key] = float(tt[above[-1]]) if above.size else 0.0
        # oscillation: sign changes of the deviation from the final value
        s = np.sign(x - xf)
        out["zero_crossings"] = int(np.count_nonzero(s[1:] * s[:-1] < 0))
        out["slip_drift"] = xf
    out["record"] = rec
    return out


# ------------------------------------------------------------------ c. terminal velocity
def run_drag(material: str = "rubber-linear", cd: float = 1.0, *, dt: float = 0.01, alpha: float = 0.0,
             t_end: float | None = None, rho: float = 1.2, mesh: dict | None = None, obj_kw: dict | None = None) -> dict:
    """Free fall of the coarse sphere with air drag (no contact: the support is 1000 m below): mean
    vertical velocity at the end against ``v_t = sqrt(2 m g / (rho C_d A))``, ``A`` the projected
    area of the bounding box normal to the (vertical) velocity."""
    from ..nonlinear.mesher import make_object_mesh

    nodes = make_object_mesh("sphere", **(mesh or COARSE_SPHERE)).nodes
    ext = nodes.max(0) - nodes.min(0)
    A = float(ext[0] * ext[1])  # bounding box of the reference mesh, projected along z
    obj = make_object("sphere", material, mesh=mesh, dt=dt, alpha=alpha, drag_coefficient=cd, drag_area=A,
                      **(obj_kw or {}))
    far = support_face(-1000.0)
    k = kinematics(obj)
    A_used = float(getattr(obj, "drag_area", None) or A)
    m = k["M"]
    W = gravity_weight(obj)  # = m g_eff: the weight the drag balances
    v_t = float(np.sqrt(2.0 * W / (rho * cd * A_used))) if cd > 0 else np.inf
    # alpha M v adds a linear drag: W = alpha m v + rho C_d A v^2 / 2
    a2, a1 = 0.5 * rho * cd * A_used, alpha * m
    v_t_alpha = float((-a1 + np.sqrt(a1 * a1 + 4.0 * a2 * W)) / (2.0 * a2)) if cd > 0 else (W / a1 if alpha else np.inf)
    set_rigid_state(obj, np.zeros(3), np.zeros(3))
    t_end = t_end if t_end is not None else min(6.0 * v_t_alpha / G, 10.0)
    rec = _new_record("vz")
    t = 0.0
    while t < t_end - 1e-12:
        _step(obj, [], far, rec)
        t += dt
        rec["t"].append(t)
        rec["vz"].append(float(kinematics(obj)["vc"][2]))
        if abs(float(obj.state.center[2] - obj.Xc[2])) > 0.5:
            recenter(obj)
    v_end = -rec["vz"][-1]
    drag_active = supports("drag_coefficient")
    return {"material": material, "model": obj.name, "n_dof": obj.n_dof, "cd": cd, "dt": dt, "alpha": alpha,
            "mass": m, "weight": W, "A_bbox": A, "A_used": A_used, "v_t": v_t, "v_t_with_alpha": v_t_alpha, "v_end": v_end,
            "rel_err": (v_end - v_t_alpha) / v_t_alpha, "t_end": t_end, "drag_in_code": drag_active,
            **_stats(rec), "record": rec}


def run_freefall(material: str = "rubber-linear", *, dt: float = 0.01, n: int = 10, mesh: dict | None = None,
                 obj_kw: dict | None = None) -> dict:
    """Free fall from rest without drag or contact: mean acceleration of the centroid over ``n`` steps
    (backward Euler integrates a constant force exactly in the velocity) against g."""
    obj = make_object("sphere", material, mesh=mesh, dt=dt, alpha=0.0, **(obj_kw or {}))
    far = support_face(-1000.0)
    set_rigid_state(obj, np.zeros(3), np.zeros(3))
    v0 = float(kinematics(obj)["vc"][2])
    for _ in range(n):
        obj.step([], far)
    a = -(float(kinematics(obj)["vc"][2]) - v0) / (n * dt)
    return {"material": material, "model": obj.name, "n_dof": obj.n_dof, "dt": dt, "accel": a, "g": G,
            "W_over_Mg": g_eff(obj) / G}


# ------------------------------------------------------------------ d. free flight
def run_flight(material: str = "rubber", *, dt: float = 0.01, alpha: float = 0.0, v_up: float = 2.0,
               spin: float = 20.0, t_end: float = 0.3, shape: str = "box", mesh: dict | None = None,
               obj_kw: dict | None = None) -> dict:
    """Object thrown upward at ``v_up`` with spin ``spin`` [rad/s] about the horizontal x axis, no
    contact (support 1000 m below) and no drag: energy of the rigid motion ``E = KE_trans + KE_rot +
    M g z_c`` over time; reported as the loss per second (fraction of the initial kinetic energy) and
    the spin rate kept. Linear model: no spin (its rotations are linearised)."""
    obj = make_object(shape, material, mesh=mesh, dt=dt, alpha=alpha, **(obj_kw or {}))
    if obj.model == "linear":
        spin = 0.0
    far = support_face(-1000.0)
    set_rigid_state(obj, np.zeros(3), [0.0, 0.0, v_up], [spin, 0.0, 0.0])
    k0 = kinematics(obj)
    W = gravity_weight(obj)
    E0 = k0["ke_trans"] + k0["ke_rot"] + W * k0["xc"][2]
    rec = _new_record("E", "ke", "ke_rot", "omega_x")
    t = 0.0
    while t < t_end - 1e-12:
        _step(obj, [], far, rec)
        t += dt
        k = kinematics(obj)
        rec["t"].append(t)
        rec["E"].append(k["ke_trans"] + k["ke_rot"] + W * k["xc"][2])
        rec["ke"].append(k["ke"])
        rec["ke_rot"].append(k["ke_rot"])
        rec["omega_x"].append(float(k["omega"][0]))
    KE0 = k0["ke_trans"] + k0["ke_rot"]
    loss = (E0 - rec["E"][-1]) / KE0
    k1 = kinematics(obj)
    trans_loss = (k0["ke_trans"] + W * k0["xc"][2] - k1["ke_trans"] - W * k1["xc"][2]) / KE0
    # backward Euler under constant gravity loses W g h / 2 per unit time (x1 = x0 + h v1)
    be_expected = W * g_eff(obj) * dt * t_end / 2.0 / KE0
    out = {"material": material, "model": obj.name, "n_dof": obj.n_dof, "dt": dt, "alpha": alpha, "v_up": v_up,
           "spin": spin, "t_end": t_end, "KE0": KE0, "E_loss_frac": loss, "trans_E_loss_frac": trans_loss,
           "be_gravity_loss_expected": be_expected, "E_loss_per_s": loss / t_end,
           "spin_kept": (rec["omega_x"][-1] / spin) if spin else np.nan,
           "rot_KE_loss_frac": (1.0 - rec["ke_rot"][-1] / k0["ke_rot"]) if spin else np.nan,
           **_stats(rec), "record": rec}
    return out
