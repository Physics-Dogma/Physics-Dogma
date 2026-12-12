"""How hard can the Panda push? Joint torque limits, arm gravity and the Jacobian give the largest contact force
along a push direction at a given pose, and the closed hand / fingertips as shell-contact bodies.

Force limit. In static equilibrium the motors must supply ``tau = G(q) + f a(q)`` when the hand pushes the object
with ``f`` along the unit direction ``d`` at the contact point ``c`` (the object pushes back with ``-f d``), where
``G = dU/dq`` is the gravity load of the arm (``U = sum m_i g z_i``, link masses and centres of mass of the Menagerie
MJCF inertials, the two fingers closed) and ``a = J_c^T d`` the joint torques of a unit force at ``c``
(``J_c`` = position Jacobian of the contact point). The largest ``f`` with ``|tau_i| <= tau_max_i`` is
``f_max = min_i (tau_max_i - sign(a_i) G_i) / |a_i|`` (0 when the gravity load alone exceeds a limit). The limits are
the Franka Emika Panda datasheet torque limits (87 Nm for joints 1 to 4, 12 Nm for joints 5 to 7); a push at a
configuration with the hand held still, no dynamics (the motion is quasi-static).

Hand shape. The closed Panda hand is the housing (a box 63 x 208 x 92 mm, from the visual meshes) and the two fingers,
each a fingertip box (x +-9 mm across, y 0 to 14.5 mm, z 35 to 54 mm along the finger) and a finger body box
(:data:`~src.grasp.material_scene.FINGER_BOX_PARTS`), all rounded boxes of :class:`src.shell.Body`.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from ..grasp.material_scene import FINGER_BOX_PARTS
from .panda import ARM_JOINTS, PANDA_XML, PandaArm

TAU_MAX = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])   # Franka Emika Panda joint torque limits [Nm]
G_ACC = 9.81
TIP_END = 0.0584 + 0.054          # fingertip end face centre along the hand z axis [m] (finger origin + tip length)
C_TIP = np.array([0.0, 0.0, TIP_END])
C_GRASP = 0.0584 + 0.0445       # middle of the pad along the finger [m]  # contact point of the closed fingertips in the hand frame
HOUSING = (np.array([0.0, 0.0, 0.020]), np.array([0.0315, 0.1039, 0.046]))   # centre, half extents in the hand frame
ROUND = 1.0e-3                    # rounding radius of the fingertip and finger boxes [m]
HOUSING_ROUND = 3.0e-3


def link_inertials(xml=PANDA_XML) -> dict[str, tuple[float, np.ndarray]]:
    """Body name -> (mass [kg], centre of mass in the body frame) from the MJCF ``<inertial>`` elements."""
    root = ET.parse(str(xml)).getroot()
    out = {}

    def walk(el):
        for b in el.findall("body"):
            inr = b.find("inertial")
            if inr is not None:
                out[b.get("name")] = (float(inr.get("mass")), np.array([float(v) for v in inr.get("pos").split()]))
            walk(b)

    walk(root.find("worldbody"))
    return out


_INERTIALS: dict | None = None


def gravity_torque(arm: PandaArm, q: np.ndarray, opening: float = 0.0, eps: float = 1e-6) -> np.ndarray:
    """``G(q) = dU/dq`` of the arm links, hand and the two fingers (central differences of the potential energy)."""
    global _INERTIALS
    if _INERTIALS is None:
        _INERTIALS = link_inertials()
    names = list(_INERTIALS)
    m = np.array([_INERTIALS[n][0] for n in names])
    c = np.array([_INERTIALS[n][1] for n in names])

    def U(qq):
        F = arm.kin.body_frames(qq, opening)
        z = np.array([(F[n][:3, :3] @ c[k] + F[n][:3, 3])[2] for k, n in enumerate(names)])
        return G_ACC * float(m @ z)

    q = np.asarray(q, float)
    g = np.zeros(7)
    for i in range(7):
        dq = np.zeros(7)
        dq[i] = eps
        g[i] = (U(q + dq) - U(q - dq)) / (2 * eps)
    return g


def contact_point(arm: PandaArm, q: np.ndarray, c_local: np.ndarray = C_TIP) -> np.ndarray:
    R, p = arm.kin.hand(q)
    return p + R @ c_local


def contact_jacobian(arm: PandaArm, q: np.ndarray, c_local: np.ndarray = C_TIP, eps: float = 1e-6) -> np.ndarray:
    """(3, 7) position Jacobian of the point ``c_local`` of the hand (forward differences)."""
    q = np.asarray(q, float)
    R0, p0 = arm.kin.hand(q)
    c0 = p0 + R0 @ c_local
    J = np.zeros((3, 7))
    for i in range(7):
        dq = q.copy()
        dq[i] += eps
        R, p = arm.kin.hand(dq)
        J[:, i] = (p + R @ c_local - c0) / eps
    return J


def force_limit(a: np.ndarray, g: np.ndarray | None = None, tau_max: np.ndarray = TAU_MAX) -> tuple[float, int]:
    """Largest ``f >= 0`` with ``|G_i + f a_i| <= tau_max_i`` for all joints, and the joint that limits it.

    ``a`` (7,) joint torques of a unit push force, ``g`` (7,) gravity load (None: ignored)."""
    a = np.asarray(a, float)
    g = np.zeros(7) if g is None else np.asarray(g, float)
    room = np.where(a >= 0, tau_max - g, tau_max + g)           # torque that may still be added in the direction of a
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(np.abs(a) > 1e-12, room / np.abs(a), np.inf)
    j = int(np.argmin(f))
    return float(max(f[j], 0.0)), j


def push_capability(arm: PandaArm, q: np.ndarray, d: np.ndarray, c_local: np.ndarray = C_TIP, gravity: bool = True,
                    tau_max: np.ndarray = TAU_MAX) -> dict:
    """Largest push force along the unit direction ``d`` at the hand point ``c_local`` for the configuration ``q``."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    J = contact_jacobian(arm, q, c_local)
    a = J.T @ d
    g = gravity_torque(arm, q) if gravity else None
    f, j = force_limit(a, g, tau_max)
    f0, _ = force_limit(a, None, tau_max)
    return dict(F_max=f, F_max_no_gravity=f0, joint=j + 1, a=a, G=np.zeros(7) if g is None else g)


def finger_closing_dirs(arm: PandaArm, q: np.ndarray, opening: float) -> np.ndarray:
    """(2, 3) world unit directions in which the left and right finger move when the slide joints close."""
    F1 = arm.kin.body_frames(np.asarray(q, float), opening)
    F2 = arm.kin.body_frames(np.asarray(q, float), opening - 1e-4)
    out = []
    for n in ("left_finger", "right_finger"):
        v = F2[n][:3, 3] - F1[n][:3, 3]
        out.append(v / np.linalg.norm(v))
    return np.array(out)


def hand_bodies(arm: PandaArm, q: np.ndarray, opening: float = 0.0, friction: float = 0.3):
    """The closed hand as rounded boxes of the shell engines (:class:`src.shell.Body`): finger tips and bodies of both
    fingers and the housing. Returns a list of ``(name, Body)``. ``opening``: slide joint value of each finger [m] (0 closed,
    0.04 fully open; the pad gap is twice that)."""
    from ..shell import Body

    F = arm.kin.body_frames(np.asarray(q, float), opening)
    out = []
    for body in ("left_finger", "right_finger"):
        T = F[body]
        for part, c, h in FINGER_BOX_PARTS:
            h = np.asarray(h, float)
            out.append((f"{body.split('_')[0]}_{part}", Body(T[:3, 3] + T[:3, :3] @ np.asarray(c), T[:3, :3].copy(), h - ROUND,
                                                              ROUND, np.zeros(3), friction)))
    T = F["hand"]
    c, h = HOUSING
    out.append(("housing", Body(T[:3, 3] + T[:3, :3] @ c, T[:3, :3].copy(), h - HOUSING_ROUND, HOUSING_ROUND, np.zeros(3), friction)))
    return out


def hand_pose_target(arm: PandaArm, R_hand: np.ndarray, p_contact: np.ndarray) -> np.ndarray:
    """4 x 4 EE target (the frame :meth:`PandaArm.fk` and ``ik_step`` use) that puts the fingertip contact point at
    ``p_contact`` with the hand orientation ``R_hand`` (columns: hand axes in the world)."""
    from ..grasp.arm import make_T
    from .panda import EE_OFFSET, R_HAND_EE

    p_hand = np.asarray(p_contact, float) - R_hand @ C_TIP
    return make_T(R_hand @ R_HAND_EE, p_hand + EE_OFFSET * R_hand[:, 2])


def solve_ik(arm: PandaArm, q0: np.ndarray, T_des: np.ndarray, n: int = 200, tol: float = 1e-7) -> tuple[np.ndarray, float]:
    """Damped least squares IK (:meth:`PandaArm.ik_step`) from ``q0``; returns ``q`` and the final pose error norm."""
    from ..grasp.arm import pose_error

    q = np.asarray(q0, float).copy()
    e = pose_error(arm.fk(q), T_des)
    for _ in range(n):
        if np.linalg.norm(e) < tol:
            break
        q, _ = arm.ik_step(q, T_des, damping=1e-4, max_dq=0.05)
        e = pose_error(arm.fk(q), T_des)
    return q, float(np.linalg.norm(e))


def search_push_pose(arm: PandaArm, z_tip: float, mode: str, seed: int = 0, iters: int = 40, batch: int = 20000,
                     r_range=(0.30, 0.65), tol_z: float = 0.004, tol_dir: float = np.radians(1.0), verbose: bool = False, x_min: float | None = None, margin: float = 0.12) -> dict:
    """Random search (with elite refinement) of the arm configuration that maximises the push force of the closed
    fingertips at height ``z_tip``. ``mode``: ``"down"`` (hand pointing down, push direction down) or ``"horizontal"`` (hand
    horizontal, push along its z axis, i.e. along the fingers). The arm gravity is included for the best candidates.
    Returns ``q``, ``F_max``, ``contact`` (world point), ``d`` (push direction)."""
    rng = np.random.default_rng(seed)
    best = dict(F=0.0, q=None)
    lo = arm.q_min + margin * (arm.q_max - arm.q_min)
    hi = arm.q_max - margin * (arm.q_max - arm.q_min)
    elite = None
    c = C_TIP

    def pc(Q):
        T = arm.fk_batch(Q)
        # hand frame = EE frame rotated back; use hand batch for exactness
        R, p = arm.kin.hand_batch(Q)
        return R, p + np.einsum("nij,j->ni", R, c)

    for it in range(iters):
        Q = lo + rng.random((batch, 7)) * (hi - lo)
        if elite is not None:
            Q[: batch // 2] = np.clip(elite + rng.normal(0, 0.15 / (1 + it / 5), (batch // 2, 7)), lo, hi)
        R, P = pc(Q)
        zax = R[:, :, 2]
        r = np.hypot(P[:, 0], P[:, 1])
        if mode == "down":
            ok = (zax[:, 2] < -np.cos(tol_dir))
        else:
            ok = np.abs(zax[:, 2]) < np.sin(tol_dir)
        ok &= (np.abs(P[:, 2] - z_tip) < tol_z) & (r > r_range[0]) & (r < r_range[1])
        if x_min is not None:
            ok &= P[:, 0] > x_min
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            continue
        d = np.tile([0.0, 0.0, -1.0], (len(idx), 1)) if mode == "down" else zax[idx] * np.array([1.0, 1.0, 0.0])
        d = d / np.linalg.norm(d, axis=1, keepdims=True)
        A = np.zeros((len(idx), 7))
        for i in range(7):
            dq = np.zeros(7)
            dq[i] = 1e-6
            Rn, Pn = pc(Q[idx] + dq)
            A[:, i] = np.einsum("ni,ni->n", Pn - P[idx], d) / 1e-6
        F = np.array([force_limit(A[k])[0] for k in range(len(idx))])
        top = np.argsort(-F)[:12]
        for k in top:   # gravity for the best few
            qk = Q[idx[k]]
            f, _ = force_limit(A[k], gravity_torque(arm, qk))
            if f > best["F"]:
                best = dict(F=f, q=qk.copy(), contact=P[idx[k]].copy(), d=d[k].copy(), R=R[idx[k]].copy())
                elite = qk.copy()
        if verbose:
            print(f"  iter {it}: best {best['F']:.1f} N", flush=True)
    if best["q"] is None:
        raise RuntimeError("no configuration found")
    return dict(q=best["q"], F_max=best["F"], contact=best["contact"], d=best["d"], R_hand=best["R"])
