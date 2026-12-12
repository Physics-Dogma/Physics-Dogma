"""Franka Emika Panda as the arm of the grasp demo: our own forward kinematics.

The kinematic tree (body offsets and orientations, joint axes and limits) is read from the
Menagerie robot description ``third_party/mujoco_menagerie/franka_emika_panda/panda.xml`` by
:mod:`src.robot.mjcf`; the same file lists the visual meshes (group 2) and collision meshes
(group 3) drawn by :mod:`src.rendering.scene_renderer`. Only kinematics are computed: the joint
state ``q`` is set directly (no dynamics), and the jaw force comes from the FEM fingers.

The two Panda finger links are not drawn; the compliant FEM fingers are mounted on the hand
instead. The project's gripper EE frame (``+x`` along the fingers, ``+y`` the opening direction,
``+z`` finger thickness, see ``src/grasp/arm.py``) sits on the hand:

    EE x = hand z (out of the hand),  EE y = hand y (Panda finger slide axis),
    EE z = −hand x,  origin ``ee_offset`` along hand z (just outside the housing).

So everything downstream of ``T_ee`` (FEM placement, self-weight rotation, cameras) is unchanged.
The forward kinematics reproduce the previous implementation (a physics engine's kinematics on the
same file) to 1e-15 m; ``tests/test_panda.py`` checks this against stored reference poses.
"""

from __future__ import annotations

import numpy as np

from ..grasp.arm import DampedLSArm, make_T, pose_error
from ..utils.config import PROJECT_ROOT
from .mjcf import MJCFModel, axis_angle_R, load_mjcf

PANDA_XML = PROJECT_ROOT / "third_party" / "mujoco_menagerie" / "franka_emika_panda" / "panda.xml"
EE_OFFSET = 0.066  # [m] along hand z; the hand housing ends at ≈ 0.066
R_HAND_EE = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])  # columns: EE axes in the hand frame
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
FINGER_JOINTS = ("finger_joint1", "finger_joint2")
LINK_BODIES = ("link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand")
FINGER_BODIES = ("left_finger", "right_finger")
Q_READY = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])  # Menagerie "home" keyframe

_MODEL_CACHE: dict[str, MJCFModel] = {}


def panda_model(xml=PANDA_XML) -> MJCFModel:
    """The parsed robot description (cached per file)."""
    key = str(xml)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = load_mjcf(xml)
    return _MODEL_CACHE[key]


class PandaKinematics:
    """Forward kinematics of every body of the description: ``T_world_body`` for joint values ``q``
    (arm) and the finger opening (both slide joints)."""

    def __init__(self, model: MJCFModel | None = None, *, base=(0.0, 0.0, 0.0)) -> None:
        self.model = panda_model() if model is None else model
        self.base = np.asarray(base, float).reshape(3)
        self.names = [b.name for b in self.model.bodies]
        self._jidx = []  # per body: list of (joint, value slot) with slot k < 7 arm, 7 / 8 fingers
        slots = {n: k for k, n in enumerate(ARM_JOINTS + FINGER_JOINTS)}
        for b in self.model.bodies:
            self._jidx.append([(j, slots.get(j.name, -1)) for j in b.joints])
        # the arm chain only (link0 … hand) for the fast path used by IK
        self._chain = [self.model.body_index(n) for n in LINK_BODIES]
        for a, c in zip(self._chain[:-1], self._chain[1:]):
            if self.model.bodies[c].parent != a:
                raise ValueError("unexpected Panda body tree")

    def _local(self, i: int, vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Body ``i`` → parent rotation and translation at joint values ``vals``."""
        b = self.model.bodies[i]
        R, p = b.R, b.pos + (self.base if b.parent < 0 else 0.0)
        for j, k in self._jidx[i]:
            v = 0.0 if k < 0 else float(vals[k])
            if j.type == "hinge":
                Rj = axis_angle_R(j.axis, v)
                # rotation about the axis through the anchor a: p' = p + R a − R Rj a
                p = p + R @ j.pos - R @ (Rj @ j.pos)
                R = R @ Rj
            elif j.type == "slide":
                p = p + R @ (j.axis * v)
            else:
                raise ValueError(f"joint type {j.type!r} not supported")
        return R, p

    def body_frames(self, q: np.ndarray, opening: float = 0.0) -> dict[str, np.ndarray]:
        """4 × 4 world pose of every body; ``opening``: each finger slide joint [m]."""
        vals = np.concatenate([np.asarray(q, float).reshape(7), [opening, opening]])
        Rw: list[np.ndarray] = []
        pw: list[np.ndarray] = []
        out = {}
        for i, b in enumerate(self.model.bodies):
            R, p = self._local(i, vals)
            if b.parent >= 0:
                R, p = Rw[b.parent] @ R, Rw[b.parent] @ p + pw[b.parent]
            Rw.append(R)
            pw.append(p)
            out[b.name] = make_T(R, p)
        return out

    def hand(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World rotation and position of the hand body (fast path over the arm chain, used by IK)."""
        q = np.asarray(q, float).reshape(7)
        R, p = np.eye(3), np.zeros(3)
        for i in self._chain:
            b = self.model.bodies[i]
            Rl = b.R
            pl = b.pos + (self.base if b.parent < 0 else 0.0)
            p = R @ pl + p
            R = R @ Rl
            for j, k in self._jidx[i]:
                v = 0.0 if k < 0 else float(q[k])
                if j.type != "hinge" or np.any(j.pos):
                    raise ValueError("fast path expects hinge joints at the body origin")
                if j.axis[0] == 0.0 and j.axis[1] == 0.0:  # z axis: rotate the first two columns
                    c, s = np.cos(v), np.sin(v) * np.sign(j.axis[2])
                    R = np.column_stack([c * R[:, 0] + s * R[:, 1], c * R[:, 1] - s * R[:, 0], R[:, 2]])
                else:
                    R = R @ axis_angle_R(j.axis, v)
        return R, p

    def hand_batch(self, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """:meth:`hand` for (N, 7) joint vectors at once: (N, 3, 3) rotations, (N, 3) positions."""
        Q = np.asarray(Q, float).reshape(-1, 7)
        n = len(Q)
        R = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
        p = np.zeros((n, 3))
        for i in self._chain:
            b = self.model.bodies[i]
            pl = b.pos + (self.base if b.parent < 0 else 0.0)
            p = R @ pl + p
            R = R @ b.R
            for j, k in self._jidx[i]:
                v = np.zeros(n) if k < 0 else Q[:, k]
                Rj = np.stack([axis_angle_R(j.axis, x) for x in v]) if (j.axis[0] or j.axis[1]) else None
                if Rj is None:
                    c, s = np.cos(v)[:, None], (np.sin(v) * np.sign(j.axis[2]))[:, None]
                    R = np.stack([c * R[:, :, 0] + s * R[:, :, 1], c * R[:, :, 1] - s * R[:, :, 0], R[:, :, 2]], axis=2)
                else:
                    R = R @ Rj
        return R, p


class PandaArm(DampedLSArm):
    """Panda kinematics with the :class:`~src.grasp.arm.SerialArm7` interface (``fk``, ``ik_step``, ``frames``)."""

    n = 7

    def __init__(self, *, ee_offset: float = EE_OFFSET, base=(0.0, 0.0, 0.0), q_ready=Q_READY) -> None:
        self.ee_offset = float(ee_offset)
        self.base = np.asarray(base, float)
        self.kin = PandaKinematics(base=self.base)
        m = self.kin.model
        self.q_min = np.array([m.joint(n).range[0] for n in ARM_JOINTS], float)
        self.q_max = np.array([m.joint(n).range[1] for n in ARM_JOINTS], float)
        self.q_ready = np.asarray(q_ready, float).copy()
        self.T_hand_ee = make_T(R_HAND_EE, [0.0, 0.0, self.ee_offset])

    def fk(self, q: np.ndarray) -> np.ndarray:
        # The grasp loop asks for the pose of the same few q (current, home) several times per
        # step: keep the last four (exact, the same numbers as a fresh evaluation).
        key = (np.asarray(q, float).reshape(7).tobytes(), self.ee_offset)
        cache = self.__dict__.setdefault("_fk_cache", {})
        T = cache.pop(key, None)
        if T is None:
            R, p = self.kin.hand(q)
            T = make_T(R @ R_HAND_EE, p + self.ee_offset * R[:, 2])
            while len(cache) >= 4:
                cache.pop(next(iter(cache)))
        cache[key] = T  # most recently used last
        return T.copy()

    def fk_batch(self, Q: np.ndarray) -> np.ndarray:
        """(N, 4, 4) EE poses of (N, 7) joint vectors."""
        R, p = self.kin.hand_batch(Q)
        T = np.broadcast_to(np.eye(4), (len(R), 4, 4)).copy()
        T[:, :3, :3] = R @ R_HAND_EE
        T[:, :3, 3] = p + self.ee_offset * R[:, :, 2]
        return T

    def jacobian(self, q: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """6×7 Jacobian of ``[p; rotvec]`` by forward differences (same formula as the base class,
        the eight poses evaluated in one batch)."""
        q = np.asarray(q, float).reshape(7)
        T = self.fk_batch(np.vstack([q, q + eps * np.eye(7)]))
        T0, Ti = T[0], T[1:]
        dp = Ti[:, :3, 3] - T0[:3, 3]
        Rr = np.einsum("ji,njk->nik", T0[:3, :3], Ti[:, :3, :3])
        dw = 0.5 * np.stack([Rr[:, 2, 1] - Rr[:, 1, 2], Rr[:, 0, 2] - Rr[:, 2, 0], Rr[:, 1, 0] - Rr[:, 0, 1]], axis=1)
        return (np.concatenate([dp, dw], axis=1) / eps).T

    def frames(self, q: np.ndarray) -> list[np.ndarray]:
        """Body frames link0 … link7, hand, then the EE frame."""
        F = self.kin.body_frames(q)
        Ts = [F[b] for b in LINK_BODIES]
        Ts.append(Ts[-1] @ self.T_hand_ee)
        return Ts

    def body_frames(self, q: np.ndarray, opening: float = 0.0) -> dict[str, np.ndarray]:
        """World pose of every body of the description (arm, hand, the two Panda finger links)."""
        return self.kin.body_frames(q, opening)

    def planar_seeds(
        self, T_des: np.ndarray, *, n_samples: int = 4000, n_refine: int = 8, n_iter: int = 300, seed: int = 0,
    ) -> list[np.ndarray]:
        """IK solutions of ``T_des`` from random restarts (no analytic seeds for the Panda), best first.

        Joint samples are ranked by pose error, the best ``n_refine`` are refined with the damped-LS
        step under a mid-range posture preference, so the solution keeps clear of the joint limits.
        """
        T_des = np.asarray(T_des, float)
        rng = np.random.default_rng(seed)
        mid = 0.5 * (self.q_min + self.q_max)
        Q = rng.uniform(self.q_min, self.q_max, (int(n_samples), 7))
        w = np.array([1.0, 1.0, 1.0, 0.35, 0.35, 0.35])
        T = self.fk_batch(Q)
        dp = T_des[:3, 3] - T[:, :3, 3]
        Rr = np.einsum("nji,jk->nik", T[:, :3, :3], T_des[:3, :3])
        dw = 0.5 * np.stack([Rr[:, 2, 1] - Rr[:, 1, 2], Rr[:, 0, 2] - Rr[:, 2, 0], Rr[:, 1, 0] - Rr[:, 0, 1]], axis=1)
        cost = np.linalg.norm(w * np.concatenate([dp, dw], axis=1), axis=1)
        out = []
        for q in Q[np.argsort(cost)[: int(n_refine)]]:
            for _ in range(int(n_iter)):
                q, err = self.ik_step(q, T_des, damping=1e-3, max_dq=0.2, q_pref=mid, null_gain=0.02)
                if err < 2e-4:
                    break
            margin = float(np.min(np.minimum(q - self.q_min, self.q_max - q)))
            out.append((err, -margin, q))
        out.sort(key=lambda t: (round(t[0], 4), t[1]))
        return [q for err, _, q in out if err < 1e-3] or [out[0][2]]
