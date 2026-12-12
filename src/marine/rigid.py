"""Floating rigid body (6 degrees of freedom) made of oriented boxes, coupled with the free-surface LBM.

Coupling: partitioned and explicit, one control step (``n_c`` lattice steps) at a time. The body's velocity for the
coming interval is computed from the fluid force of the last interval; the boxes then move through the lattice with
that velocity (``x_{n+1} = x_n + dt v_{n+1}``, semi-implicit Euler, the engine advances the boxes with the same
velocity). An explicit partitioned scheme is unstable when the added mass of the fluid is comparable with the mass of
the body (Causin, Gerbeau & Nobile 2005; Forster, Wall & Ramm 2007). The standard remedy of ship-motion RANS codes is
Soding's (2001) artificial added mass ("How to integrate free motions of solids in fluids", 4th Numerical Towing Tank
Symposium, Hamburg): an estimate A of the added mass is put on both sides of the equation of motion,

    (M + A) a_{n+1} = F_fluid,n + F_other + A a_n,

which leaves the converged solution unchanged (the two A-terms cancel when a_{n+1} = a_n) and is stable for a range
of A around the true added mass. The estimate here is the potential-flow added mass (Capytaine, examples/n_boat), and the
result is checked not to depend on it (research.md).

Rotation: Euler's equations in the world frame, ``I_w dw/dt + w x (I_w w) = tau``, ``I_w = R I_b R^T``; the attitude
is advanced by the exponential map with the new angular velocity (as the engine advances the boxes).

Degrees of freedom: a mask (surge, sway, heave about the world axes x, y, z, then rotations about the world x, y, z
axes through the centre of gravity); masked components are held at zero velocity (e.g. a box hinged at its centre of
gravity, free in roll only, as Jung, Chang & Jo 2006).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..lbm import Obstacle

G = 9.81


def rotvec(r: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(r))
    if th < 1e-14:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def orthonormalize(R: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(R)
    return U @ Vt


@dataclass
class BoxPart:
    center: np.ndarray       # body frame, relative to the centre of gravity [m]
    half: np.ndarray         # half extents [m]
    R: np.ndarray = field(default_factory=lambda: np.eye(3))  # box axes in the body frame


class RigidBody:
    def __init__(self, mass: float, inertia: np.ndarray, parts: list[BoxPart], x0, R0=None, dof=(1, 1, 1, 1, 1, 1),
                 added_mass=None, gravity=(0.0, 0.0, -G)):
        self.m = float(mass)
        self.Ib = np.asarray(inertia, float).reshape(3, 3)
        self.parts = parts
        self.x = np.asarray(x0, float).copy()
        self.R = np.eye(3) if R0 is None else np.asarray(R0, float).copy()
        self.v = np.zeros(3)
        self.w = np.zeros(3)
        self.a = np.zeros(6)   # last acceleration (Soding term)
        self.dof = np.asarray(dof, float)
        self.A = np.zeros((6, 6)) if added_mass is None else np.asarray(added_mass, float).reshape(6, 6)
        self.g = np.asarray(gravity, float)
        self.F_ext = np.zeros(3)     # extra force (world) and torque about the CoG (world), e.g. springs, propeller
        self.T_ext = np.zeros(3)
        self.ext_fn = None           # callable(body) -> (F, T) evaluated every step

    # ---------------------------------------------------------------- boxes for the engine
    def boxes(self) -> list[Obstacle]:
        out = []
        for p in self.parts:
            r = self.R @ p.center
            out.append(Obstacle(center=self.x + r, half_extents=p.half, rotation=self.R @ p.R,
                                velocity=self.v + np.cross(self.w, r), omega=self.w.copy()))
        return out

    def box_arrays(self):
        """Centres, rotations, half extents, velocities, angular velocities of the parts (vectorised; for many boxes)."""
        if not hasattr(self, "_pc"):
            self._pc = np.array([p.center for p in self.parts])
            self._pR = np.array([p.R for p in self.parts])
            self._ph = np.array([p.half for p in self.parts])
        r = self._pc @ self.R.T
        C = self.x + r
        Rs = np.einsum("ij,kjl->kil", self.R, self._pR)
        V = self.v + np.cross(self.w, r)
        W = np.broadcast_to(self.w, C.shape).copy()
        return C, Rs, self._ph, V, W

    def fluid_wrench(self, F_boxes: np.ndarray, T_boxes: np.ndarray, centres: np.ndarray):
        """Total force and torque about the CoG from per-box forces and torques (about the box centres ``centres``)."""
        F = F_boxes.sum(axis=0)
        T = T_boxes.sum(axis=0) + np.cross(centres - self.x, F_boxes).sum(axis=0)
        return F, T

    # ---------------------------------------------------------------- dynamics
    def step(self, dt: float, F_fluid: np.ndarray, T_fluid: np.ndarray) -> None:
        """Advance by ``dt`` with the fluid force and torque about the CoG of the last interval (Soding's scheme)."""
        Iw = self.R @ self.Ib @ self.R.T
        F = F_fluid + self.m * self.g + self.F_ext
        T = T_fluid - np.cross(self.w, Iw @ self.w) + self.T_ext
        if self.ext_fn is not None:
            Fe, Te = self.ext_fn(self)
            F = F + Fe
            T = T + Te
        M = np.zeros((6, 6))
        M[:3, :3] = self.m * np.eye(3)
        M[3:, 3:] = Iw
        rhs = np.concatenate([F, T]) + self.A @ self.a
        lhs = M + self.A
        free = self.dof > 0
        a = np.zeros(6)
        if free.any():
            a[free] = np.linalg.solve(lhs[np.ix_(free, free)], rhs[free])
        self.a = a
        self.v = (self.v + dt * a[:3]) * self.dof[:3]
        self.w = (self.w + dt * a[3:]) * self.dof[3:]
        self.x = self.x + dt * self.v
        self.R = orthonormalize(rotvec(dt * self.w) @ self.R)

    def state(self) -> dict:
        return {"x": self.x.copy(), "R": self.R.copy(), "v": self.v.copy(), "w": self.w.copy()}

    def euler_xyz(self) -> np.ndarray:
        """Roll, pitch, yaw [rad] (R = Rz(yaw) Ry(pitch) Rx(roll))."""
        R = self.R
        pitch = -np.arcsin(np.clip(R[2, 0], -1, 1))
        roll = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(R[1, 0], R[0, 0])
        return np.array([roll, pitch, yaw])
