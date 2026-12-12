""":class:`~src.nonlinear.face_contact.FaceContact` with the evaluation, selection and commit in C++.

:class:`NativeFaceContact` is a drop-in subclass: the history state (anchors, states, the damping
history ``gap0`` / ``vimp`` / ``sprev``, committed and target poses, selection) stays in the Python
attributes of the base class, so ``snapshot``,
``restore``, ``face_forces`` and ``evaluate`` (global) are unchanged, and every result equals the
compiled (Numba) path of the base class to round-off.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..nonlinear.face_contact import TANGENTIAL_DAMPING_TIME, FaceContact
from . import native

FACE_PARAMS = 34


def pack_faces(committed: list, targets: list, eps_n: np.ndarray, eps_t: np.ndarray,
               tau_t: float = TANGENTIAL_DAMPING_TIME) -> np.ndarray:
    """Packed parameters (K, 34) of the rigid faces of a step for the native kernel: committed pose,
    target pose, the target's extents, band, depth, penalties, friction, whether it is finite, the reserved legacy slot and the tangential damping time ``tau_t`` [s] of the contact."""
    P = np.empty((len(targets), FACE_PARAMS))
    for k, (f0, f1) in enumerate(zip(committed, targets)):
        P[k, 0:3] = f0.center
        P[k, 3:12] = np.asarray(f0.R, float).reshape(9)
        P[k, 12:15] = f1.center
        P[k, 15:24] = np.asarray(f1.R, float).reshape(9)
        P[k, 24:32] = (f1.half[0], f1.half[1], f1.band, f1.depth, eps_n[k], eps_t[k], f1.mu, 1.0 if f1.finite else 0.0)
        P[k, 32:34] = (1.0, float(tau_t))
    return P


def _h_arg(h) -> float:
    """Substep size for the native kernel: None (no damping) as 0."""
    return 0.0 if h is None else float(h)


class NativeFaceContact(FaceContact):
    """FaceContact whose ``evaluate_local``, ``prepare``, ``commit`` and quadrature points run in C++."""

    def __init__(self, *args, **kw) -> None:
        super().__init__(*args, **kw)
        self._init_native()

    @classmethod
    def from_contact(cls, c: FaceContact) -> "NativeFaceContact":
        """Native copy of an existing contact, with its history state (the arrays are shared)."""
        obj = cls.__new__(cls)
        obj.__dict__.update(c.__dict__)
        obj.anchor = list(c.anchor)
        obj.state = list(c.state)
        for name in ("gap0", "vimp", "sprev"):
            if hasattr(c, name):
                setattr(obj, name, list(getattr(c, name)))
        obj.faces = list(c.faces)
        obj.targets = list(c.targets)
        obj._init_native()
        return obj

    def __getstate__(self):  # copy / pickle: the native surface is rebuilt from the arrays
        state = dict(self.__dict__)
        state.pop("surface", None)
        return state

    def __setstate__(self, state) -> None:
        self.__dict__.update(state)
        self._init_native()

    def _init_native(self) -> None:
        self.surface = native.Surface(np.ascontiguousarray(self.X, float), np.ascontiguousarray(self.tris_local, np.int64),
                                      np.ascontiguousarray(self.N, float), np.ascontiguousarray(self.dA, float))

    # ------------------------------------------------------------ native arguments
    def packed(self) -> np.ndarray:
        return pack_faces(self.faces, self.targets, self.eps_n, self.eps_t,
                          float(getattr(self, "tangential_damping_time", TANGENTIAL_DAMPING_TIME)))

    def _ensure_history(self) -> None:
        """Damping history of a contact pickled before it existed (as FaceContact.__init__: gap0 at the
        committed poses, no onset speed, no spring)."""
        if all(hasattr(self, name) for name in ("gap0", "vimp", "sprev")):
            return
        F, Q = self.dA.shape
        self.gap0 = [(self.Xq - f.center) @ np.asarray(f.R, float)[:, 2] for f in self.faces]
        self.vimp = [np.zeros((F, Q)) for _ in self.faces]
        self.sprev = [np.zeros((F, Q, 3)) for _ in self.faces]

    @staticmethod
    def _writable(lst: list, dtype) -> list:
        for k in range(len(lst)):
            a = lst[k]
            if not (isinstance(a, np.ndarray) and a.dtype == dtype and a.flags.c_contiguous and a.flags.writeable):
                lst[k] = np.array(a, dtype=dtype, order="C")
        return lst

    def buffers(self):
        """The history arrays (anchors, states, gap0, vimp, sprev) as C-contiguous float64 / int8 (replaced
        in the lists if needed), updated in place by the native commit."""
        self._ensure_history()
        return (self._writable(self.anchor, np.float64), self._writable(self.state, np.int8),
                self._writable(self.gap0, np.float64), self._writable(self.vimp, np.float64),
                self._writable(self.sprev, np.float64))

    def _sel_arg(self):
        return None if self.sel is None else np.ascontiguousarray(self.sel, np.int64)

    def set_poses(self, c: np.ndarray, R: np.ndarray) -> None:
        """Committed poses after a native commit: the target faces moved there."""
        self.faces = [f.moved(c[k].copy(), R[k].copy()) for k, f in enumerate(self.targets)]

    # ------------------------------------------------------------ overrides
    def _xq(self, u: np.ndarray, faces: np.ndarray | None = None) -> np.ndarray:
        u = np.ascontiguousarray(u, float)
        return self.surface.quadrature_points(u, None if faces is None else np.ascontiguousarray(faces, np.int64))

    def prepare(self, u_local_or_global: np.ndarray, margin: float) -> None:
        u = np.ascontiguousarray(self._as_local(u_local_or_global), float)
        self.sel = self.surface.select(u, float(margin), self.packed())

    def evaluate_local(self, u_local: np.ndarray, t: float, tangent: bool = True, blocks: bool = False, h=None):
        u = np.ascontiguousarray(np.asarray(u_local, float).reshape(-1, 3))
        anchors, _, gap0, vimp, sprev = self.buffers()
        fl, act, Ke, energy, (force, normal, mp, na, ns, kn, ni, th) = self.surface.evaluate(
            u, float(t), _h_arg(h), bool(tangent), self.packed(), anchors, gap0, vimp, sprev, self._sel_arg())
        K = len(self.faces)
        self.last_info = {"force": [force[k] for k in range(K)], "normal": [normal[k] for k in range(K)],
                          "max_penetration": [float(x) for x in mp], "n_active": [int(x) for x in na],
                          "n_slip": [int(x) for x in ns], "names": self.names,
                          "k_n": [float(x) for x in kn], "n_impact": [int(x) for x in ni], "t_hit": [float(x) for x in th]}
        if not tangent:
            return fl, None, energy
        d = (3 * self.tris_local[act][:, :, None] + np.arange(3)[None, None, :]).reshape(len(act), 18)
        if blocks:
            return fl, (d, Ke), energy
        n = 3 * self.n_local
        if act.size == 0:
            return fl, sp.csr_matrix((n, n)), energy
        rows = np.repeat(d[:, :, None], 18, axis=2).reshape(-1)
        cols = np.repeat(d[:, None, :], 18, axis=1).reshape(-1)
        return fl, sp.coo_matrix((Ke.reshape(-1), (rows, cols)), shape=(n, n)).tocsr(), energy

    def onset_approach(self, u_local_or_global: np.ndarray, t: float) -> float:
        """Largest approach ``gap0 - g`` at ``(u, t)`` over the points that are active there and were not
        at the committed state (impact check of the dynamic step)."""
        u = np.ascontiguousarray(self._as_local(u_local_or_global), float)
        anchors, _, gap0, vimp, sprev = self.buffers()
        return float(self.surface.onset_approach(u, float(t), self.packed(), anchors, gap0, vimp, sprev,
                                                 self._sel_arg()))

    def commit(self, u_local_or_global: np.ndarray, t: float, h=None) -> None:
        u = np.ascontiguousarray(self._as_local(u_local_or_global), float)
        anchors, states, gap0, vimp, sprev = self.buffers()
        (c, R), sel, missed = self.surface.commit(u, float(t), _h_arg(h), self.packed(), anchors, states, gap0, vimp,
                                                  sprev, self._sel_arg())
        self.set_poses(c, R)
        if sel is not None:
            self.sel = sel
            self.missed += int(missed)
