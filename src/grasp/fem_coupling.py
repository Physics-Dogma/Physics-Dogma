"""Interface of a dynamic FEM object (:class:`~src.grasp.fem_dynamic.DynamicFEMObject`) for the two-way
coupling with the dynamic Panda: pad wrenches, their tangent with respect to the pad motion, state rollback.

**Pad wrench.** The force of pad ``k`` on the object over a step is the contact force of the object's backward
Euler residual at the converged end state: penalty, friction and the optional tangential
dashpot (which acts on the rate ``(x1 - x0) / dt``), evaluated with the contact history
of the step start (the one the residual used) and the step's committed and target face poses. The pads' faces
are evaluated one at a time (the other faces moved out of reach), which gives per pad the nodal forces ``f_k``
(3 n_loc), the force ``W_k = sum_i f_k,i``, the moment about the pad centre ``M_k = sum_i (x_i - c_k) x f_k,i``
(exact for the isoparametric quadrature) and the element blocks of the contact tangent ``K_k = df_k/du``.

**Interface tangent (Schur complement).** The step residual ``R(D; c) = 0`` of the object depends on the pad
positions ``c`` through the contact: a pad translated by ``delta`` acts like the object points translated by
``-delta`` relative to it, so ``df_k/d delta_k = -K_k E`` (``E`` the nodal translation). With the object Jacobian
``T = dR/dD`` (reduced: ``(1/h^2 + a/h) M_r + (b/h + 1) K_r - B_c^T K_c B_c``; full models: the factorised
operator with the contact correction, or GMRES for the nonlinear model) and ``R = ... - B_c^T f``,

    dD/d delta_j = -T^-1 B_c^T K_j E,      S_kj = dW_k/d delta_j = E^T K_k B_c dD/d delta_j - delta_kj E^T K_k E,

the condensed (dynamic) stiffness of the object seen by the pads: the contact springs in series with the object's
inertia ``M / h^2``, damping and elasticity. A 1-D check: a free mass ``m`` on a penalty ``e`` gives
``S = e (m/h^2) / (m/h^2 + e)``. ``S`` is the exact derivative of the end-of-step pad force with respect to the
end-of-step pad position (contact history held), the linearisation the arm step needs.

Rotations of the pads are not in ``S``: their stiffness against the wrist inertia is small (``k a^2 dt^2 / I``
below 1e-3 for a 5 mm contact patch on a 1e7 N/m stiff plastic object at 1 ms), so the pad moments are exchanged
explicitly.
"""

from __future__ import annotations

import copy

import numpy as np
import scipy.sparse as sp

_T6 = np.tile(np.eye(3), (6, 1))  # (18, 3): a translation of the six nodes of a tri6 face


def snapshot(obj) -> dict:
    """Everything a control step of ``obj`` changes (state, velocity, frame, contact history, statistics)."""
    c = obj.contact
    s = {"z": obj.z.copy(), "frame_Q": getattr(obj, "frame_Q", np.eye(3)).copy(),
         "frame_p": np.array(getattr(obj, "frame_p", np.zeros(3)), float).copy(),
         "contact": c.snapshot(), "sel": None if c.sel is None else np.array(c.sel), "missed": c.missed,
         "h_cap": obj._h_cap, "h_ref": obj._h_ref, "in_impact": obj._in_impact,
         "D_prev": None if obj._D_prev is None else obj._D_prev.copy(), "h_prev": obj._h_prev,
         "state": obj.state, "stats": copy.deepcopy(obj.stats), "dyn_stats": copy.deepcopy(obj.dyn_stats),
         "rigid_P": obj._rigid_P}
    if obj.reduced:
        s["vr"], s["ar"] = obj.vr.copy(), obj.ar.copy()
    else:
        s["v"], s["a"] = obj.v.copy(), obj.a.copy()
    return s


def snapshot_light(obj) -> dict:
    """:func:`snapshot` without copies of the contact history arrays (for the native deferred step, which leaves the
    history unchanged until it is accepted, see :meth:`~src.native_fem.accelerate.ReducedAccelerator.step_pending`)."""
    c = obj.contact
    s = {"z": obj.z.copy(), "frame_Q": getattr(obj, "frame_Q", np.eye(3)).copy(),
         "frame_p": np.array(getattr(obj, "frame_p", np.zeros(3)), float).copy(),
         "contact": {"faces": list(c.faces), "targets": list(c.targets)}, "sel": None if c.sel is None else np.array(c.sel),
         "missed": c.missed, "h_cap": obj._h_cap, "h_ref": obj._h_ref, "in_impact": obj._in_impact,
         "D_prev": None if obj._D_prev is None else obj._D_prev.copy(), "h_prev": obj._h_prev,
         "state": obj.state, "stats": dict(obj.stats), "dyn_stats": dict(obj.dyn_stats),   # (numbers only)
         "rigid_P": obj._rigid_P, "light": True}
    s["vr"], s["ar"] = obj.vr.copy(), obj.ar.copy()
    return s


def restore_light(obj, s: dict, history: dict | None = None) -> None:
    """Undo to a :func:`snapshot_light`; ``history``: contact history arrays to write back in place (the arrays the
    native step holds stay the same objects)."""
    obj.z = s["z"].copy()
    obj.vr, obj.ar = s["vr"].copy(), s["ar"].copy()
    if getattr(obj, "floating", False):
        obj.frame_Q, obj.frame_p = s["frame_Q"].copy(), s["frame_p"].copy()
        obj._set_gravity()
    c = obj.contact
    if history is not None:
        for key, arrs in history.items():
            for dst, src in zip(getattr(c, key), arrs):
                np.copyto(dst, src)
    c.faces, c.targets = list(s["contact"]["faces"]), list(s["contact"]["targets"])
    c.sel = None if s["sel"] is None else np.array(s["sel"])
    c.missed = s["missed"]
    obj._h_cap, obj._h_ref, obj._in_impact = s["h_cap"], s["h_ref"], s["in_impact"]
    obj._D_prev = None if s["D_prev"] is None else s["D_prev"].copy()
    obj._h_prev = s["h_prev"]
    obj.state = s["state"]
    obj.stats, obj.dyn_stats = dict(s["stats"]), dict(s["dyn_stats"])
    obj._rigid_P = s["rigid_P"]


def restore(obj, s: dict) -> None:
    obj.z = s["z"].copy()
    if obj.reduced:
        obj.vr, obj.ar = s["vr"].copy(), s["ar"].copy()
    else:
        obj.v, obj.a = s["v"].copy(), s["a"].copy()
    if getattr(obj, "floating", False):
        obj.frame_Q, obj.frame_p = s["frame_Q"].copy(), s["frame_p"].copy()
        obj._set_gravity()
    c = obj.contact
    c.restore(s["contact"])
    c.sel = None if s["sel"] is None else np.array(s["sel"])
    c.missed = s["missed"]
    obj._h_cap, obj._h_ref, obj._in_impact = s["h_cap"], s["h_ref"], s["in_impact"]
    obj._D_prev = None if s["D_prev"] is None else s["D_prev"].copy()
    obj._h_prev = s["h_prev"]
    obj.state = s["state"]
    obj.stats, obj.dyn_stats = copy.deepcopy(s["stats"]), copy.deepcopy(s["dyn_stats"])
    obj._rigid_P = s["rigid_P"]


def _far(f):
    """The face moved 10 m back along its normal: no point of the object reaches it."""
    return f.moved(np.asarray(f.center, float) - 10.0 * np.asarray(f.normal, float), f.R)


def _eval_face(c, u_loc, k: int, h: float):
    """Contact of face ``k`` alone at the end of the step (load factor 1): nodal forces (3 n_loc,) and the element
    blocks ``(dofs, K_e)`` of its tangent."""
    faces, targets = c.faces, c.targets
    try:
        c.faces = [f if j == k else _far(f) for j, f in enumerate(faces)]
        c.targets = [f if j == k else _far(f) for j, f in enumerate(targets)]
        fl, blocks, _ = c.evaluate_local(u_loc, 1.0, True, blocks=True, h=h)
    finally:
        c.faces, c.targets = faces, targets
    return np.asarray(fl, float), blocks


def _eval_pads(c, u_loc, x, n_pads: int, h: float):
    """Nodal forces of each pad (load factor 1) from one evaluation with all pads and the other faces moved out of
    reach, split by pad: a node in contact with a pad lies on its plane, the pads hold the object from opposite
    sides, so each node with a force belongs to the nearest pad plane; the other pads add nothing to its sums (the
    kernel adds the contributions of the points in contact only), so the split equals the one-pad evaluations of
    :func:`_eval_face` exactly. (Element blocks are not returned: no tangent.)"""
    faces, targets = c.faces, c.targets
    try:
        c.faces = [f if j < n_pads else _far(f) for j, f in enumerate(faces)]
        c.targets = [f if j < n_pads else _far(f) for j, f in enumerate(targets)]
        fl, _, _ = c.evaluate_local(u_loc, 1.0, False, h=h)
    finally:
        c.faces, c.targets = faces, targets
    fl = np.asarray(fl, float).reshape(-1, 3)
    d = np.stack([np.abs((x - np.asarray(targets[k].center, float)) @ np.asarray(targets[k].normal, float))
                  for k in range(n_pads)])                                # (n_pads, n_local) distance to each pad plane
    own = np.argmin(d, axis=0)
    blocks = (np.zeros((0, 18), np.int64), np.zeros((0, 18, 18)))
    out = []
    for k in range(n_pads):
        fk = np.where((own == k)[:, None], fl, 0.0)
        out.append((fk.reshape(-1), blocks))
    return out


def _object_jacobian(obj, h: float, blocks_all: list):
    """``x -> T^-1 x`` for right-hand sides in the object coordinates (reduced) or global DOFs (full), and the map
    ``B_c`` (local contact DOFs from object coordinates): a dense matrix (reduced) or the local DOF index (full)."""
    cI, cV = 1.0 / h**2, 1.0 / h
    beta = obj._beta(h)
    obj._sch = obj._scheme(h, False)
    if obj.reduced:
        # B_c^T K_c B_c = sum_e B_e^T K_e B_e (the object's _reduced_contact_tangent) as one batched product and one
        # matrix product: G_e = K_e B_e, then [B_e]^T [G_e] over all faces stacked
        d_all = [b[0] for b in blocks_all if len(b[0])]
        if d_all:
            d = np.concatenate(d_all, axis=0)
            Ke = np.concatenate([np.asarray(b[1]).reshape(-1, 18, 18) for b in blocks_all if len(b[0])], axis=0)
            Be = obj.Bc[d]                                    # (n_f, 18, n_z)
            Ge = np.matmul(Ke, Be)
            nz = Be.shape[2]
            Kc = Be.reshape(-1, nz).T @ Ge.reshape(-1, nz)
        else:
            Kc = np.zeros_like(obj.Mr)
        if obj.model == "linear":
            T = (cI + obj.alpha * cV) * obj.Mr + (beta * cV + 1.0) * obj.Kr - Kc
        else:
            T = (cI + obj.alpha * cV) * obj.Mr + beta * cV * obj.Kd
            _, _, Kq = obj.rint.internal(obj.z[6:], True)
            T[6:, 6:] += Kq
            T = T - Kc
        return (lambda X: np.linalg.solve(T, X)), obj.Bc
    c = obj.contact
    ld = c.local_dofs
    n = obj.solid.n_dof
    rows, cols, vals = [], [], []
    for d, Ke in blocks_all:
        if len(d) == 0:
            continue
        g = ld[d]  # (n_f, 18) global DOFs
        rows.append(np.repeat(g[:, :, None], 18, axis=2).reshape(-1))
        cols.append(np.repeat(g[:, None, :], 18, axis=1).reshape(-1))
        vals.append(np.asarray(Ke).reshape(-1))
    Kc = (sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
          if vals else sp.csr_matrix((n, n)))
    if obj.model == "linear":
        op = obj._op(h)
        return (lambda X: np.column_stack([op.solve(X[:, j], Kc) for j in range(X.shape[1])])), ld
    _, _, K_t = obj.solid.assemble(obj.z, tangent=True)
    if obj._rigid_P is None:
        obj._rigid_P = obj._rigid_projection(obj.z)
    return (lambda X: np.column_stack([obj._solve_nonlinear(h, -X[:, j], (K_t, Kc)) for j in range(X.shape[1])])), ld


def pad_interface(obj, faces_old_world: list, faces_new_world: list, pre: dict, h: float, n_pads: int = 2,
                  tangent: bool = True) -> dict:
    """Wrench of each pad on the object over the step just taken and its tangent (see the module docstring).

    ``faces_old_world`` / ``faces_new_world``: all contact faces of the object (pads first, then the table, the
    support) at the start and at the end of the step, world frame; ``pre``: :func:`snapshot` taken before the step;
    ``h``: the step. Returns ``W`` (n_pads, 3) forces on the object [N], ``M`` (n_pads, 3) moments about the pad
    centres [N m], ``c`` (n_pads, 3) pad centres, all world; ``S`` (3 n_pads, 3 n_pads) ``dW/dc`` [N/m] (world)."""
    c = obj.contact
    keys = ("anchor", "state", "gap0", "vimp", "sprev")
    post = {k: getattr(c, k) for k in keys if hasattr(c, k)}   # references: the evaluation only reads the history
    post_faces, post_targets = c.faces, c.targets
    Q = obj.frame_Q if getattr(obj, "floating", False) else np.eye(3)
    # faces without contact points at the end of the step (the object's own count) give no force and no tangent
    names = [f.name for f in post_faces]
    forces = getattr(obj.state, "forces", {})
    # (the pads always: the object's reported state can be up to one control step old, see light_finish)
    active = [k < n_pads or (forces[nm].n_active > 0 if nm in forces else True) for k, nm in enumerate(names)]
    try:
        for k in post:   # contact history of the step start (the one the step's residual used)
            setattr(c, k, pre["contact"][k])
        c.faces = [obj._to_body(f) for f in faces_old_world]
        c.targets = [obj._to_body(f) for f in faces_new_world]
        u = np.asarray(obj._local_u(obj.z), float)
        x = c.X + u.reshape(-1, 3)
        n3 = 3 * c.n_local
        empty = (np.zeros(n3), (np.zeros((0, 18), np.int64), np.zeros((0, 18, 18))))
        if tangent:
            per = [_eval_face(c, u, k, h) if active[k] else empty for k in range(len(c.faces))]
        else:   # the pads' nodal forces only (the other faces' evaluations serve the tangent): one evaluation of both
            per = _eval_pads(c, u, x, n_pads, h)
        out = {"W": np.zeros((n_pads, 3)), "M": np.zeros((n_pads, 3)), "c": np.zeros((n_pads, 3)),
               "n_active": [int(a) for a in active]}
        for k in range(n_pads):
            fk = per[k][0].reshape(-1, 3)
            ck = np.asarray(c.targets[k].center, float)
            out["W"][k] = Q @ fk.sum(axis=0)
            out["M"][k] = Q @ np.cross(x - ck, fk).sum(axis=0)
            out["c"][k] = faces_new_world[k].center
        if not tangent:
            return out
        # K_k E (rows: the active local DOFs of pad k) and E^T K_k (its columns), on the DOFs of the active faces only
        G, H, A = [], [], []
        for k in range(n_pads):
            d, Ke = per[k][1]
            if len(d):
                act, inv = np.unique(d.reshape(-1), return_inverse=True)
                Ke = np.asarray(Ke).reshape(-1, 18, 18)
                Gk, Hk = np.zeros((act.size, 3)), np.zeros((act.size, 3))
                np.add.at(Gk, inv, (Ke @ _T6).reshape(-1, 3))
                np.add.at(Hk, inv, np.einsum("ia,fij->fja", _T6, Ke).reshape(-1, 3))
            else:
                act, Gk, Hk = np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros((0, 3))
            G.append(Gk)
            H.append(Hk.T)
            A.append(act)
        if not any(a.size for a in A):   # no pad in contact: S = 0
            out["S"] = np.zeros((3 * n_pads, 3 * n_pads))
            return out
        solve, Bc = _object_jacobian(obj, h, [p[1] for p in per])
        if obj.reduced:
            rhs = np.concatenate([Bc[A[k]].T @ G[k] for k in range(n_pads)], axis=1)   # (n_z, 3 n_pads)
            dD = -solve(rhs)
            out["dD"] = dD                                                             # object response (n_z, 3 n_pads)
            dU = [Bc[A[k]] @ dD for k in range(n_pads)]                                # at the active DOFs of pad k
        else:
            rhs = np.zeros((obj.solid.n_dof, 3 * n_pads))
            for k in range(n_pads):
                rhs[Bc[A[k]], 3 * k:3 * k + 3] = G[k]
            sol = -solve(rhs)
            dU = [sol[Bc[A[k]]] for k in range(n_pads)]
        S = np.zeros((3 * n_pads, 3 * n_pads))
        for k in range(n_pads):
            S[3 * k:3 * k + 3] = H[k] @ dU[k]
            # - E^T K_k E: the columns of E^T K_k summed over the nodes (DOF index mod 3 = direction)
            direct = np.zeros((3, 3))
            for a in range(3):
                direct[:, a] = H[k][:, A[k] % 3 == a].sum(axis=1)
            S[3 * k:3 * k + 3, 3 * k:3 * k + 3] -= direct
        Qb = np.kron(np.eye(n_pads), Q)
        out["S"] = Qb @ S @ Qb.T
        return out
    finally:
        for k, v in post.items():
            setattr(c, k, v)
        c.faces, c.targets = post_faces, post_targets
