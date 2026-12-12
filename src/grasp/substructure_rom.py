"""Substructured POD basis of an object: METIS partition, every subdomain trained on its own, in parallel.

The object is split into ``n_parts`` subdomains (METIS on the element graph, :func:`partition`). The
nodes shared by two or more subdomains form the interface ``Γ``. The deformation is written as in
component mode synthesis (Craig-Bampton), with POD in place of the fixed-interface modes:

    u = Ψ P_Γ η + Σ_s E_s Φ_s q_s

* ``P_Γ`` (port modes): the six rigid traces and a few interface displacement shapes;
* ``Ψ`` (extension): in each subdomain the interior response to an interface displacement with no
  interior load, ``u_I = -K_II⁻¹ K_IΓ u_Γ`` (static condensation with the subdomain's own stiffness);
* ``Φ_s`` (interior modes): shapes of the "bubbles" of subdomain ``s``, its interior response with the
  interface held, ``b = K_II⁻¹ f_I``.

Both are trained on one library of grasp loads, built without any simulation of the whole object:

1. contact loads (in parallel, one job per subdomain, :func:`contact_loads`): the contact forces of the
   rigid flat Panda pads as the grasp places them (:func:`grasp_pads`: facing the jaw axis on either
   jaw-facing side, centres on a grid over the side, and the support plane under the bottom), sticking,
   unilateral, pressed at two depths, solved on the oversampled domain of the subdomain that owns the
   pad (the elements near its footprints, the rest held; the free body with inertia relief when that is
   the whole object) with the flexibility of the footprint nodes; besides the normal indentation, the two
   tangential (sticking) loads of the same contact patch. The two opposite pads of a squeeze are put
   together into one load (``pairs``);
2. global responses: the linear static responses of the free object (inertia relief, one factorisation of
   the reference stiffness) to the loads, each scaled to unit strain energy (tangential loads weighted
   down); for the nonlinear model also the second-order responses ``-K⁻¹ (f_int(u) - K u)`` of the
   physical-size responses ``u`` and of the leading training directions and their pairs (residual
   forces assembled from the subdomains, :func:`subdomain_residuals`);
3. bubbles (in parallel, :func:`subdomain_bubbles`): every load's bubble in every subdomain, with the
   energy Gram matrix of the bubbles and their POD in the energy norm;
4. ports: the POD of the interface traces of the global responses in the energy norm of their static
   extension (the Schur complement norm; its Gram matrix is ``Fᵀ U`` minus the bubble Gram matrices, so no
   extension of the traces is needed); the modes are shared out between the ports and the subdomains by
   their energies (largest first) up to ``assembled_modes`` in all: the energy split of Craig-Bampton is
   exact (the extension and the bubbles are orthogonal in the stiffness), so this choice minimises the
   training energy lost for the number of modes;
5. extension of the port modes (in parallel, :func:`subdomain_extension`) and assembly of the global
   basis (rigid motion removed, mass orthonormal); then a global compression to ``modes`` modes: the POD,
   in the energy norm, of the reduced (Galerkin) solutions of the training loads in that basis (cheap:
   the substructured basis is already a good basis of the loads, so few global modes suffice);
6. nonlinear model: the ECSW element set and weights of the whole object (:func:`ecsw_global`): one
   non-negative least squares problem over all elements for the reduced forces of the training states
   (their energy projections on the global basis, a random subsample), its columns computed per
   subdomain in parallel (:func:`ecsw_columns`). One global problem needs far fewer elements than one
   per subdomain (:func:`ecsw_subdomain`, ``settings={"ecsw": "subdomain"}``), which must match every
   reduced force component in every subdomain: on the rubber cylinder (r = 60) 316 elements instead
   of 739, with a smaller error of the grip compliance.

The global basis plugs into the same reduced model as the other bases.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

PARTS = 8  # subdomains
SETTINGS = {                # defaults of :func:`build_basis` (``settings`` overrides them)
    "modes": 120,           # at most this many deformation modes in all (ports and interiors, by energy)
    "nonlinear_modes": 60,  # the same for the nonlinear model (more modes: more ECSW elements, slower steps;
                            # fewer: the grip compliance of the rubber cylinder off by 5 to 8 % at 30 to 50 modes;
                            # the rubber box needs about 120 for 2 %, it is 8 % too stiff at 60)
    "assembled_modes": 600,  # modes of the substructured basis, compressed to ``modes`` (global POD; None: no compression)
    "energy": 1e-6,         # discarded training energy fraction
    "pad_spacing": 0.25,    # pad centre spacing along the up axis × the pad half size
    "pad_offsets": True,    # also pads half a pad off the middle along the finger axis
    "depths": (0.02, 0.05),  # pad indentation depths × the object width
    "oversample": 1.0,      # oversampled domain: elements within this × the larger pad half size of a footprint
    "pairs": "pair",        # training loads: "single" pads, "pair": squeezes (the two opposite pads together), "both"
    "shear": 0.25,          # tangential pad displacement × the indentation depth (size of the nonlinear states)
    "shear_weight": 0.3,    # weight of the tangential (sticking) pad loads against the normal ones
    "quadratic_modes": 10,  # nonlinear: second-order responses also of this many leading training directions and pairs
    "quadratic_amplitude": 0.04,  # their size (largest nodal displacement) × the object width
    "nonlinear_weight": 1.0,  # nonlinear: weight of the second-order responses (× their physical size)
    "ecsw": "global",       # nonlinear: one ECSW over the whole object ("global") or one per subdomain ("subdomain")
    "ecsw_rows": 6000,      # global ECSW: training rows (states × r) of the least squares problem
}
STAGES = ("partition", "contact loads", "global responses", "subdomains", "assembly", "ECSW")  # reported while the basis is built
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")


# ------------------------------------------------------------------ partition
def partition(tets: np.ndarray, n_parts: int) -> np.ndarray:
    """Subdomain of every element (METIS, dual graph of the corner nodes, faces shared)."""
    import pymetis

    mp = pymetis.part_mesh(int(n_parts), np.asarray(tets[:, :4]).tolist(), gtype=pymetis.GType.DUAL, ncommon=3)
    return np.asarray(mp.element_part, np.int64)


@dataclass
class Subdomain:
    elems: np.ndarray      # global element ids
    nodes: np.ndarray      # global node ids (sorted)
    tets: np.ndarray       # element nodes, local numbering
    iface: np.ndarray      # local ids of the interface nodes


def subdomains(tets: np.ndarray, part: np.ndarray) -> tuple[list[Subdomain], np.ndarray, np.ndarray]:
    """The subdomains of ``part``, the global interface node ids and the owner of every node (the lowest
    subdomain it belongs to)."""
    n_nodes = int(tets.max()) + 1
    owner = np.full(n_nodes, np.iinfo(np.int64).max)
    count = np.zeros(n_nodes, np.int64)
    subs = []
    for p in np.unique(part):
        el = np.flatnonzero(part == p)
        nodes = np.unique(tets[el])
        owner[nodes] = np.minimum(owner[nodes], p)
        count[nodes] += 1
        loc = -np.ones(n_nodes, np.int64)
        loc[nodes] = np.arange(nodes.size)
        subs.append(Subdomain(el, nodes, loc[tets[el]], np.zeros(0, np.int64)))
    is_iface = count > 1
    for s in subs:
        s.iface = np.flatnonzero(is_iface[s.nodes])
    return subs, np.flatnonzero(is_iface), owner


# ------------------------------------------------------------------ helpers
def make_solid(model: str, X, tets, material, formulation):
    if model == "linear":
        from ..fem.linear_solid import LinearElasticSolid

        return LinearElasticSolid(X, tets, material)
    from ..nonlinear.solid import HyperelasticSolid

    return HyperelasticSolid(X, tets, material, formulation)


def _dofs(nodes: np.ndarray) -> np.ndarray:
    return (3 * np.asarray(nodes, np.int64)[:, None] + np.arange(3)).reshape(-1)


class _Factor:
    """Sparse LU of a stiffness block over whole nodes (3 DOFs each, node-major) with a METIS nested
    dissection ordering of its node graph: less fill and a faster factorisation than SuperLU's own
    orderings on these compact meshes."""

    def __init__(self, A: sp.spmatrix) -> None:
        import pymetis

        A = A.tocsr()
        n = A.shape[0] // 3
        G = A[::3, ::3].tocsr()
        G.sort_indices()
        adj = [G.indices[G.indptr[i]:G.indptr[i + 1]] for i in range(n)]
        adj = [a[a != i].tolist() for i, a in enumerate(adj)]
        try:
            perm = np.asarray(pymetis.nested_dissection(adjacency=adj)[0], np.int64) if n > 1 else np.zeros(n, np.int64)
            self.p = _dofs(perm)
            self.lu = spla.splu(A[self.p][:, self.p].tocsc(), permc_spec="NATURAL", diag_pivot_thresh=0.0,
                                options=dict(SymmetricMode=True))
        except RuntimeError:  # a zero pivot in the given order: SuperLU's own ordering with pivoting
            self.p = np.arange(A.shape[0])
            self.lu = spla.splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A")

    def solve(self, b: np.ndarray, threads: int = 1) -> np.ndarray:
        """``A⁻¹ b``; many right-hand sides are split over ``threads`` threads (SuperLU releases the GIL)."""
        x = np.empty_like(b, dtype=float)
        bp = np.ascontiguousarray(b[self.p], dtype=float)
        if b.ndim == 1 or threads <= 1 or b.shape[1] < 2 * threads:
            x[self.p] = self.lu.solve(bp)
            return x
        from concurrent.futures import ThreadPoolExecutor

        cuts = np.linspace(0, b.shape[1], threads + 1).astype(int)
        with ThreadPoolExecutor(threads) as tp:
            parts = list(tp.map(lambda k: self.lu.solve(np.ascontiguousarray(bp[:, cuts[k]:cuts[k + 1]])), range(threads)))
        x[self.p] = np.concatenate(parts, axis=1)
        return x


def _rigid_modes(X: np.ndarray) -> np.ndarray:
    """The six rigid modes (3N, 6) about the centroid of ``X``."""
    d = X - X.mean(axis=0)
    R = np.zeros((len(X), 3, 6))
    R[:, :, :3] = np.eye(3)
    for k in range(3):
        R[:, :, 3 + k] = np.cross(np.eye(3)[k], d)
    return R.reshape(-1, 6)


def _lumped_mass(X, tets, density) -> np.ndarray:
    from .fem_dynamic import lumped_mass_t10

    x = X[tets[:, :4]]
    vol = np.abs(np.einsum("mi,mi->m", x[:, 1] - x[:, 0], np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]))) / 6.0
    return np.repeat(lumped_mass_t10(X, tets, density, vol), 3)


def _mass_orthonormal(Phi: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Mass-orthonormal basis of the span of ``Phi`` (``M``: lumped mass), numerically dependent columns
    dropped (eigenvalues of the mass Gram matrix, twice for full orthonormality)."""
    for k in range(2):
        lam, V = np.linalg.eigh(Phi.T @ (M[:, None] * Phi))
        keep = lam > (1e-12 if k == 0 else 1e-6) * lam[-1]
        Phi = Phi @ (V[:, keep] / np.sqrt(lam[keep]))
    return Phi


def _stiffness(model, X, tets, material, formulation) -> sp.csr_matrix:
    solid = make_solid(model, X, tets, material, formulation)
    return solid.assemble(np.zeros(solid.n_dof), tangent=True)[2].tocsr()


def _pod(gram: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues (descending, the numerically zero ones dropped) and eigenvectors of a Gram matrix."""
    lam, V = np.linalg.eigh(0.5 * (gram + gram.T))
    lam, V = lam[::-1], V[:, ::-1]
    keep = lam > 1e-12 * max(lam[0], 1e-300) if lam.size else np.zeros(0, bool)
    return lam[keep], V[:, keep]


# ------------------------------------------------------------------ pass 1: contact loads
def grasp_pads(X, cand_nodes, frame, pad_half, spacing: float, offsets: bool = True) -> list[dict]:
    """The training pads, as the grasp places them: the Panda pad (half sizes ``pad_half`` along the finger
    and up axes) facing the jaw axis on either jaw-facing side, its centre on a grid over the side (up axis:
    from half a pad below the bottom to half a pad above the top, ``spacing`` × the pad half size apart;
    finger axis: the middle and, ``offsets`` and when the side is wider than the pad, half a pad either
    way), and the support plane under the whole bottom. ``frame`` (3, 3): columns the finger, jaw and up
    axes. Each pad: ``foot`` (global ids of the candidate nodes under it), ``hgt`` (their height along the
    outward pad normal ``n``), the tangents ``t1``, ``t2``, ``node`` (the footprint node nearest the pad
    centre, whose subdomain trains the pad) and ``pair`` (the same for the two pads of a squeeze)."""
    ax = [np.asarray(frame[:, k], float) for k in range(3)]
    hx, hz = pad_half
    d = X[cand_nodes] - X.mean(axis=0)
    c0, c1, c2 = d @ ax[0], d @ ax[1], d @ ax[2]
    side_p = c1 >= 0.6 * np.abs(c1).max()
    side_m = c1 <= -0.6 * np.abs(c1).max()
    bottom = (c2 <= -0.6 * np.abs(c2).max()) & ~side_p & ~side_m
    pads, seen = [], set()
    for side, sg in ((side_p, 1.0), (side_m, -1.0)):
        if not side.any():
            continue
        zs, xs = c2[side], c0[side]
        z_lo, z_hi = zs.min() + 0.5 * hz, zs.max() - 0.5 * hz
        zc = (np.linspace(z_lo, z_hi, max(2, int(np.ceil((z_hi - z_lo) / (spacing * hz))) + 1)) if z_hi > z_lo
              else [0.5 * (zs.min() + zs.max())])
        xc = [0.0, -0.5 * hx, 0.5 * hx] if offsets and (xs.max() - xs.min()) > 2.0 * hx else [0.0]
        n = sg * ax[1]
        for iz, z0 in enumerate(zc):
            for ix, x0 in enumerate(xc):
                sel = side & (np.abs(c0 - x0) <= hx) & (np.abs(c2 - z0) <= hz)
                key = np.flatnonzero(sel).tobytes()
                if not sel.any() or key in seen:
                    continue
                seen.add(key)
                hgt = sg * c1[sel]
                ctr = np.array([x0, sg * hgt.max(), z0])
                near = np.argmin((c0[sel] - x0) ** 2 + (c2[sel] - z0) ** 2)
                pads.append({"foot": cand_nodes[sel], "hgt": hgt, "n": n, "t1": ax[0], "t2": ax[2],
                             "node": int(cand_nodes[sel][near]), "center": ctr, "pair": ("side", iz, ix)})
    if bottom.any():
        hgt = -c2[bottom]
        near = np.argmin(c0[bottom] ** 2 + c1[bottom] ** 2)
        pads.append({"foot": cand_nodes[bottom], "hgt": hgt, "n": -ax[2], "t1": ax[0], "t2": ax[1],
                     "node": int(cand_nodes[bottom][near]), "center": np.array([0.0, 0.0, -hgt.max()]),
                     "pair": ("bottom",)})
    return pads


def oversampled_domain(X, tets, foot: np.ndarray, margin: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Oversampled domain of a set of pad footprints (node ids ``foot``): the elements whose nodes are all
    within ``margin`` of a footprint node. Returns ``(elements, nodes, outer)``: its element and node ids
    and its outer boundary (nodes it shares with the other elements, held in the contact solves; empty:
    the whole object)."""
    from scipy.spatial import cKDTree

    near = np.isfinite(cKDTree(X[foot]).query(X, distance_upper_bound=margin)[0])
    inside = near[tets].all(axis=1)
    el = np.flatnonzero(inside)
    nodes = np.unique(tets[el])
    outer = np.intersect1d(nodes, np.unique(tets[~inside])) if (~inside).any() else np.zeros(0, np.int64)
    return el, nodes, outer


def contact_loads(job: dict) -> dict:
    """First pass for one subdomain (worker process): the contact forces of the rigid flat pads the
    subdomain trains (:func:`grasp_pads`), pressed on its oversampled domain ``O`` at the indentation
    ``depths``, sticking, unilateral (pulling nodes released, penetrating ones added), and the two
    tangential loads of the same contact patch, from the flexibility of the footprint nodes (one
    factorisation of ``O``, its outer boundary held; with no outer boundary the free body with inertia
    relief). Returns the loads as ``(node ids, forces (k, 3), (pad id, depth index, component))`` with global
    node ids, component 0: normal, 1, 2: tangential."""
    t0 = time.perf_counter()
    cfg = job["cfg"]
    X, tets, outer = job["X_O"], job["tets_O"], job["outer_O"]
    N = len(X)
    K = _stiffness(job["model"], X, tets, job["material"], job["formulation"])
    free_n = np.setdiff1d(np.arange(N), outer)
    fr = _dofs(free_n)
    floating = outer.size == 0
    if floating:  # mass-proportional regularisation + rigid motion removed = inertia relief
        m = _lumped_mass(X, tets, job["material"].density)
        lu = _Factor(K + sp.diags(1e-6 * float(K.diagonal().mean()) * m / m.mean()))
        R = _rigid_modes(X)
        Pm = R.T * m
        RPm = np.linalg.solve(Pm @ R, Pm)
    else:
        lu = _Factor(K[fr][:, fr])
    pos = -np.ones(N, np.int64)
    pos[free_n] = np.arange(free_n.size)
    pads = []
    for p in job["pads"]:  # footprints in O numbering, held nodes left out
        ok = pos[p["foot"]] >= 0
        pads.append((p["foot"][ok], p["hgt"][ok], p["n"], p["t1"], p["t2"], p["id"]))
    # flexibility of all footprint nodes (blocks of columns)
    U_nodes = np.unique(np.concatenate([p[0] for p in pads])) if pads else np.zeros(0, np.int64)
    ud = _dofs(pos[U_nodes])
    G = np.empty((ud.size, ud.size))
    for k0 in range(0, ud.size, 256):
        E = np.zeros((fr.size, min(256, ud.size - k0)))
        E[ud[k0:k0 + 256], np.arange(E.shape[1])] = 1.0
        Z = lu.solve(E)
        if floating:
            Z = Z - R @ (RPm @ Z)
        G[:, k0:k0 + E.shape[1]] = Z[ud]
    G = 0.5 * (G + G.T)
    upos = -np.ones(N, np.int64)
    upos[U_nodes] = np.arange(U_nodes.size)
    loads, n_fail = [], 0
    width = job["width"]
    for foot, hgt, nv, t1, t2, pid in pads:
        if not foot.size:
            n_fail += 1
            continue
        fd = _dofs(upos[foot])
        for kd, depth in enumerate(cfg["depths"]):
            dep = depth * width
            gap = hgt - (hgt.max() - dep)  # > 0: the node starts inside the pad
            act = gap > 0.0
            f = None
            for _ in range(12):
                a = np.flatnonzero(act)
                ad = fd.reshape(-1, 3)[a].reshape(-1)
                ub = (-gap[a][:, None] * nv).reshape(-1)
                try:
                    f = np.linalg.solve(G[np.ix_(ad, ad)], ub).reshape(-1, 3)
                except np.linalg.LinAlgError:
                    f = None
                    break
                un = (G[np.ix_(fd, ad)] @ f.reshape(-1)).reshape(-1, 3) @ nv  # normal displacement of the footprint
                new = act.copy()
                new[a[(f @ nv) > 0.0]] = False  # pulling: released
                new[(~act) & (un > -gap + 1e-9 * dep)] = True  # penetrating the pad: added
                if (new == act).all() or not new.any():
                    break
                act = new
            if f is None or not a.size:  # ``a``, ``ad``: the patch of the last solution ``f``
                n_fail += 1
                continue
            Ga = G[np.ix_(ad, ad)]
            nodes = job["nodes_O"][foot[a]]
            loads.append((nodes, f, (pid, kd, 0)))
            for kt, t in enumerate((t1, t2), 1):  # tangential (sticking) loads of the same patch
                ft = np.linalg.solve(Ga, np.tile(cfg["shear"] * dep * t, a.size)).reshape(-1, 3)
                loads.append((nodes, ft, (pid, kd, kt)))
    return {"loads": loads, "n_failed": n_fail, "flex_nodes": int(U_nodes.size), "floating": bool(floating),
            "domain_nodes": int(N), "time_s": time.perf_counter() - t0}


# ------------------------------------------------------------------ passes 2-4: subdomains
def subdomain_residuals(job: dict) -> dict:
    """Nonlinear model (worker process): the subdomain's part of the residual forces ``f_int(u) - K u`` of
    the training displacements ``states`` (rows of the subdomain's nodes)."""
    from ..nonlinear.solid import InvertedElementError

    t0 = time.perf_counter()
    solid = make_solid("nonlinear", job["X_s"], job["tets_s"], job["material"], job["formulation"])
    K = solid.assemble(np.zeros(solid.n_dof), tangent=True)[2].tocsr()
    S = job["states"]
    out = np.zeros_like(S)
    n_fail = 0
    for k in range(S.shape[1]):
        try:
            out[:, k] = solid.assemble(S[:, k], tangent=False)[1] - K @ S[:, k]
        except InvertedElementError:  # this state gives no nonlinear load
            n_fail += 1
    return {"residuals": out, "n_failed": n_fail, "time_s": time.perf_counter() - t0}


def subdomain_bubbles(job: dict) -> dict:
    """Second pass for one subdomain (worker process): the bubbles ``B = K_II⁻¹ F_I`` of all training loads
    ``F`` (rows of the subdomain's nodes), their energy Gram matrix ``F_Iᵀ B`` and their POD in the energy
    norm (at most ``cap`` modes, each of unit energy, with their energies)."""
    t0 = time.perf_counter()
    K = _stiffness(job["model"], job["X_s"], job["tets_s"], job["material"], job["formulation"])
    inner = np.setdiff1d(np.arange(K.shape[0]), _dofs(job["iface_s"]))
    FI = job["F"][inner]
    B = _Factor(K[inner][:, inner]).solve(FI)
    gram = FI.T @ B
    mu, W = _pod(gram)
    k = min(job["cap"], mu.size)
    return {"gram": gram, "mu": mu[:k], "modes": B @ (W[:, :k] / np.sqrt(mu[:k])), "inner": inner,
            "time_s": time.perf_counter() - t0}


def subdomain_extension(job: dict) -> dict:
    """Third pass for one subdomain (worker process): the static extension ``Ψ_I = -K_II⁻¹ K_IΓ P`` of the
    port modes ``P`` (rows of the subdomain's interface)."""
    t0 = time.perf_counter()
    K = _stiffness(job["model"], job["X_s"], job["tets_s"], job["material"], job["formulation"])
    bd = _dofs(job["iface_s"])
    inner = np.setdiff1d(np.arange(K.shape[0]), bd)
    Psi = -_Factor(K[inner][:, inner]).solve(np.asarray(K[inner][:, bd] @ job["ports"]))
    return {"Psi_I": Psi, "time_s": time.perf_counter() - t0}


def ecsw_columns(job: dict) -> dict:
    """Global ECSW (worker process): the columns of the subdomain's elements in the ECSW training matrix,
    the reduced element forces ``c[k, :, e] = Φ_eᵀ f_e(Φ_e q_k)`` of the training coordinates ``Q`` (r, S)
    with the subdomain's rows ``Phi`` (3 n, r) of the global basis, and the states that invert none of its
    elements (``ok``)."""
    from ..nonlinear.solid import InvertedElementError

    t0 = time.perf_counter()
    solid = make_solid("nonlinear", job["X"], job["tets"], job["material"], job["formulation"])
    Phi_e = np.ascontiguousarray(job["Phi"][solid.dofs])  # (M_s, 30, r)
    Q = job["Q"]
    r, S = Q.shape
    c = np.zeros((S, r, solid.n_elements))
    ok = np.ones(S, bool)
    for k in range(S):
        try:
            _, fe, _ = solid.element_contributions(None, tangent=False, ue=Phi_e @ Q[:, k])
        except InvertedElementError:
            ok[k] = False
            continue
        c[k] = np.einsum("mar,ma->rm", Phi_e, fe)
    return {"c": c, "ok": ok, "time_s": time.perf_counter() - t0}


def nnls_active(G: np.ndarray, b: np.ndarray, tol: float, progress=None) -> tuple[np.ndarray, dict]:
    """Sparse non-negative ``ξ`` with ``‖G ξ - b‖ ≤ tol ‖b‖``: the Lawson-Hanson active set method of
    :func:`src.nonlinear.rom.nnls_tolerance` (same steps, same result), with the active columns kept
    in a block of their own, so each iteration reads the whole of ``G`` once (the gradient ``Gᵀ r``)
    instead of three times: the large global ECSW problem is bound by reading ``G``. ``progress(fraction)``:
    the residual reduction so far, ``log(‖r‖ / ‖b‖) / log(tol)``."""
    from scipy.linalg import cho_solve, solve_triangular

    from ..nonlinear.rom import _chol_delete

    m, n = G.shape
    x = np.zeros(n)
    idx: list[int] = []
    A = np.zeros((m, 64))  # the active columns of G, in the order of ``idx``
    L = np.zeros((0, 0))
    c = np.zeros(0)
    banned = np.zeros(n, dtype=bool)
    r = b.copy()
    nb = np.linalg.norm(b)
    it = 0
    col_norm2 = np.einsum("ij,ij->j", G, G)
    while np.linalg.norm(r) > tol * nb and len(idx) < n:
        wgrad = G.T @ r
        wgrad[idx] = -np.inf
        wgrad[banned] = -np.inf
        j = int(np.argmax(wgrad))
        if not np.isfinite(wgrad[j]) or wgrad[j] <= 0:
            break
        gj = G[:, j]
        k = len(idx)
        v = A[:, :k].T @ gj
        l = solve_triangular(L, v, lower=True) if k else np.zeros(0)
        d2 = col_norm2[j] - l @ l
        if d2 <= 1e-12 * col_norm2[j]:  # numerically dependent on the active columns
            banned[j] = True
            continue
        L2 = np.zeros((k + 1, k + 1))
        L2[:k, :k] = L
        L2[k, :k] = l
        L2[k, k] = np.sqrt(d2)
        L, c = L2, np.append(c, gj @ b)
        if k == A.shape[1]:
            A = np.concatenate([A, np.zeros_like(A)], axis=1)
        A[:, k] = gj
        idx.append(j)
        while True:
            it += 1
            z = cho_solve((L, True), c)
            xa = x[idx]
            if np.all(z > 0):
                x[idx] = z
                break
            neg = z <= 0
            alpha = np.min(xa[neg] / (xa[neg] - z[neg]))
            xa = xa + alpha * (z - xa)
            keep = xa > 1e-14 * max(1.0, xa.max(initial=0.0))
            for t in np.flatnonzero(~keep):
                x[idx[t]] = 0.0
            if not keep[-1] and len(idx) and xa[-1] <= 0 and k == len(idx) - 1:
                banned[idx[-1]] = True
            x[np.asarray(idx)[keep]] = xa[keep]
            for t in np.flatnonzero(~keep)[::-1]:
                L = _chol_delete(L, int(t))
            A[:, :int(keep.sum())] = A[:, :len(idx)][:, keep]
            idx = [ii for ii, kk in zip(idx, keep) if kk]
            c = c[keep]
        r = b - A[:, :len(idx)] @ x[idx]
        if progress is not None:
            progress(float(np.clip(np.log(max(np.linalg.norm(r) / nb, 1e-300)) / np.log(tol), 0.0, 1.0)))
    return x, {"rel_residual": float(np.linalg.norm(r) / nb), "iterations": it, "n_elements": int((x > 0).sum())}


def ecsw_global(pool, subs, common, X, Phi, K, states, tol, rows, report) -> tuple[tuple, dict]:
    """ECSW elements and weights of the whole object for the global basis ``Phi``: one non-negative least
    squares problem on the reduced forces of all elements, its columns computed per subdomain in
    parallel (:func:`ecsw_columns`). Training coordinates: the energy (Galerkin) projections
    ``q = K_r⁻¹ Φᵀ K u`` of the training states ``states`` (as many as fit in ``rows`` rows, a random
    subsample), the states that invert an element left out."""
    t0 = time.perf_counter()
    r = Phi.shape[1]
    Kr = Phi.T @ (K @ Phi)
    Q = np.linalg.solve(0.5 * (Kr + Kr.T), Phi.T @ (K @ states))
    S = Q.shape[1]
    n = int(min(S, max(1, int(rows) // r)))
    pick = np.sort(np.random.default_rng(0).choice(S, n, replace=False)) if n < S else np.arange(S)
    jobs = [{**common, "X": X[s.nodes], "tets": s.tets, "Phi": Phi[_dofs(s.nodes)], "Q": Q[:, pick]} for s in subs]
    res = _map(pool, ecsw_columns, jobs, lambda f: report(0.5 * f))
    ok = np.logical_and.reduce([o["ok"] for o in res])
    if not ok.any():
        raise RuntimeError("ECSW: every training state inverts an element in the global basis")
    C = np.concatenate([o["c"][ok] for o in res], axis=2)  # (S', r, M), elements in subdomain order
    del res
    b = C.sum(axis=2)
    G = (C / np.maximum(np.linalg.norm(b, axis=1), 1e-300)[:, None, None]).reshape(-1, C.shape[2])
    del C
    t1 = time.perf_counter()
    xi, info = nnls_active(G, G.sum(axis=1), tol, lambda f: report(0.5 + 0.5 * f))
    report(1.0)
    el = np.concatenate([s.elems for s in subs])
    keep = np.flatnonzero(xi > 0)
    order = np.argsort(el[keep])
    info.update({"tol": tol, "n_training": int(ok.sum()), "dropped_states": int((~ok).sum()),
                 "time_matrix_s": t1 - t0, "time_nnls_s": time.perf_counter() - t1})
    return (el[keep][order], xi[keep][order]), info


def ecsw_subdomain(job: dict) -> dict:
    """ECSW elements (local ids) and weights of one subdomain for the global basis rows ``Phi`` (3 n, r),
    trained on the subdomain's own states (runs in a worker process)."""
    from ..nonlinear.rom import ecsw_reduce
    from ..nonlinear.solid import InvertedElementError

    solid = make_solid("nonlinear", job["X"], job["tets"], job["material"], job["formulation"])
    Phi = job["Phi"]
    Q = np.linalg.lstsq(Phi, job["states"], rcond=None)[0]
    ok = np.ones(Q.shape[1], bool)
    for k in range(Q.shape[1]):  # projected states that invert an element are left out
        try:
            solid.element_contributions(Phi @ Q[:, k], tangent=False)
        except InvertedElementError:
            ok[k] = False
    E, w, info = ecsw_reduce(solid, Phi, Q[:, ok], job["tol"])
    info["dropped_states"] = int((~ok).sum())
    return {"elements": E, "weights": w, "info": info}


# ------------------------------------------------------------------ the whole basis
def _map(pool, fn, jobs, progress) -> list:
    """``fn`` over ``jobs`` in ``pool``, results in order; ``progress(fraction done)`` as they finish."""
    futs = {pool.submit(fn, j): i for i, j in enumerate(jobs)}
    out = [None] * len(jobs)
    for done, f in enumerate(as_completed(futs), 1):
        out[futs[f]] = f.result()
        progress(done / len(jobs))
    return out


def allocate(port_energy: np.ndarray, sub_energy: list, n_modes: int, energy: float) -> tuple[int, list]:
    """Numbers of port modes and of interior modes per subdomain: the largest energies first (all of them
    on the same training loads), at most ``n_modes`` in all, until the discarded fraction of the total
    is below ``energy``."""
    tags = np.concatenate([np.full(port_energy.size, -1)] + [np.full(e.size, i) for i, e in enumerate(sub_energy)])
    vals = np.concatenate([port_energy] + list(sub_energy))
    order = np.argsort(-vals, kind="stable")
    total = max(vals.sum(), 1e-300)
    left = total - np.cumsum(vals[order])
    n = int(min(n_modes, np.searchsorted(-left, -energy * total) + 1, vals.size))
    pick = tags[order[:n]]
    return int((pick == -1).sum()), [int((pick == i).sum()) for i in range(len(sub_energy))]


def build_basis(model, X, tets, material, formulation, K, M, R6, cand_nodes, frame, pad_half, width, n_parts=PARTS,
                processes=None, ecsw_tol=3e-2, report=None, settings=None) -> tuple[np.ndarray, dict, tuple | None]:
    """Substructured POD basis ``Φ`` (3N, r) (rigid motion removed, mass orthonormal), info, and for the
    nonlinear model the ECSW ``(elements, weights)`` (``ecsw_tol`` None: none). ``K``: reference (rest)
    stiffness of the object, ``M``: lumped mass (3N,), ``R6``: rigid modes; ``cand_nodes``: the surface nodes the pads (jaw-facing
    sides) or the support (bottom) can touch; ``frame`` (3, 3): columns the grasp finger, jaw and up axes;
    ``pad_half``: the pad half sizes; ``width``: the object width; ``report(stage, fraction)``: progress;
    ``settings``: overrides of :data:`SETTINGS`."""
    if int(n_parts) < 2:
        raise ValueError("the substructured basis needs at least two subdomains")
    rep = report or (lambda *a: None)
    cfg = {**SETTINGS, **(settings or {})}
    linear = model == "linear"
    if cfg["ecsw"] not in ("global", "subdomain"):
        raise ValueError(f"unknown ECSW mode {cfg['ecsw']!r} (global or subdomain)")
    if not linear and "modes" not in (settings or {}):
        cfg["modes"] = cfg["nonlinear_modes"]
    t = {"start": time.perf_counter()}
    rep("partition", None)
    part = partition(tets, n_parts)
    subs, iface, owner = subdomains(tets, part)
    N3 = 3 * len(X)
    # the training pads, each trained by the subdomain owning the footprint node nearest its centre
    pads = grasp_pads(X, cand_nodes, frame, pad_half, cfg["pad_spacing"], cfg["pad_offsets"])
    margin = cfg["oversample"] * float(max(pad_half))
    pjobs = []
    for i in range(len(subs)):
        mine = [{**p, "id": k} for k, p in enumerate(pads) if owner[p["node"]] == i]
        if not mine:
            continue
        el, nodes, outer = oversampled_domain(X, tets, np.concatenate([p["foot"] for p in mine]), margin)
        loc = -np.ones(len(X), np.int64)
        loc[nodes] = np.arange(nodes.size)
        pjobs.append({"model": model, "material": material, "formulation": formulation, "cfg": cfg, "width": width,
                      "X_O": X[nodes], "tets_O": loc[tets[el]], "outer_O": loc[outer], "nodes_O": nodes,
                      "pads": [{**p, "foot": loc[p["foot"]]} for p in mine]})
    t["partition"] = time.perf_counter()
    import multiprocessing as mp

    common = {"model": model, "material": material, "formulation": formulation}
    procs = processes or max(1, min(len(subs), (os.cpu_count() or 2) - 2))
    # one BLAS thread per worker would leave cores idle with few subdomains, all cores per worker
    # oversubscribes the machine: the workers share the cores
    threads = str(max(1, ((os.cpu_count() or 2) - 1) // procs))
    saved = {k: os.environ.get(k) for k in _THREAD_VARS}
    os.environ.update({k: threads for k in _THREAD_VARS})
    try:
        with ProcessPoolExecutor(procs, mp_context=mp.get_context("spawn")) as pool:
            rep("contact loads", 0.0)
            first = _map(pool, contact_loads, pjobs, lambda f: rep("contact loads", f))
            t["contact loads"] = time.perf_counter()
            # global responses of the free object (inertia relief), one factorisation
            rep("global responses", None)
            loads = [ld for o in first for ld in o["loads"]]
            # one column per load ("single"), per squeeze (the two pads of a pair together, "pair") or both
            col, sq = {}, {}
            for nodes, f, (pid, kd, kc) in loads:
                if cfg["pairs"] in ("single", "both"):
                    col[(pid, kd, kc)] = [(nodes, f)]
                if cfg["pairs"] in ("pair", "both"):
                    sq.setdefault((pads[pid]["pair"], kd, kc), []).append((nodes, f))
            col.update({k: v for k, v in sq.items() if len(v) > 1 or cfg["pairs"] == "pair"})  # "both": no repeats
            F = np.zeros((N3, len(col)))
            for k, parts_k in enumerate(col.values()):
                for nodes, f in parts_k:
                    F[_dofs(nodes), k] += f.reshape(-1)
            kind = np.array([int(key[2] > 0) for key in col])
            Mr = M[:, None] * R6
            equil = lambda A: A - Mr @ np.linalg.solve(R6.T @ Mr, R6.T @ A)
            Pm = R6.T * M
            rigid_out = lambda U: U - R6 @ np.linalg.solve(Pm @ R6, Pm @ U)
            lu = _Factor(K + sp.diags(1e-6 * float(K.diagonal().mean()) * M / M.mean()))
            F = equil(F)
            U = rigid_out(lu.solve(F, procs))
            e = np.einsum("ij,ij->j", F, U)
            scale = np.where(kind == 1, np.sqrt(cfg["shear_weight"]), 1.0) / np.sqrt(np.maximum(e, 1e-300))
            states = U  # physical size (ECSW training, nonlinear residuals)
            n_res_fail = 0
            if not linear:  # second-order responses: residual forces assembled from the subdomains
                # of the physical-size responses and of the leading training directions and their pairs
                D = np.zeros((N3, 0))
                if cfg["quadratic_modes"]:
                    lamg, Vg = _pod((F * scale).T @ (U * scale))
                    k = int(min(cfg["quadratic_modes"], lamg.size))
                    D = (U * scale) @ (Vg[:, :k] / np.sqrt(lamg[:k]))
                    D *= cfg["quadratic_amplitude"] * width / np.linalg.norm(D.reshape(-1, 3, k), axis=1).max(axis=0)
                ij = [(i, i) for i in range(D.shape[1])] + [(i, j) for i in range(D.shape[1]) for j in range(i + 1, D.shape[1])]
                Sd = np.stack([D[:, i] if i == j else (D[:, i] + D[:, j]) / np.sqrt(2.0) for i, j in ij], axis=1) if ij else np.zeros((N3, 0))
                Sq = np.concatenate([U, Sd], axis=1)
                rj = [{**common, "X_s": X[s.nodes], "tets_s": s.tets, "states": Sq[_dofs(s.nodes)]} for s in subs]
                res = _map(pool, subdomain_residuals, rj, lambda f: None)
                Rn = np.zeros_like(Sq)
                for s, o in zip(subs, res):
                    Rn[_dofs(s.nodes)] += o["residuals"]
                n_res_fail = int(sum(o["n_failed"] for o in res))
                Fn = equil(-Rn)
                Un = rigid_out(lu.solve(Fn, procs))
                states = np.concatenate([U, Sq + Un], axis=1)
                # weights: the per-load ones as their linear response; the directions' as a unit-energy state
                ed = np.einsum("ij,ij->j", (K @ Sd), Sd) if Sd.shape[1] else np.zeros(0)
                w = np.sqrt(cfg["nonlinear_weight"]) * np.concatenate([scale, 1.0 / np.sqrt(np.maximum(ed, 1e-300))])
                F = np.concatenate([F * scale, Fn * w], axis=1)
                U = np.concatenate([U * scale, Un * w], axis=1)
            else:
                F, U = F * scale, U * scale
            del lu
            t["global responses"] = time.perf_counter()
            # bubbles and their energy POD per subdomain
            rep("subdomains", 0.0)
            n_sub = int(max(cfg["modes"], cfg["assembled_modes"] or 0))  # modes of the substructured basis
            cap = n_sub
            bj = [{**common, "X_s": X[s.nodes], "tets_s": s.tets, "iface_s": s.iface, "F": F[_dofs(s.nodes)],
                   "cap": cap} for s in subs]
            bub = _map(pool, subdomain_bubbles, bj, lambda f: rep("subdomains", 0.5 * f))
            # ports: energy POD of the interface traces (Schur norm), modes shared out by energy
            C = F.T @ U - sum(o["gram"] for o in bub)
            lam, V = _pod(C)
            n_port, n_int = allocate(lam, [o["mu"] for o in bub], n_sub, float(cfg["energy"]))
            bd = _dofs(iface)
            Qr, _ = np.linalg.qr(R6[bd])
            P = np.concatenate([Qr, U[bd] @ (V[:, :n_port] / np.sqrt(lam[:n_port]))], axis=1)
            gi = -np.ones(len(X), np.int64)
            gi[iface] = np.arange(iface.size)
            rows = [_dofs(gi[s.nodes[s.iface]]) for s in subs]
            ej = [{**common, "X_s": X[s.nodes], "tets_s": s.tets, "iface_s": s.iface, "ports": P[r]}
                  for s, r in zip(subs, rows)]
            ext = _map(pool, subdomain_extension, ej, lambda f: rep("subdomains", 0.5 + 0.5 * f))
            t["subdomains"] = time.perf_counter()
            rep("assembly", None)
            ports = np.zeros((N3, P.shape[1]))
            ports[bd] = P
            cols = [ports]
            for s, o, x, k in zip(subs, bub, ext, n_int):
                gd = _dofs(s.nodes)[o["inner"]]
                ports[gd] = x["Psi_I"]
                B = np.zeros((N3, k))
                B[gd] = o["modes"][:, :k]
                cols.append(B)
            Phi = _mass_orthonormal(rigid_out(np.concatenate(cols, axis=1)), M)  # rigid-free
            if Phi.shape[1] > cfg["modes"]:  # global compression: energy POD of the training loads' reduced solutions
                Kr = Phi.T @ (K @ Phi)
                L = np.linalg.cholesky(0.5 * (Kr + Kr.T))
                Y = np.linalg.solve(L, Phi.T @ F)  # = Lᵀ q, q the reduced solution of each load
                W, _, _ = np.linalg.svd(Y, full_matrices=False)
                Phi = _mass_orthonormal(Phi @ np.linalg.solve(L.T, W[:, :int(cfg["modes"])]), M)
            t["assembly"] = time.perf_counter()
            ecsw = None
            info_e = None
            if not linear and ecsw_tol is not None and cfg["ecsw"] == "global":
                rep("ECSW", 0.0)
                ecsw, info_e = ecsw_global(pool, subs, common, X, Phi, K, states, ecsw_tol, cfg["ecsw_rows"],
                                           lambda f: rep("ECSW", f))
                t["ECSW"] = time.perf_counter()
            elif not linear and ecsw_tol is not None:
                rep("ECSW", 0.0)
                ej = [{**common, "X": X[s.nodes], "tets": s.tets, "Phi": Phi[_dofs(s.nodes)],
                       "states": states[_dofs(s.nodes)], "tol": ecsw_tol} for s in subs]
                res = _map(pool, ecsw_subdomain, ej, lambda f: rep("ECSW", f))
                E = np.concatenate([s.elems[r["elements"]] for s, r in zip(subs, res)])
                w = np.concatenate([r["weights"] for r in res])
                ecsw = (E, w)
                info_e = [r["info"] for r in res]
                t["ECSW"] = time.perf_counter()
    finally:
        for k, v in saved.items():  # the workers are gone: this process's settings back
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    stages = list(t)
    times = {k: round(t[k] - t[stages[i - 1]], 2) for i, k in enumerate(stages) if i}
    total = float(np.trace(F.T @ U))
    kept = float(lam[:n_port].sum() + sum(o["mu"][:k].sum() for o, k in zip(bub, n_int)))
    info = {"method": "substructured POD", "parts": int(len(subs)), "interface_nodes": int(iface.size),
            "pads": int(len(pads)), "loads": int(F.shape[1]), "port_modes": int(n_port),
            "interior_modes": [int(k) for k in n_int], "training_energy": kept / max(total, 1e-300),
            "failed_solves": int(sum(o["n_failed"] for o in first)) + n_res_fail, "modes": int(Phi.shape[1]),
            "oversampled_nodes": [o["domain_nodes"] for o in first], "time_s": times,
            "ecsw_elements": None if ecsw is None else int(len(ecsw[0])), "ecsw": info_e}
    return Phi, info, ecsw
