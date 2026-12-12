// Native (C++) per-step physics of the FEM objects of src/grasp (fem_object.py, fem_dynamic.py).
//
// Ports of the Python reference implementation, formula by formula:
//   * Surface      : src/nonlinear/face_contact.py (FaceContact) and src/nonlinear/contact_kernels.py
//                    (penalty contact with a rounded-edge window and regularised Coulomb friction
//                    against moving rigid faces and an optional dashpot on the
//                    friction spring; evaluation, selection, commit of the contact history)
//   * Hyperelastic : src/nonlinear/solid.py + hyperelastic.py (T10 Total Lagrangian neo-Hookean,
//                    displacement and mean-dilatation formulations; element force / tangent, assembly)
//   * ReducedStepper : the reduced step of DynamicFEMObject (src/grasp/fem_dynamic.py): backward Euler,
//                      generalized-alpha impact substeps, impact substep control, air drag
//   * FullStepper    : the full-model step of DynamicFEMObject (factorised operator with a low-rank
//                      contact correction, GMRES for the nonlinear model)
// The Python code stays the reference and the fallback; tests compare both.
#pragma once

#include <Eigen/Dense>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace femn {

using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Vec = Eigen::VectorXd;

constexpr int NQ = 7;               // Dunavant points per tri6 face
constexpr double SLIP_TOL = 1e-8;   // face_contact.SLIP_TOL
constexpr double V_FLOOR = 0.1;     // face_contact.V_FLOOR: floor of the reference approach speed [m/s]
constexpr double V_IMPACT = 0.02;   // face_contact.V_IMPACT: approach speed of an impact [m/s]

struct InvertedElement : std::runtime_error {
    InvertedElement() : std::runtime_error("J <= 0 at a quadrature point") {}
};

// ------------------------------------------------------------------ rigid faces
// One rigid face during a step: committed pose (c0, R0), target pose (c1, R1), and the target's
// extents / penalties. R is row-major (R[3 i + j] = R_ij), columns e1, e2 and the inward normal n.
struct Face {
    double c0[3], R0[9], c1[3], R1[9];
    double half0, half1, band, depth, eps, epst, mu;
    bool finite;  // RigidFace.finite (either extent finite)
    double tau_t;        // FaceContact.tangential_damping_time [s] (dashpot on the stick spring, 0: none)
};
constexpr int FACE_PARAMS = 34;  // packed layout (see Face::unpack)

// Per-point contact history of one rigid face (FaceContact.anchor / state / gap0 / vimp / sprev):
// pointers to the full (F x 7 [x 3]) arrays, updated in place at commits
struct FaceHistory {
    double* anchor;  // F x 7 x 3, face-local friction anchors
    int8_t* state;   // F x 7, 0 off, 1 stick, 2 slip
    double* gap0;    // F x 7, gap at the committed state
    double* vimp;    // F x 7, approach speed at contact onset (0: unset)
    double* sprev;   // F x 7 x 3, face-local tangential spring at the committed state
};
Face unpack_face(const double* p);
std::vector<Face> unpack_faces(const double* p, int K);

// face_contact.interpolate_pose: linear centre, geodesic rotation (scipy Rotation conventions)
void interpolate_pose(const Face& f, double t, double c[3], double R[9]);

struct FaceInfo {
    double force[3] = {0, 0, 0};
    double normal[3] = {0, 0, 0};
    double max_pen = 0.0;
    int n_active = 0, n_slip = 0;
    // impact data (with h, else 0 / 0 / inf): summed normal penalty stiffness sum eps_N w dA of the active
    // points, active points with |delta_dot| > V_IMPACT, smallest time to contact g / delta_dot of the
    // points in front of the face (inside its extents) approaching faster than V_IMPACT
    double k_n = 0.0;
    int n_impact = 0;
    double t_hit = std::numeric_limits<double>::infinity();
    // moment of the contact tractions about the face's centre at the evaluation pose, sum_q w_q (x_q - c) x tau_q
    // (= sum_i (x_i - c) x f_i over the nodes, the isoparametric quadrature), with the force above the wrench of the face
    double moment[3] = {0, 0, 0};
};

// Contact tangent per quadrature point (instead of the element blocks): for every active point and rigid face,
// the point index NQ fi + q and w_q D (3 x 3, row-major, D = d tau / d x), so that K_c = sum_p N_p^T (w D)_p N_p
struct PointTangents {
    std::vector<int32_t> p;
    std::vector<double> D;
    std::vector<int8_t> k;  // the rigid face of each entry
    int cur_k = 0;          // (set by the caller of face_points)
    void clear() {
        p.clear();
        D.clear();
        k.clear();
    }
};

struct EvalResult {
    std::vector<double> fl;          // 3 n_local, contact force on the local nodes
    std::vector<int32_t> act;        // faces (global face ids) with an active point, increasing order of evaluation rows
    std::vector<double> Ke;          // |act| x 18 x 18 element tangents (tangent only)
    double energy = 0.0;
    std::vector<FaceInfo> info;      // per rigid face
};

// ------------------------------------------------------------------ contact surface
class Surface {
public:
    Surface(int n_local, const double* X, int F, const int64_t* tris_local, const double* N, const double* dA);

    int nl, F;
    std::vector<double> X;       // nl x 3 reference coordinates
    std::vector<int32_t> tris;   // F x 6 local node ids
    std::vector<double> N;       // 7 x 6 shape functions at the quadrature points
    std::vector<double> dA;      // F x 7 quadrature weights (area)

    // positions of the quadrature points of `faces` (nullptr: all), xq (nf x 7 x 3)
    void quadrature_points(const double* u, const int32_t* faces, int nf, double* xq) const;

    // contact_kernels.face_points for rigid face (c, R) over the rows `faces` (nullptr: all) whose
    // points are xq; accumulates f (nf x 18), Kf (nf x 324, if tangent), active (nf); writes
    // state (nf x 7) and tT (nf x 7 x 3). hist: the full history arrays of this face (anchor, and for
    // the damping gap0, vimp, sprev). h: substep size [s], h <= 0 (None): no damping. gdot (nf x 7,
    // may be null): penetration rate (gap0 - g) / h of the active points (0 elsewhere or without h).
    void face_points(const double* xq, const int32_t* faces, int nf, const double* c, const double* R,
                     const Face& fp, const FaceHistory& hist, double h, bool tangent, double* f, double* Kf,
                     uint8_t* active, int8_t* state, double* tT, double* gdot, double& energy, double ftot[3],
                     int& n_act, int& n_slip, double& max_pen, FaceInfo* imp = nullptr, const int32_t* sub = nullptr,
                     int nsub = 0, PointTangents* pt = nullptr) const;
    // (sub: only the rows sub[0 .. nsub) of the nf rows, in that order; nullptr: all rows)

    // Screening margins of the rows `faces` (points xq, nf x 7 x 3) for rigid face (c, R): m[r] = the smallest,
    // over the 7 points of row r, distance the point can move before it may contribute anything to face_points
    // (contact, or the impact data t_hit with damping): in front of the face and not approaching faster than
    // V_IMPACT / 2, behind the face's depth, or outside its finite extents. A row whose margin exceeds a bound
    // of the motion of its points contributes nothing (exact screening of the evaluation).
    // need_hit = false: the impact data t_hit are not needed (the impact control does not read them, see
    // ReducedStepper::screen_build), only the contact counts
    void margins(const double* xq, const int32_t* faces, int nf, const double* c, const double* R, const Face& fp,
                 const FaceHistory& hist, double h, bool need_hit, double* m) const;

    // FaceContact.evaluate_local on the rows `faces` (points xq given) with, for every rigid face k, only the rows
    // krows[k] (indices into faces, increasing); the result equals evaluate() when the rows left out contribute
    // nothing (see margins)
    void evaluate_rows(const double* xq, const int32_t* faces, int nf, const std::vector<std::vector<int32_t>>& krows,
                       double t, double h, bool tangent, const std::vector<Face>& faces_k,
                       const std::vector<FaceHistory>& hist, EvalResult& out, PointTangents* pt = nullptr) const;

    // FaceContact.evaluate_local (compiled path): faces `sel` (empty and use_sel=false: all)
    // (pt given: the tangent as point tangents in pt, no element blocks in out.Ke)
    void evaluate(const double* u, double t, double h, bool tangent, const std::vector<Face>& faces,
                  const std::vector<FaceHistory>& hist, bool use_sel, const std::vector<int32_t>& sel,
                  EvalResult& out, PointTangents* pt = nullptr) const;

    // Impact check of the dynamic step: the largest approach (gap0 - g) in this (sub)step over the points
    // that are active now and were not at the committed state (vimp == 0); 0 if there is none
    double onset_approach(const double* u, double t, const std::vector<Face>& faces,
                          const std::vector<FaceHistory>& hist, bool use_sel, const std::vector<int32_t>& sel) const;

    // FaceContact.prepare: faces within `margin` of a rigid face at its committed or target pose
    std::vector<int32_t> select(const double* u, double margin, const std::vector<Face>& faces) const;

    // FaceContact.commit (compiled path): the history (anchors, states, gap0, vimp, sprev) updated in
    // place, the committed poses (c0, R0) of `faces` set to the poses at t; sel grows by the active
    // faces outside it (returns their number). h: the substep size (h <= 0: None)
    // skip (optional, K x F): rows known to contribute nothing to rigid face k at (u, t) (screening margins): their
    // points take the update of a point out of contact directly (the same operations), without the kernel
    int commit(const double* u, double t, double h, std::vector<Face>& faces, const std::vector<FaceHistory>& hist,
               bool use_sel, std::vector<int32_t>& sel, const std::vector<std::vector<uint8_t>>* skip = nullptr) const;

private:
    mutable std::vector<double> f_buf_, Kf_buf_, tT_buf_, xq_buf_, gd_buf_;
    mutable std::vector<uint8_t> act_buf_;
    mutable std::vector<int8_t> st_buf_;
    mutable std::vector<int32_t> rows_buf_;
    mutable std::vector<double> cxq_, cf_, ctT_, cgd_;
    mutable std::vector<int8_t> cst_;
};

// ------------------------------------------------------------------ hyperelastic T10 elements
struct Material {
    double mu, lam, kappa;
    bool coupled;  // 'coupled' (Ogden / Bonet-Wood) or 'decoupled' (Simo-Miehe)
};

class Hyperelastic {
public:
    // g (M x G x 10 x 3), w (M x G), V (M); mean_dilatation: the P2/P0 formulation
    Hyperelastic(int M, int G, const double* g, const double* w, const double* V, Material mat, bool mean_dilatation);

    int M, G;
    std::vector<double> g, w, V;
    Material mat;
    bool mean_dil;

    // element e with element displacements ue (30): energy, fe (30), Ke (900, if tangent);
    // throws InvertedElement
    double element(int e, const double* ue, bool tangent, double* fe, double* Ke) const;

    // The same element in reduced coordinates u_e = P_e q (ECSW): with the precomputed B_q = dF_q/dq (G x 9 x r,
    // row-major, B_q[3i+j][c] = sum_a g_qaj P_e[3a+i][c], F_q = I + B_q q) the element force P_e^T f_e and tangent
    // P_e^T K_e P_e are formed directly, sum_q B_q^T P_q and sum_q B_q^T A_q B_q (+ the mean-dilatation rank terms),
    // without the element arrays (identical in exact arithmetic to element() followed by the projection).
    // Adds wgt * force to fr (r) and wgt * tangent to Kr (r x r row-major, if tangent); returns the energy.
    double element_reduced(int e, const double* B, int r, const double* q, bool tangent, double wgt, double* fr,
                           double* Kr) const;
};

// Global assembly of a Hyperelastic solid on its full mesh (CSR pattern as HyperelasticSolid._csr_pattern)
class Assembler {
public:
    Assembler(const Hyperelastic& solid, int n_nodes, const int64_t* tets);
    const Hyperelastic& solid;
    int n_dof;
    std::vector<int32_t> dofs;            // M x 30
    std::vector<int64_t> indptr;          // n_dof + 1
    std::vector<int32_t> indices;         // nnz (sorted columns per row)
    std::vector<int64_t> gptr;            // nnz + 1: contributions of each entry ...
    std::vector<int64_t> gsrc;            // ... flat indices e * 900 + local, increasing (bincount order)
    std::vector<int64_t> fptr, fsrc;      // same for the force vector (flat e * 30 + local)
    // energy, f (n_dof), data (nnz, if tangent); throws InvertedElement
    double assemble(const double* u, bool tangent, double* f, double* data) const;

private:
    mutable std::vector<double> Ke_, fe_, We_;
};

// ------------------------------------------------------------------ threads
// Threads of the parallel parts (assembly, sparse products, supernodal factorisation and solves):
// environment variable FEM_NATIVE_THREADS at import, or set_threads(); default 1 (the steps are fast
// single-threaded and do not compete with other work on the machine).
int num_threads();
void set_num_threads(int t);

// ------------------------------------------------------------------ timing
inline double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

}  // namespace femn
