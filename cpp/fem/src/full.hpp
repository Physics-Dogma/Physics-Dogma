// Full-model backward-Euler step of DynamicFEMObject (src/grasp/fem_dynamic.py): the factorised operator
// with the low-rank contact correction (FactorizedLowRank), GMRES preconditioned by it for the
// nonlinear model (_solve_nonlinear), Newton with line search (_newton_dyn) and substepping (step).
#pragma once

#include <Eigen/SparseCholesky>
#include <Eigen/SparseCore>

#include <map>

#include "reduced.hpp"
#include "supernodal.hpp"

namespace femn {

using SpMat = Eigen::SparseMatrix<double, Eigen::ColMajor, int>;

// CSR matrix (the scipy layout)
struct CSR {
    int n = 0;
    std::vector<int> indptr, indices;
    std::vector<double> data;
    void matvec_add(const double* x, double* y, double a) const;  // y += a A x
    SpMat to_sparse() const;  // as a column-major matrix of the transpose (= A for a symmetric A)
};

// Contact tangent of one evaluation in global DOFs: the active face blocks (for products) and the
// dense restriction M = Kc[S][:, S] to S = the columns with a nonzero entry (as scipy's unique(Kc.indices))
struct ContactTangent {
    std::vector<int> fdofs;     // n_f x 18 global DOFs of the active faces
    std::vector<double> Ke;     // n_f x 324
    std::vector<int> S;
    RowMat M;
    std::vector<int> mptr, mrow;  // M as CSC in S indices (the contact blocks are sparse)
    std::vector<double> mval;
    void set_sparse_from_dense();
    void matvec_add(const double* x, double* y, double a) const;  // y += a Kc x
    bool empty() const { return S.empty(); }
    ContactTangent scaled(double c) const;  // c Kc (same pattern)
};

// (A - E_S M E_S^T)^{-1} b with the sparse symmetric A factorised once (FactorizedLowRank)
class LowRankOp {
public:
    // proto: a factorisation whose symbolic analysis is reused when the pattern is the same (may be null)
    LowRankOp(const SpMat& A, const std::vector<int>& cand_dofs, const SupernodalLLT* proto = nullptr);
    LowRankOp(const LowRankOp&) = delete;
    LowRankOp& operator=(const LowRankOp&) = delete;
    int n;
    SupernodalLLT llt;  // supernodal Cholesky; the simplicial LDL^T if A is not positive definite
    std::unique_ptr<Eigen::SimplicialLDLT<SpMat, Eigen::Lower, Eigen::AMDOrdering<int>>> ldlt;
    std::vector<int> cand, row;     // candidate DOFs (sorted) and their row in the column cache
    std::vector<int> colidx;        // DOF -> column of the cache, -1
    // cache of columns of A^{-1} (column-major): whole columns (n x ncols) up to 1 GB (then
    // (A - E M E^T)^{-1} b = x0 + Z_S y takes one solve), beyond that the candidate rows only
    bool full_columns = false;
    std::vector<double> cols;
    int ncols = 0;
    size_t col_rows() const { return full_columns ? static_cast<size_t>(n) : cand.size(); }
    double col(size_t i_dof, int c) const {  // entry of cached column c at DOF i_dof
        return cols[(full_columns ? i_dof : static_cast<size_t>(row[i_dof])) + col_rows() * c];
    }

    Vec solveA(const Vec& b) const;
    void solveA_block(double* X, int nrhs) const;  // X (n x nrhs, column-major) <- A^{-1} X
    void ensure_columns(const std::vector<int>& S);

    struct Prepared {  // Woodbury data of one contact tangent
        const ContactTangent* kc = nullptr;
        Eigen::PartialPivLU<Eigen::MatrixXd> lu;
    };
    void prepare(const ContactTangent& kc, Prepared& p);  // throws std::runtime_error if I - M G is singular
    Vec solve(const Vec& b, const Prepared& p) const;
    long long llt_entries() const { return ldlt ? 2 * nnzL() : llt.stored_entries(); }
    long long nnzL() const { return ldlt ? static_cast<long long>(ldlt->matrixL().nestedExpression().nonZeros()) : llt.nnz_L(); }
};

class FullStepper {
public:
    // linear: K the stiffness (the exact operator, K_ref = K); nonlinear: K = K0 (damping tangent at rest),
    // K_ref the reference tangent, the internal force from `assembler`
    FullStepper(std::shared_ptr<Surface> surf, std::vector<int> node_ids, Vec m3, Vec fg, CSR K, bool linear,
                double alpha, double beta, std::shared_ptr<Hyperelastic> solid, std::shared_ptr<Assembler> assembler,
                std::vector<double> Kref_data);
    FullStepper(const FullStepper&) = delete;
    FullStepper& operator=(const FullStepper&) = delete;

    int n;
    std::shared_ptr<Surface> surf;
    std::vector<int> node_ids;   // local contact node -> global node
    std::vector<int> cand;       // contact.local_dofs (global DOFs)
    Vec m3, fg;
    CSR K;                       // linear K / nonlinear K0
    bool linear;
    double alpha, beta;
    std::shared_ptr<Hyperelastic> solid;
    std::shared_ptr<Assembler> assembler;
    CSR Kref;                    // nonlinear: reference tangent (assembler pattern)
    std::map<std::pair<long long, bool>, std::unique_ptr<LowRankOp>> ops;  // keyed by (round(h, 15), generalized-alpha)
    std::unique_ptr<SupernodalLLT> proto;  // symbolic analysis of the operator pattern (kept across refactorisations)
    int n_refactor = 0;
    double t_factor = 0.0;       // accumulated factorisation time [s]
    int n_factor = 0;
    int gmres_max_iter = 40, gmres_refactor_iter = 20;
    double gmres_rtol = 1e-6, gmres_accept = 1e-3;
    Drag drag;              // air drag (mass-weighted mean velocity, force distributed by nodal mass)
    mutable Vec fdrag_;     // drag force of the running substep (empty: none)

    Dynamics dyn;
    SubstepMonitor mon;           // substep monitor (off by default; see reduced.hpp)
    Frame frame;                  // floating frame of the linear model (on: set_frame; Q, p given with each step)
    Eigen::Matrix<double, Eigen::Dynamic, 6> R6f;  // n x 6 rigid modes at the reference (frame rebase)
    Eigen::Matrix<double, 6, Eigen::Dynamic> P6f;  // 6 x n: rigid coordinates (t, a) = P6 u
    Vec X;                        // reference coordinates (3N) of the nodes (rigid modes of the nonlinear model)
    // full nonlinear model: damping beta P^T K0 P with P = I - R6 G, G = (R6^T M R6)^-1 R6^T M, R6 the rigid
    // modes of the midpoint X + u0 + D0/2 of the predicted increment, frozen for the Newton solve of a
    // substep (DynamicFEMObject._rigid_projection, _rigid_predictor, _beta_term)
    struct RigidP {
        Eigen::Matrix<double, Eigen::Dynamic, 6> R6;  // n x 6
        Eigen::Matrix<double, 6, Eigen::Dynamic> G;   // 6 x n
    };
    mutable RigidP rigidP_;   // the projection of the running substep
    Vec D_prev;               // last accepted increment (empty: none) and its substep
    double h_prev = 0.0;

    double beta_of(double h) const { return dyn.beta_auto ? 0.5 * h : beta; }
    Substep substep(double h, bool ga, const Vec* a0) const { return {Scheme::make(h, ga, dyn.rho_inf), a0, beta_of(h)}; }

    // factorised (cI + alpha cV) M + beta(h) cV K0 + ce K_ref of a substep (keyed by h and the scheme)
    LowRankOp& op(const Substep& sub);
    void refactor(const std::vector<double>& Kt_data);
    void rigid_projection(const Vec& u, RigidP& out) const;  // rigid modes of X + u
    Vec beta_term(const Vec& y, const RigidP* P) const;      // K0 y, or P^T K0 P y with the projection P
    Vec rigid_predictor(const Vec& x0, const Vec& v0, double h) const;  // predicted increment D0 (Newton start)

    // residual of the full model; Kt (nonlinear, tangent: assembled tangent data), kc (tangent: the contact
    // tangent, unscaled; the linear model's Newton step uses ce Kc)
    void residual(const Vec& D, const Vec& x0, const Vec& v0, const Substep& sub, double t, ContactState& cs, Vec& R,
                  bool tangent, std::vector<double>& Kt, ContactTangent& kc, double& scale) const;
    void contact_tangent(const EvalResult& ev, ContactTangent& kc) const;
    Vec solve_nonlinear(const Substep& sub, const Vec& R, const std::vector<double>& Kt, const ContactTangent& kc,
                        int& gmres);

    StepResult step(Vec& z, Vec& v, Vec& a, ImpactState& imp, ContactState& cs, double dt, double h_mesh,
                    const StepOptions& o, SubstepPlan* plan = nullptr);

    mutable StepResult* prof_ = nullptr;

private:
    bool newton(const Vec& x0, const Vec& v0, const Substep& sub, double t, Vec& D, ContactState& cs,
                const StepOptions& o, double deadline, int& nit, double& res, StepResult& out);
    mutable EvalResult ev_;
};

}  // namespace femn
