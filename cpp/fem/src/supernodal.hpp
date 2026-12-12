// Supernodal multifrontal Cholesky factorisation A = P^T L L^T P of a sparse symmetric positive definite
// matrix (the step operator of the full FEM model), with
//   * a fill-reducing ordering: approximate minimum degree on the node graph (DOFs grouped by `block`,
//     3 per node), so every node is one dense 3-column block,
//   * relaxed supernode amalgamation,
//   * numeric factorisation and solves parallel over the elimination tree (OpenMP tasks), dense kernels
//     of Eigen inside each front, any number of right-hand sides.
// The symbolic analysis is kept: refactorisations with the same pattern only redo the numeric part.
#pragma once

#include <Eigen/Dense>
#include <Eigen/SparseCore>

#include <cstdint>
#include <memory>
#include <vector>

namespace femn {

class SupernodalLLT {
public:
    using SpMat = Eigen::SparseMatrix<double, Eigen::ColMajor, int>;
    enum class Ordering { NestedDissection, AMD };
    void set_ordering(Ordering o) { ordering_ = o; }
    // threads of the factorisation and solves (default: OpenMP's maximum)
    void set_threads(int t) { threads_ = t; }

    // symbolic analysis of the pattern of A (full symmetric pattern, column-major)
    void analyze(const SpMat& A, int block = 3);
    // numeric factorisation (same pattern as analyze): Cholesky, or LDL^T without pivoting if A is not
    // positive definite (then kept for this pattern); false on a zero pivot
    bool factorize(const SpMat& A);
    bool is_ldl() const { return ldl_; }
    bool same_pattern(const SpMat& A) const;
    // X (n x nrhs, column-major) <- A^{-1} X
    void solve_inplace(double* X, int nrhs) const;
    // the two halves of a solve (Cholesky only, not for an LDL^T factor): X <- L^-1 P X (left in the factor's order), and
    // X (factor's order) <- P^T L^-T X; solve_forward then solve_backward equals solve_inplace
    void solve_forward(double* X, int nrhs) const { solve_part(X, nrhs, 1); }
    void solve_backward(double* X, int nrhs) const { solve_part(X, nrhs, 2); }

    // rank-1 update (sigma = +1) or downdate (sigma = -1) of the factor in place, L L^T <- L L^T + sigma w w^T, w given by its
    // nonzeros (original indices, values); the pattern of w w^T must lie inside the analysed pattern (as for a constraint row
    // whose dofs are coupled in A). Column-by-column along the elimination tree from the first nonzero (Davis and Hager's
    // method, as cs_updown of CSparse and mju_cholUpdateSparse of MuJoCo). False when a pivot becomes non-positive (downdate
    // lost definiteness) or the factor is an LDL^T: then the factor is invalid and must be recomputed.
    bool update_rank1(int nnz, const int* idx, const double* val, int sigma);
    // cost model of MuJoCo's cone fold decision (engine_solver.c, HessianConeFoldFaster): pathcost(i) sums the column lengths of L
    // along the elimination-tree path that a rank-1 update starting at original dof i walks; lflops sums the squared column
    // lengths
    long long pathcost(int i) const;
    long long lflops() const;

    int n = 0;
    long long nnz_L() const { return nnzL_; }
    long long stored_entries() const { return static_cast<long long>(L_.size()); }  // dense blocks (memory traffic of a solve)
    double flops() const { return flops_; }
    int n_supernodes() const { return ns_; }

private:
    struct Sym;
    std::shared_ptr<const Sym> sym_;  // shared between factorisations of the same pattern
    std::vector<double> L_;           // dense supernode blocks (m_s x k_s, column-major)
    long long nnzL_ = 0;
    double flops_ = 0.0;
    int ns_ = 0;
    Ordering ordering_ = Ordering::AMD;
    bool ldl_ = false;
    bool factorize_numeric(const SpMat& A, bool ldl);
    void solve_part(double* X, int nrhs, int part) const;
    int threads_ = 0;  // 0: femn::num_threads()
    std::vector<double> work_, wloc_;  // rank-1 update workspaces
    int threads() const;

public:
    // share the symbolic analysis of another factorisation (same pattern)
    void share_analysis(const SupernodalLLT& other) {
        sym_ = other.sym_;
        n = other.n;
        nnzL_ = other.nnzL_;
        flops_ = other.flops_;
        ns_ = other.ns_;
        threads_ = other.threads_;
    }
    bool analyzed() const { return static_cast<bool>(sym_); }
};

}  // namespace femn
