// Native cloth step: the algorithm of src/cloth/reference.py (Python reference) operation by operation, in C++.
// Implicit Euler as minimisation of the incremental potential, Newton with Armijo line search and additive CCD,
// orthotropic StVK membrane (constant strain triangles), constant quadratic bending matrix, lumped mass, gravity,
// quadratic air drag, IPC log-barrier contact (self point-triangle / edge-edge and rigid obstacle meshes) with
// lagged smoothed Coulomb friction. See the Python module docstring for the model and its sources.
#pragma once

#include <Eigen/Dense>
#include <Eigen/SparseCore>
#include <Eigen/SparseCholesky>

#include "../../fem/src/supernodal.hpp"   // supernodal Cholesky of cpp/fem (compiled into this module, not changed)

#include <array>
#include <memory>
#include <unordered_map>
#include <vector>

namespace cloth {

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using Mat12 = Eigen::Matrix<double, 12, 12>;
using SpMat = Eigen::SparseMatrix<double, Eigen::ColMajor, int>;

enum { SELF = 0, TABLE = 1, PAD = 2 };

struct Params {
    double C11 = 0, C22 = 0, C12 = 0, C33 = 0;    // membrane [N/m]
    double rho_air = 1.204, Cd = 1.17;
    bool drag = true;
    double dhat = 1e-3, xi_self = 0.18e-3, xi_obst = 0.09e-3;
    double kappa[3] = {1.0, 1.0, 400.0};
    double mu[3] = {0.39, 0.161, 0.5};
    double eps_v = 1e-3;
    double tol_v = 1e-4;
    bool bdf2 = true;          // variable-step BDF2 (else implicit Euler)
    bool books = true;         // energy books of every step (diagnostics only)
    double tol_f = 1e-5;       // [N] largest force residual of a node
    int max_newton = 60;
    Vec3 g = Vec3(0.0, 0.0, -9.80665);
    bool self_contact = true;
};

struct Obstacle {
    std::vector<Vec3> V;
    std::vector<std::array<int, 3>> tris;
    std::vector<std::array<int, 2>> edges;
    int kind = TABLE;
    double radius = 0.0;     // > 0: a capsule (round bar) given by its axis segment(s); the radius adds to the contact offset
};

struct StepInfo {
    int newton = 0;
    bool converged = false;
    bool blocked = false;       // the obstacles could not reach their prescribed end positions
    bool roundoff = false;      // stopped at the round-off of the incremental potential (step within tolerance)
    double residual = 0.0;
    double force_residual = 0.0;
    bool bdf2 = false;
    double E_start = 0, E_end = 0, W_drag = 0, W_slip = 0, W_obst = 0;   // energy books of the step [J]
    int n_contacts = 0;
    double alpha_min = 1.0;
    std::vector<Vec3> force, moment;      // force of the cloth on each obstacle and its moment about the reference point
    double t_contact = 0, t_assemble = 0, t_solve = 0, t_ccd = 0, t_ls = 0;   // [s] profiling (not physics)
    int n_energy = 0;
    int n_shift = 0;            // Newton iterations that needed the diagonal shift (round-off in the Cholesky)
    std::vector<double> trace;   // per Newton iteration: residual, alpha after CCD, alpha after the line search
};

struct Pair {
    int kind;                 // 0 point-triangle, 1 edge-edge, 2 point-segment (idx 3 repeats idx 2), 3 point-convex obstacle
    std::array<int, 4> idx;   // vertex indices in the combined array (cloth first, then obstacles)
    int typ;                  // SELF, TABLE, PAD
    int ob;                   // obstacle index or -1
};

class Engine {
public:
    Engine(const std::vector<Vec3>& X, const std::vector<std::array<int, 3>>& tris,
           const std::vector<std::array<int, 2>>& edges, const std::vector<double>& mass,
           const std::vector<double>& Dm_inv /* T*4 row-major 2x2 */, const std::vector<double>& A0,
           const std::vector<int>& Q_indptr, const std::vector<int>& Q_indices, const std::vector<double>& Q_data,
           const Params& p);

    int add_obstacle(const Obstacle& o);
    void set_obstacle_vertices(int k, const std::vector<Vec3>& V) { obst_[k].V = V; }
    const std::vector<Vec3>& obstacle_vertices(int k) const { return obst_[k].V; }
    int n_obstacles() const { return (int)obst_.size(); }

    StepInfo step(double h, const std::vector<std::vector<Vec3>>& targets, const std::vector<Vec3>& ref_points);
    Eigen::MatrixXd condensed_tangent(const std::vector<int>& ks) const;

    std::vector<Vec3> x, v;
    std::vector<char> fixed;   // clamped nodes (Dirichlet: position held), empty or n entries
    double t = 0.0;
    Params p;
    int n;
    std::vector<Vec3> X0_;     // rest positions (edge rest lengths of the edge-edge mollifier)

    // diagnostics
    double membrane_energy(const std::vector<Vec3>& x) const;
    double bending_energy(const std::vector<Vec3>& x) const;
    double gravity_energy(const std::vector<Vec3>& x) const;
    double kinetic_energy() const;

    int threads = 1;           // supernodal factorisation threads
    // BDF2 history: previous positions, velocities, obstacle vertices, step; set_history(false) drops it (next step implicit Euler)
    void get_history(std::vector<Vec3>& xp, std::vector<Vec3>& vp, std::vector<std::vector<Vec3>>& XOp, double& hp, bool& has) const {
        xp = xprev_; vp = vprev_; XOp = XOprev_; hp = hprev_; has = has_prev_;
    }
    void set_history(const std::vector<Vec3>& xp, const std::vector<Vec3>& vp, const std::vector<std::vector<Vec3>>& XOp, double hp, bool has) {
        xprev_ = xp; vprev_ = vp; XOprev_ = XOp; hprev_ = hp; has_prev_ = has;
    }

private:
    std::vector<std::array<int, 3>> tris_;
    std::vector<std::array<int, 2>> edges_;
    std::vector<double> m_, Dm_, A0_;
    SpMat Qs_;
    std::vector<Obstacle> obst_;
    std::vector<int> obst_off_;
    double cell_ = 0.0;        // spatial hash cell size (mean cloth edge length)

    // block sparsity pattern of the cloth Hessian: fixed blocks (mass, bending, triangles) and contact blocks added when a
    // contact couples two new nodes (the pattern only grows, so the symbolic analysis is redone only then); rank of block
    // (i, j) = position of node i in the sorted row list of column node j
    std::vector<std::vector<int>> rows_;
    std::unordered_map<long long, int> rank_;
    SpMat H_;
    bool pattern_dirty_ = true;
    std::vector<int> tri_rank_;                   // T*9: rank of block (t[a], t[b]) at 3a+b
    std::vector<int> bend_rank_, bend_row_, bend_col_;
    std::vector<double> bend_val_;
    void rebuild_pattern();
    int block_rank(int i, int j);                 // -1 if the block is not in the pattern (then it is added for the next build)
    inline double* hv(int j, int rk) { return H_.valuePtr() + H_.outerIndexPtr()[3 * j] + 3 * rk; }
    std::vector<std::pair<int, int>> missing_;

    // per step
    struct Fric { std::array<int, 4> idx; Eigen::Vector4d w; Eigen::Matrix<double, 3, 2> T; double ml; };
    std::vector<Fric> fric_;
    std::vector<Vec3> dn_;     // drag: lagged unit normals
    std::vector<double> dA_;   // drag: lagged areas
    // last Newton system
    femn::SupernodalLLT llt_;
    bool factored_ = false;
    std::vector<std::pair<std::array<int, 4>, Mat12>> Hloc_;   // contact local Hessians of the last system
    int n_active_ = 0;
    // history of the previous step (BDF2)
    std::vector<Vec3> xprev_, vprev_;
    std::vector<std::vector<Vec3>> XOprev_;
    double hprev_ = 0.0;
    bool has_prev_ = false;
    double system_energy(const std::vector<Vec3>& x, const std::vector<Vec3>& v, const std::vector<std::vector<Vec3>>& XO,
                         const std::vector<Pair>& C) const;
    void work_parts(const std::vector<Vec3>& x, const std::vector<std::vector<Vec3>>& XO, const std::vector<Vec3>& xhat,
                    const std::vector<std::vector<Vec3>>& XOhat, double heff, const std::vector<Pair>& C,
                    Eigen::VectorXd& gd, Eigen::VectorXd& gf, Eigen::VectorXd& gb) const;
    double s_min_ = 0.0;
    int smin_typ_ = -1;

    int n_all() const;
    void all_positions(const std::vector<Vec3>& x, const std::vector<std::vector<Vec3>>& XO, std::vector<Vec3>& out) const;
    void cparams(const Pair& q, double& xi, double& kap, double& mu) const;
    Pair resolve(const Pair& q, const std::vector<Vec3>& X, Eigen::Vector4d& w, double& d) const;
    double ee_eps(const Pair& q, const std::vector<Vec3>& X) const;
    double accd_convex(const Pair& q, const std::vector<Vec3>& X, const std::vector<Vec3>& P, double xi, double s, double tmax) const;
    // candidate pairs whose boxes (over Xa, or the sweep Xa -> Xb) are closer than margin
    void pairs(const std::vector<Vec3>& Xa, const std::vector<Vec3>* Xb, double margin, std::vector<Pair>& out) const;
    void lag_friction(const std::vector<Vec3>& Xall);
    void drag_setup(const std::vector<Vec3>& xn);
    // incremental potential over the candidate pairs C; gradient g (3 n_all); hess: values into H_ (cloth block), Hloc_
    double energy(const std::vector<Vec3>& x, const std::vector<std::vector<Vec3>>& XO, const std::vector<Vec3>& xn,
                  const std::vector<std::vector<Vec3>>& XOn, const std::vector<Vec3>& xt, double h, bool hess,
                  Eigen::VectorXd* g, const std::vector<Pair>& C, StepInfo* info);
    double ccd(const std::vector<Vec3>& Xall, const std::vector<Vec3>& Pall, const std::vector<Pair>& C) const;
};

// geometry (exposed for tests)
void pt_closest(const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c, double& b0, double& b1, double& b2);
void ee_closest(const Vec3& p1, const Vec3& q1, const Vec3& p2, const Vec3& q2, double& s, double& t);
Eigen::Vector4d pair_weights(int kind, const Vec3* X4);
double pair_distance(int kind, const Vec3* X4);
double accd(int kind, const Vec3* X4, const Vec3* P4, double xi, double s, double tmax);
double ee_mollifier(const Vec3* X, double eps_x, double& dm, Eigen::Matrix<double, 12, 1>& dc);

}  // namespace cloth
