// MuJoCo's cloth step (2D flex, discrete integrator, soft-constraint contact, primal Newton) in C++: the algorithm of
// src/cloth/mj_reference.py operation by operation (see its module docstring for the model, the MuJoCo functions it follows
// and the sources). Own implementation; no MuJoCo at run time.
#pragma once

#include <Eigen/Dense>
#include <Eigen/SparseCore>

#include "../../fem/src/supernodal.hpp"   // supernodal Cholesky of cpp/fem (compiled into this module; its rank-1 update and
                                          // half solves were added for this engine, 2026-11-22)

#include <array>
#include <unordered_map>
#include <vector>

namespace mjc {

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using VecX = Eigen::VectorXd;
using MatX = Eigen::MatrixXd;
using SpMat = Eigen::SparseMatrix<double, Eigen::ColMajor, int>;

enum GeomKind { BOX = 0, CAPSULE = 1, SPHERE = 2, PLANE = 3, CYLINDER = 4, MESH = 5 };   // MESH: convex hull (ccd.hpp)

struct Spec {                    // MuJoCo contact attributes of a geom or of the flex
    double friction = 1.0;
    double solref[2] = {0.02, 1.0};
    double solimp[5] = {0.9, 0.95, 0.001, 0.5, 2.0};
    int condim = 3;
    int priority = 0;
    double solmix = 1.0, margin = 0.0, gap = 0.0;
};

struct Geom {
    int kind = BOX;
    Vec3 size = Vec3::Zero();
    Vec3 pos = Vec3::Zero();
    Mat3 R = Mat3::Identity();
    Spec spec;
    int body = -1;               // -1 static, else index of an arm body (ArmInput::bodies)
    std::vector<double> mverts;  // MESH: hull vertices in the geom frame (3 per vertex); MuJoCo collides a mesh by its hull
};

struct Options {
    double tolerance = 1e-8;
    int iterations = 100;
    double impratio = 1.0;
    bool refsafe = true;
    Vec3 gravity = Vec3(0, 0, -9.81);
    bool warmstart = true;
    bool self_collide = true;
    bool drag = false;
    double rho_air = 1.204, Cd = 1.17;
    bool elliptic = false;       // cone: pyramidal (MuJoCo default) or elliptic
    // MuJoCo's Newton Hessian handling (engine_solver.c, 3.16): the factor of M + J'DJ over the quadratic rows is updated by
    // rank-1 updates / downdates when rows change state (HessianIncremental); the cone Hessians of middle-zone elliptic contacts
    // go into a copy of it by rank-1 updates, or the cone Hessian is refactorised when MuJoCo's flop model says that is cheaper
    // (HessianCone / HessianConeFoldFaster). false: refactorise the whole Hessian at every Newton iteration (same Hessian,
    // round-off differences only)
    bool incremental = false;      // default off: slower than refactorising on the supernodal factor (research.md 17.3)
    double fold_ratio = 10.0 / 3.0;
    bool nested_dissection = false;   // fill-reducing ordering of the Hessian: nested dissection or AMD (performance only)   // fold when fold_ratio U > Lflops + 2 S (MuJoCo: 10 U > 3 (Lflops + 2 S))
};

struct ArmBody {                 // a rigid body of the arm: point Jacobian at o, J(p) = Jv - [p - o]x Jw
    Vec3 o = Vec3::Zero();
    MatX Jv, Jw;                 // 3 x na
    double invweight = 0.0;      // body_invweight0 (translation)
};

struct ArmInput {
    MatX Mhat;                   // na x na: M + h D
    VecX rhs, qvel;              // tau - c - D qd, qd
    std::vector<ArmBody> bodies;
};

struct Contact {
    double dist;
    Vec3 pos;
    Mat3 frame;                  // rows: normal, t1, t2
    int geom;                    // -1: self-contact
    int e0, e1;                  // elements of side 0 (-1 for a geom) and side 1
    int vert;                    // vertex of side 1 (plane contacts) or -1
    int condim;
    double solref[2], solimp[5], friction, incl;
};

struct StepInfo {
    int newton = 0;
    bool converged = true;
    int n_contacts = 0, n_self = 0, n_rows = 0, n_active = 0;
    double min_dist = 0.0;
    std::vector<Vec3> gforce, gmoment;      // force of the cloth on each geom (world) and its moment about the geom position
    VecX a_arm;
    double cost = 0.0, gradient = 0.0;
    int n_factor = 0, n_analyze = 0, n_update = 0, n_fold = 0, n_cone_update = 0, n_update_fail = 0, n_hess = 0, n_cones_sum = 0, warm_used = 0;
    double cost_warm = 0, cost_smooth = 0;
    double t_collide = 0, t_smooth = 0, t_rows = 0, t_factor = 0, t_solve = 0, t_ls = 0;   // [s] profiling only
    std::vector<double> trace;   // per Newton iteration: alpha, improvement, gradient, decrement (scaled), active rows
};

class Engine {
public:
    Engine(const std::vector<Vec3>& X, const std::vector<std::array<int, 3>>& tris, const std::vector<double>& mass,
           const std::vector<double>& K /* T*9 row-major metric */, const std::vector<int>& Qp, const std::vector<int>& Qi,
           const std::vector<double>& Qd, double radius, const Spec& flex, const Options& opt, const std::vector<int>& pinned,
           const std::vector<double>& arm_inertia_diag);

    void set_geoms(const std::vector<Geom>& g) { geoms_ = g; }
    std::vector<Geom>& geoms() { return geoms_; }
    StepInfo step(double h, const ArmInput* arm);

    std::vector<Vec3> x, v;
    VecX warm_candidate;         // optional extra initial guess, consumed on the next step
    VecX qacc_warm;              // previous step's acceleration (empty: none)
    double t = 0.0;
    Options opt;
    Spec flex;
    double radius;
    double meaninertia = 1.0;
    int threads = 1;
    int n;
    int factor_reuse_interval = 1;  // directions per factor, within a time step
    double self_repulsion_gain = 0.0;  // zero selects the original Newton self-contact rows
    std::vector<Contact> contacts;      // of the last step

    std::vector<Contact> collide(const std::vector<Vec3>& x) const;
    double membrane_energy(const std::vector<Vec3>& x) const;
    double bending_energy(const std::vector<Vec3>& x) const;

private:
    std::vector<std::array<int, 3>> tris_;
    std::vector<double> m_, K_, L2_;     // masses, metric (T*9), rest squared lengths (T*3)
    SpMat Q_;                            // scalar bending matrix (n x n)
    std::vector<char> free_;
    std::vector<std::vector<int>> vert_tris_;
    std::vector<Geom> geoms_;

    // block pattern (node graph): rows_[j] sorted node rows of column j; rank_ map of (i, j) -> rank in column j
    std::vector<std::vector<int>> rows_, base_rows_;
    long long base_blocks_ = 0;
    std::unordered_map<long long, int> rank_;
    SpMat H_;
    bool dirty_ = true;
    std::vector<std::pair<int, int>> missing_;
    femn::SupernodalLLT llt_, llt_cone_;   // L (base + quadratic rows) and Lcone (L + cone Hessians)
    int block_rank(int i, int j);
    void rebuild_pattern();
    inline double* hv(int j, int rk) { return H_.valuePtr() + H_.outerIndexPtr()[3 * j] + 3 * rk; }
    std::vector<int> tri_rank_;          // T*9
    std::vector<int> q_rank_;            // per Q nonzero (column-major order of Q_)

    struct Row {
        Vec3 dir;                        // world direction of the row on side 1 (n +- mu t)
        int nvtx = 0;
        std::array<int, 6> vtx;
        std::array<double, 6> c;         // coefficient of each vertex (signed weight)
        int arm_body = -1;               // arm body of the geom side, or -1
        Eigen::RowVectorXd ja;           // arm part of the row (1 x na) when arm_body >= 0
        double aref = 0, D = 0;
        int cid = 0;
        int ell = 0;                     // 1: first row of an elliptic contact (normal, then t1, t2)
        double mu = 0, fr = 0;           // elliptic: regularised mu and friction
        std::array<int, 36> rk;          // pattern rank of the block (vtx[p], vtx[q]) at 6 p + q (set once per step)
    };
    struct Cone { int r0; Mat3 H; };
    std::vector<Row> rows(const std::vector<Contact>& cons, const ArmInput* arm, double h) const;
    // mj_constraintUpdate: cost, row forces, row weights (J^T diag(w) J) and the cone Hessians of middle-zone contacts
    double constraint_update(const std::vector<Row>& R, const std::vector<int>& groups, const VecX& jar, VecX& force, VecX& w,
                             std::vector<Cone>& cones) const;
    void smooth(double h, std::vector<double>& base, VecX& rhs);
    void add_self_repulsion(double h, VecX& rhs) const;
    void self_contacts(const std::vector<Vec3>& x, std::vector<Contact>& out) const;
};

}  // namespace mjc
