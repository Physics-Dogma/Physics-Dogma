// Native Moreau-Jean step of src/robot/nonsmooth.py (RigidWorld.step), with the narrow phase of src/robot/collision.py,
// the GJK / box kernels of src/robot/gjk.py and the one-step solvers of src/robot/nonsmooth_kernels.py.
// The Python implementation stays the reference (RSIM_ROBOT_NATIVE=0); this code follows it formula by formula.
#pragma once

#include <Eigen/Dense>
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace rbn {

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using Vec = Eigen::VectorXd;
using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using IVec = std::vector<int64_t>;

enum Kind : int { SPHERE = 0, CAPSULE = 1, BOX = 2, PLANE = 3, HULL = 4 };

struct Geom {
    int kind = SPHERE;
    double size[3] = {0.0, 0.0, 0.0};
    Mat3 R = Mat3::Identity();     // pose in the owner's frame
    Vec3 p = Vec3::Zero();
    std::vector<Vec3> verts;       // hull core vertices (geom frame)
    std::vector<Vec3> normals;     // hull core face normals (geom frame)
    Vec3 box_c = Vec3::Zero(), box_h = Vec3::Zero();   // hull: box of the core (geom frame)
    double bound = 0.0;
};

struct Contact {
    Vec3 p, n;
    double g = 0.0;
    int feature = 0;
};

// narrow phase (collision.collide): contacts of A at (RA, pA) and B at (RB, pB), normals from A to B
std::vector<Contact> collide(const Geom& A, const Mat3& RA, const Vec3& pA, const Geom& B, const Mat3& RB,
                             const Vec3& pB, double margin);
// gjk.gjk: distance of the convex hulls of VA, VB; returns status (0 separated, 1 overlap, 2 iteration limit)
int gjk(const std::vector<Vec3>& VA, const std::vector<Vec3>& VB, double& dist, Vec3& cA, Vec3& cB,
        int max_iter = 64, double eps = 1e-12);
double boxes_gap_lower_bound(const Vec3& c1, const Mat3& R1, const Vec3& h1, const Vec3& c2, const Mat3& R2,
                             const Vec3& h2);
void tangent_basis(const Vec3& n, Vec3& t1, Vec3& t2);
Mat3 expm_so3(const Vec3& w);

// nonsmooth_kernels
int pgs(const RowMat& G, const Vec& c, const IVec& bstart, const IVec& bsize, const Vec& mu, Vec& P, int max_iter,
        double tol, int local_iter, double* hist, double vtol, double* vhist);
double velocity_residual(const RowMat& G, const Vec& c, const IVec& bstart, const IVec& bsize, const Vec& mu,
                         const Vec& P);
Vec newton_ac(const RowMat& G, const Vec& c, const IVec& bstart, const IVec& bsize, const Vec& mu, const Vec& P0,
              double tol, int max_iter, int& iters, double& res);

// LAPACK dgelsd (the routine of numba's np.linalg.lstsq) for the Newton polish; 0: Eigen's BDCSVD instead
void set_lapack_dgelsd(uintptr_t p);
bool have_lapack_dgelsd();

struct BodyState {
    Vec3 x, v, w;
    Mat3 R;
};

struct Load {   // (force, point, torque) on a free body, world frame
    Vec3 F, x, T;
};

struct ContactOut {
    int64_t pair;
    Vec3 p, n;
    double g0;
    Vec3 P, u1;
    double u0n, e, mu;
    bool index_set;
    Vec3 t1, t2;   // the tangent basis of the contact (collision.tangent_basis of n)
};

struct LimitOut {
    int64_t coord, side;
    double g0, P, u1;
    bool index_set;
};

struct StepOut {
    bool active = false;          // rows were formed (the one-step problem was solved)
    bool impulse = false;         // a non-zero impulse
    Vec z1, zd1;
    std::vector<BodyState> bodies;
    std::vector<ContactOut> contacts;
    std::vector<LimitOut> limits;
    int n_active = 0, iterations = 0, newton = 0;
    double residual = 0.0, proj_before = 0.0, proj_after = 0.0;
    std::vector<double> hist, vhist;
    Vec impulse_gen;
    int64_t skipped = 0;
    bool fallback = false;
    bool warm_nonempty = false;
    // the one-step problem (last_problem of the Python class)
    RowMat G;
    Vec c, mus, P_ws;
    IVec bstart, bsize;
};

class World {
public:
    // ---- static data (set once by the Python wrapper)
    int n_arm = 0;                 // coordinates z of the arm (0: no arm)
    int n_tree = 0;                // tree bodies
    bool has_arm = false;
    IVec parent, jtype;
    std::vector<Vec3> axis, p_tree;
    std::vector<Mat3> R_tree;
    Mat3 base_R = Mat3::Identity();
    Vec3 base_p = Vec3::Zero();
    RowMat Gz;                     // (n_tree, n_arm) q = G z
    RowMat Dz;                     // (n_arm, n_arm) joint damping in z
    Vec lim_lo, lim_hi;            // joint limits (size 0: none)
    bool has_limits = false;

    std::vector<Geom> geoms;       // table gtab: static, arm, body geoms
    IVec owner_kind;               // 0 static, 1 arm, 2 body (per table entry)
    IVec owner;                    // arm geom index / body index (per table entry)
    IVec arm_host;                 // per arm geom: tree body (-1 base)
    int n_static = 0, n_armg = 0;

    IVec pA, pB;                   // pairs (table indices)
    std::vector<char> pair_kind_a, pair_kind_b;   // 's', 'a', 'b'
    IVec pair_owner_a, pair_owner_b;
    std::vector<double> pmu, pe, pk;   // material of the pair (pk < 0: no compliant layer)
    std::vector<char> eligible;

    // free bodies
    std::vector<double> b_mass;
    std::vector<Mat3> b_I;
    std::vector<Vec3> b_com;
    std::vector<char> b_gravity;
    IVec b_g0, b_gn;               // first table entry and number of geoms of each body
    Vec3 gravity = Vec3(0.0, 0.0, -9.80665);

    // parameters
    double margin = 0.005, tol = 1e-12, vtol = 1e-8, proj_tol = 1e-6, warm_radius = 2e-3, limit_margin = 0.05;
    double margin0 = 5e-4;
    int max_iter = 30, local_iter = 3, newton_iter = 30, max_iter_fallback = 200;
    bool project = true, warm_start = true, warm_tangent = false;

    // temporal coherence of the broad phase
    bool coherent = false;
    RowMat Lz;                     // (geoms, n_arm)
    Vec lb;                        // (pairs) lower bounds of the gaps at zref
    RowMat zref;                   // (pairs, n_arm)

    void finalize();               // derived arrays (call after the data are set)

    // one step: z, zd at the start, z1f / zd1f the free step of the arm (computed by the caller: the same call as the
    // Python reference), W the arm's matrix of the step (M + h (D + B) + h^2 K), states and loads of the bodies
    StepOut step(const Vec& z, const Vec& zd, const Vec& z1f, const Vec& zd1f, const RowMat& W, bool W_sym, double h,
                 const std::vector<BodyState>& bs0, const std::vector<std::vector<Load>>& loads);
    void commit_warm();            // the warm-start data of the last step become the present ones
    void clear_warm() { warm_.clear(); }
    size_t warm_size() const { return warm_.size(); }

    // geometry helpers (also for the tests)
    void arm_poses(const Vec& z, std::vector<Mat3>& Rw, std::vector<Vec3>& pw) const;
    void geom_poses(const Vec& z, const std::vector<BodyState>& bs, const std::vector<Mat3>* Rw,
                    const std::vector<Vec3>* pw, std::vector<Mat3>& R, std::vector<Vec3>& p, bool only_arm) const;

private:
    struct Cand {
        int64_t ip;
        Contact ct;
    };
    struct WarmC {
        Vec3 xl, F;
    };
    std::map<int64_t, std::vector<WarmC>> warm_;          // ("c", pair) -> [(local point, world force)]
    std::map<std::pair<int64_t, int64_t>, double> warm_l_;  // ("l", coord, side) -> impulse / h
    std::map<int64_t, std::vector<WarmC>> pend_;
    std::map<std::pair<int64_t, int64_t>, double> pend_l_;
    std::vector<int64_t> cand_pairs_;
    std::vector<std::vector<int64_t>> chains_;            // per tree body: the chain to the root

    void detect(const std::vector<Mat3>& R, const std::vector<Vec3>& p, const IVec& idx, const double* disp,
                double const_margin, bool update_bounds, std::vector<Cand>& out) const;
    double pair_lower_bound(int64_t a, int64_t b, const std::vector<Mat3>& R, const std::vector<Vec3>& p) const;
    void point_jac(int64_t body, const Vec3& x, const std::vector<Mat3>& Rw, const std::vector<Vec3>& pw,
                   Eigen::Matrix<double, 3, Eigen::Dynamic>& Jz) const;
    void point_rows(char kind, int64_t own, const Vec3& x, const std::vector<Mat3>& Rw, const std::vector<Vec3>& pw,
                    const std::vector<BodyState>& bs, const Mat3& dirs, int ndir, RowMat& Jr, double sign,
                    int64_t row0) const;
    Vec3 local_point(int64_t ip, const Vec3& x, const std::vector<Mat3>& Rw, const std::vector<Vec3>& pw,
                     const std::vector<BodyState>& bs) const;
    BodyState integrate(int k, const BodyState& b0, const Vec& v, double h) const;
    void solve_arm(const RowMat& W, bool sym, const RowMat& rhsT, RowMat& X) const;   // X[:nA] = W^-1 rhs
    void project_step(StepOut& res, double h, const RowMat& W, bool W_sym);
};

}  // namespace rbn
