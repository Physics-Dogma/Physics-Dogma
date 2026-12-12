// Native discrete elastic rod engine (module src.rod._rod_native): the same algorithm as the Python reference
// src/rod/system.py, src/rod/der.py and src/rod/forces.py (see their docstrings for the model and the sources).
// Implicit Euler, Newton with backtracking line search, lumped mass, time-parallel transported reference frames,
// stretching / bending (natural curvature) / twisting, Sucker-Brauer air drag, line penalty contact with rigid
// rounded boxes, IMC edge-edge rod contact, regularised Coulomb friction, clamps with reaction wrenches.
// Linear solver: per-rod band LU with partial pivoting; with rod-rod coupling, right-preconditioned GMRES whose
// preconditioner is the per-rod band LU (the contact blocks inside each rod are part of it).
#pragma once

#include <Eigen/Dense>
#include <array>
#include <stdexcept>
#include <string>
#include <vector>

namespace rodn {

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using Vec = Eigen::VectorXd;

struct Rod {
    int n_e = 0, off = 0, ndof = 0;
    std::vector<double> l_bar, l_vor, node_len, kbar, mbar;   // kbar: 2 per edge slot (index i = node i)
    double EA = 0, EI = 0, GJ = 0, rhoA = 0, radius = 0, rot_inertia = 0;
    std::vector<Vec3> d1, tang;
    std::vector<double> ref;
};

struct Box {
    Vec3 c, c0, half;
    Mat3 R, R0;
    double rounding = 0, k_line = 0, mu = 0, nu = 0;   // nu: slip-velocity tolerance (0: Params.nu)
    bool active = true;
};

struct Clamp {
    int rod = 0;
    Vec3 X0, X1, m1_local, p, p0, ref;
    Mat3 R, R0;
    bool has_ref = false;
    int end = 0;   // 0: nodes 0, 1, twist 0; 1: the last two nodes and the last twist
    int base = 0;  // first clamped global DOF
};

struct Params {
    Vec3 gravity{0.0, 0.0, -9.80665};
    bool air = false;
    double rho_air = 1.2, mu_air = 1.8e-5;
    int n_quad = 4;
    double delta_s = 1e-6, nu = 1e-3, k_rod = 0.0, mu_rod = 0.0;
    int self_skip = 1;
    double reach = 0.0;
    double pair_margin = 2e-4;   // [m] skin of the Verlet list of edge pairs
    double rtol = 1e-10;
    int max_iter = 30, max_cut = 4, ls_max = 12;
    int min_cut = 0;   // every step split into 2^min_cut substeps (a smaller rod time step inside the caller's step)
    int threads = 0;   // 0: OpenMP default
};

struct PointRec {      // a quadrature point on a body: the 6 DOFs of its edge, weights, Kp = -df/dx (3x3)
    int idx[6];
    double w0, w1;
    Mat3 Kp;
};

struct Block {         // coupling block (off band): rows ri (12), cols ci (12)
    int ri[6], ci[6];
    Eigen::Matrix<double, 6, 6> M;
};

struct StepInfo {
    int iters = 0, cuts = 0;
    double residual = 0.0, pen_max = 0.0, pen_rr = 0.0;
    int n_contact = 0, n_rr = 0, gmres_its = 0;
    std::vector<Vec3> body_F, body_T, clamp_F, clamp_T;
    std::vector<double> res_hist;
    std::string fail;
    // work done on the rods over the step by: air drag, rigid-body contact (normal penalty, friction), rod-rod contact
    // (normal, friction), the clamps (reactions times the clamped DOFs' increments); forces at the end of the step
    double W_drag = 0, W_body_n = 0, W_body_f = 0, W_rr_n = 0, W_rr_f = 0, W_clamp = 0;
    double W_body_n_rel = 0, W_body_f_rel = 0;   // the same contact forces times the motion relative to the body (slip)
};

struct BandMat {       // LAPACK general band storage with room for the LU fill-in
    int n = 0, kl = 10, ku = 10, ldab = 31;
    std::vector<double> ab;
    std::vector<int> ipiv;
    void resize(int n_) {
        n = n_;
        ldab = 2 * kl + ku + 1;
        ab.assign((size_t)ldab * n, 0.0);
        ipiv.assign(n, 0);
    }
    void zero() { std::fill(ab.begin(), ab.end(), 0.0); }
    inline double& at(int i, int j) { return ab[(size_t)(kl + ku + i - j) + (size_t)j * ldab]; }
    inline double at(int i, int j) const { return ab[(size_t)(kl + ku + i - j) + (size_t)j * ldab]; }
    bool factor();
    void solve(double* b) const;
    void matvec(const double* x, double* y) const;   // y += A x (unfactored)
};

class Engine {
public:
    Params P;
    std::vector<Rod> rods;
    std::vector<Box> boxes;
    std::vector<Clamp> clamps;
    Vec q, v, a, mass;   // a: acceleration of the last step (Newton initial guess only)
    std::vector<char> fixed;
    double t = 0.0;
    int ndof = 0;
    StepInfo last;

    int add_rod(const std::vector<Vec3>& x, const std::vector<Vec3>& d1, const std::vector<double>& l_bar,
                const std::vector<double>& kbar, const std::vector<double>& mbar, double EA, double EI, double GJ,
                double rhoA, double radius, double rot_inertia);
    int add_box(const Vec3& c, const Mat3& R, const Vec3& half, double rounding, double k_line, double mu);
    int add_clamp(int rod, const Vec3& X0, const Vec3& X1, const Vec3& m1_local, const Mat3& R, const Vec3& p, int end);
    void step(double dt);
    Eigen::MatrixXd condensed_stiffness(const std::vector<int>& bodies);
    std::array<double, 4> energies() const;

    // state copy
    struct State {
        Vec q, v, a;
        std::vector<std::vector<Vec3>> d1, tang;
        std::vector<std::vector<double>> ref;
        double t;
        std::vector<std::array<Vec3, 2>> bc;
        std::vector<std::array<Mat3, 2>> bR;
        std::vector<std::array<Vec3, 2>> cp;
        std::vector<std::array<Mat3, 2>> cR;
    };
    State get_state() const;
    void set_state(const State& s);

private:
    // per-evaluation work
    struct Frames {
        std::vector<Vec3> x, t, d1, m1, m2;
        std::vector<double> ref, th;
    };
    std::vector<Frames> fr_;
    std::vector<BandMat> band_;            // per rod (assembled matrix, unfactored copy in bandA_)
    std::vector<BandMat> bandA_;
    std::vector<Block> blocks_;
    std::vector<std::vector<PointRec>> body_pts_;
    std::vector<std::array<int, 4>> pairs_;
    Vec scale_;
    double floor_ = 0.0;
    std::vector<double> fail_hist_;
    std::string fail_reason_;
    bool factored_ = false;
    bool cap_ready_ = false;
    std::vector<int> capC_;
    Eigen::MatrixXd capE_;
    Eigen::PartialPivLU<Eigen::MatrixXd> capLU_;

    void compute_frames(const Vec& qq);
    double residual(const Vec& qq, const Vec& q0, const Vec& v0, double dt, bool jac, Vec& R,
                    const std::vector<Vec3>& cb, const std::vector<Mat3>& Rb, StepInfo* info);
    int find_pairs(const Vec& qa, const Vec& qb, double extra, bool merge);
    void rigid_ref(Mat3& R, Vec3& p) const;
    bool verlet_ok(const Vec& qq, const Mat3& R, const Vec3& p) const;
    void verlet_build(const Vec& qq, const Mat3& R, const Vec3& p);
    bool verlet_final_check(const Vec& qq);
    Vec vl_x_;
    Mat3 vl_R_ = Mat3::Identity();
    Vec3 vl_p_ = Vec3::Zero();
    bool vl_valid_ = false;
public:
    long n_builds_ = 0;
private:
    bool substep(double dt, double fa, double fb, const State& s0, StepInfo& info);
    void clamp_targets(Vec& qq);
    bool solve(const Vec& rhs, Vec& x, int& its);
    void add_entry(int gi, int gj, double val);
};

}  // namespace rodn
