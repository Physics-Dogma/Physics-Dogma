// 3D MLS-MPM (APIC transfers, quadratic B-splines, explicit) for granular material.
//
// Material: elastoplastic Drucker-Prager sand after Klar et al. (2016): Hencky strain,
// St. Venant-Kirchhoff in log strain, return mapping onto the Drucker-Prager cone with
// friction angle phi, optional cohesion (cone apex shifted into tension), optional
// hardening phi(q) = h0 + (h1 q - h3) exp(-h2 q) and optional volume correction
// (Tampubolon et al. 2017 style: a particle remembers the volume it gained by separating
// and is stress free while it is compressed back).
//
// Layout: particle fields are separate flat float arrays (x[3N], v[3N], C[9N], F[9N], ...);
// the background grid is a dense array of 4 floats per node (momentum / velocity, mass).
// P2G is parallel without atomics: particles are binned into 4^3-node blocks and the
// blocks are processed in 8 colours so that blocks of one colour never write the same node.
#pragma once

#include <array>
#include <vector>

#include "common.hpp"

namespace rsim {

enum MPMBoundary : int { MPM_STICKY = 0, MPM_SLIP = 1, MPM_SEPARATE = 2 };
enum MPMModel : int { MPM_SAND = 0, MPM_ELASTIC = 1 };

struct MPMMaterial {
    int model = MPM_SAND;
    double E = 1e6, nu = 0.3, density = 1600.0;
    double friction_deg = 33.0;     // Drucker-Prager friction angle (constant unless hardening)
    double cohesion = 0.0;          // apex mean tensile Kirchhoff stress [Pa]
    bool hardening = false;         // Klar et al. hardening of the friction angle
    double h0 = 35.0, h1 = 9.0, h2 = 0.2, h3 = 10.0;  // degrees
    bool volume_correction = true;
    // How the Drucker-Prager cone sqrt(J2) <= A p is matched to the Mohr-Coulomb friction angle:
    // 0 compression meridian (outer cone, Klar et al. 2016), 1 plane strain with isochoric plastic
    // flow (A = sin phi), 2 inscribed cone (touches the Mohr-Coulomb pyramid from inside).
    int dp_fit = 0;
    // derived
    double mu = 0, lam = 0, alpha = 0, eps_c = 0, wave_speed = 0;
    void finalize();
    double alpha_of(double friction_deg) const;  // Klar's alpha = sqrt(2) A / 3 for this fit
};

class MPMSolver {
   public:
    MPMSolver(const V3& lo, const V3& hi, double dx, const V3& gravity);

    int add_material(const MPMMaterial& m);
    // Appends n particles. x, v: [n*3]; vol: [n] initial volume; mat: material id.
    void add_particles(int n, const float* x, const float* v, const float* vol, int mat);

    void set_colliders(const std::vector<OrientedBox>& c);
    void set_wall(int face, int type, double friction);
    void set_gravity(const V3& g) { gravity = g; }

    double suggest_dt(double cfl) const;
    void step(double dt);
    int advance(double T, double cfl, double max_dt);
    void reset_force_accumulators();

    // ---- state (public for zero-copy access from the bindings)
    V3 lo, hi, origin, gravity;
    double dx, inv_dx;
    int nx, ny, nz;   // grid nodes per axis (including padding)
    double time = 0.0;
    long long steps = 0;

    std::vector<float> x, v, C, F, tau, vc, q, m, vol0;
    std::vector<float> rq;  // right singular vectors of F from the last step (quaternion), SVD warm start
    std::vector<int32_t> mat;
    std::vector<float> grid;  // 4 per node: (vx, vy, vz, m) after the grid update
    std::vector<MPMMaterial> materials;
    std::vector<OrientedBox> colliders;

    // walls: face 0 -x, 1 +x, 2 -y, 3 +y, 4 -z, 5 +z
    std::array<int, 6> wall_type{{MPM_SEPARATE, MPM_SEPARATE, MPM_SEPARATE, MPM_SEPARATE, MPM_SEPARATE, MPM_SEPARATE}};
    std::array<double, 6> wall_friction{{0.5, 0.5, 0.5, 0.5, 0.5, 0.5}};

    // forces on the material [N] and torques about the collider centre [N m]
    std::vector<double> col_force_last, col_torque_last;   // last step
    std::vector<double> col_impulse, col_ang_impulse;       // accumulated since reset
    double acc_time = 0.0;
    double wall_force_last[3] = {0, 0, 0}, wall_impulse[3] = {0, 0, 0};
    double vmax_particles = 0.0;

    // timings of the last step [s]
    double t_bin = 0, t_p2g = 0, t_grid = 0, t_g2p = 0;

    size_t num_particles() const { return m.size(); }

   private:
    void bin_particles();
    void p2g(double dt);
    void grid_update(double dt);
    void g2p(double dt);

    int nbx, nby, nbz;
    bool use_omp = true;
    std::vector<int32_t> block_of, block_start, cursor, order;
    std::vector<int32_t> active_blocks[8], all_blocks;
    std::vector<double> thread_acc;
};

}  // namespace rsim
