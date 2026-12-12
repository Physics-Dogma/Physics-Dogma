// Explicit shell finite elements (Belytschko-Lin-Tsay quadrilateral, plane-stress J2 plasticity, rigid plane
// and node-to-triangle self contact). C++ / OpenMP twin of src/shell/reference.py; see that file and
// src/shell/__init__.py for the model. Double precision, so it reproduces the Python reference to round-off.
#pragma once

#include <cstdint>
#include <vector>

namespace rsim {

struct ShellPlane {
    double p[3], n[3], v[3];
    double mu;
};

// Rounded oriented box (centre p, axes = columns of R stored row major, half extents h, radius r), constant linear velocity v.
struct ShellBody {
    double p[3], R[9], h[3], r, v[3];
    double mu;
};

struct ShellParams {
    int nip = 5;
    double eps_t = 0.05, eps_w = 0.1, eps_r = 0.1, kappa_s = 5.0 / 6.0, damping = 0.0;
    bool self_contact = false;
    double contact_alpha = 0.2, contact_mu = 0.0, contact_vreg = 0.01, contact_skin = 0.0;
    int contact_rebuild = 10;
    bool projection = false;   // rigid-body projection of the element velocities and forces (Belytschko and Leviathan 1994)
};

// Enclosed gas: uniform pressure p0 (V0 / (V_mid - V_off))^gamma, minus p_amb outside, on the triangulated mid-surface.
struct ShellGas {
    bool on = false;
    double p0 = 0, V0 = 1, gamma = 1.4, p_amb = 0, V_off = 0;
};

class ShellSolver {
public:
    ShellSolver(int N, int E, const double* x0, const int32_t* quads, const double* thick, const int32_t* mat, int M,
                const double* matE, const double* matNu, const double* tab, int ntab, const double* dep, const double* xi,
                const double* wi, const double* mass, const double* inertia, const double* node_thick,
                const double* free_v, const double* free_w, const ShellParams& prm);

    void set_ext(const double* f, const double* m);
    void set_planes(const std::vector<ShellPlane>& pl);
    void set_bodies(const std::vector<ShellBody>& b);
    void set_free(const double* fv, const double* fw);
    void step(int n, double dt, double load);
    void set_gas(double p0, double V0, double gamma, double p_amb, double V_off);
    // enclosed volume of the triangulated mid-surface and its gradient (3N) at the positions x
    double enclosed_volume(const std::vector<double>& xx, std::vector<double>* grad) const;
    ShellGas gas;
    double gas_volume = 0, gas_pressure = 0, gas_work = 0;
    // generalized Maxwell branches (see model.py): relative moduli g (M, NB), relaxation times tau (NB), branch stresses (E, nip, NB, 3)
    int NB = 0;
    std::vector<double> prony_g, prony_tau, vis;
    double visc_work = 0;
    void set_prony(const double* g, const double* tau, int nb);

    int N, E, M, ntab;
    ShellParams prm;
    std::vector<double> x, v, w;          // (N,3)
    std::vector<double> x0, thick, matE, matNu, tab, dep, xi, wi, mass, inertia, node_thick, free_v, free_w, ext_f, ext_m;
    std::vector<int32_t> quads, mat;
    // element state
    std::vector<double> sig, ep, qs, hgt, hgz, hgr, e1p;
    // energy accumulators: int, plastic, hourglass, damping, plate, contact dissipation, external
    double eng[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    double ctc_pot = 0;
    long steps = 0;
    std::vector<ShellPlane> planes;
    std::vector<double> plane_force, plane_impulse;  // (P,3)
    std::vector<ShellBody> bodies;
    std::vector<double> body_force, body_moment, body_impulse, body_moment_impulse;  // (B,3)
    long n_pairs = 0;
    std::vector<int32_t> pair_node, pair_tri;
    std::vector<int32_t> tri;  // (2E,3)

    // stable step of the current geometry: safety * min(l / c * sqrt(mass scale)), c_eff = c / sqrt(scale) per element
    void set_wave(const double* c_eff) { wave.assign(c_eff, c_eff + E); }
    double stable_dt(double safety) const;
    std::vector<double> wave;

    double kinetic_trans() const;
    double kinetic_rot() const;

private:
    std::vector<double> fe, me, fc, fvec, gas_f;
    std::vector<int32_t> node_ptr, node_list;
    void build_pairs();
    void contact_forces(double dt);
};

}  // namespace rsim
