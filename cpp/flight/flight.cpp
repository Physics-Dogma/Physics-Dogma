// Native flight steps of the PX4 x500 (module src.aero._flight_native, nanobind).
//
// One call of FlightCore::fly runs n flight steps of src.aero.dynamics.FlightVehicle.step with the commands of
// src.aero.control.X500Controller.update, the external wrench held, operation by operation as the Python
// reference (the Python code stays the reference and the fallback, src/aero/flight_native.py):
//   controller (position PID, thrust vector, geometric attitude error, rate PI, allocation, sqrt(T / k)),
//   MotorBank.step (exact first-order lag), BEMT rotor tables (RotorTable.lookup + _rotor_frame, trilinear),
//   RotorMount.air_velocity / to_body, rotor wake on the frame (momentum theory), MotorBank.airframe_moment,
//   X500Airframe.wrench (bilinear drag / cross-wind / moment table), ground contact (penalty, Coulomb),
//   semi-implicit Euler with the exact quaternion exponential.
// The sums run in the order of the Python expressions; NumPy's BLAS (matrix-vector products, dot products)
// and its SIMD transcendental functions (exp, log, arctan2) may round differently in the last bit, so the
// native and the Python steps agree to round-off, not bit for bit.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

using CArr = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
using WArr = nb::ndarray<double, nb::c_contig, nb::device::cpu>;

namespace {

constexpr double G = 9.80665;          // src.aero.dynamics.G
constexpr double WAKE_FACTOR = 1.5;    // src.aero.dynamics.WAKE_FACTOR
constexpr double WAKE_CD = 1.2;        // src.aero.dynamics.WAKE_CD
constexpr double PI = 3.141592653589793;
constexpr double RAD_TO_DEG = 180.0 / PI;  // CPython math.degrees
constexpr double DEG_TO_RAD = PI / 180.0;  // CPython math.radians

struct V3 {
    double x[3];
    double& operator[](int i) { return x[i]; }
    double operator[](int i) const { return x[i]; }
};

inline V3 add(const V3& a, const V3& b) { return {{a[0] + b[0], a[1] + b[1], a[2] + b[2]}}; }
inline V3 sub(const V3& a, const V3& b) { return {{a[0] - b[0], a[1] - b[1], a[2] - b[2]}}; }
inline V3 scale(double s, const V3& a) { return {{s * a[0], s * a[1], s * a[2]}}; }
inline V3 cross(const V3& a, const V3& b) {  // numpy.cross
    return {{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}};
}
inline double dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline double norm(const V3& a) { return std::sqrt(dot(a, a)); }

struct M3 {
    double a[3][3];
};
inline V3 mv(const M3& m, const V3& v) {  // m @ v
    V3 r;
    for (int i = 0; i < 3; ++i) r[i] = m.a[i][0] * v[0] + m.a[i][1] * v[1] + m.a[i][2] * v[2];
    return r;
}
inline V3 mtv(const M3& m, const V3& v) {  // m.T @ v
    V3 r;
    for (int i = 0; i < 3; ++i) r[i] = m.a[0][i] * v[0] + m.a[1][i] * v[1] + m.a[2][i] * v[2];
    return r;
}
inline M3 mtm(const M3& a, const M3& b) {  // a.T @ b
    M3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) r.a[i][j] = a.a[0][i] * b.a[0][j] + a.a[1][i] * b.a[1][j] + a.a[2][i] * b.a[2][j];
    return r;
}

M3 quat_to_matrix(const double* q) {  // src.aero.dynamics.quat_to_matrix
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    M3 R;
    R.a[0][0] = 1 - 2 * (y * y + z * z);
    R.a[0][1] = 2 * (x * y - w * z);
    R.a[0][2] = 2 * (x * z + w * y);
    R.a[1][0] = 2 * (x * y + w * z);
    R.a[1][1] = 1 - 2 * (x * x + z * z);
    R.a[1][2] = 2 * (y * z - w * x);
    R.a[2][0] = 2 * (x * z - w * y);
    R.a[2][1] = 2 * (y * z + w * x);
    R.a[2][2] = 1 - 2 * (x * x + y * y);
    return R;
}

inline double clip(double x, double lo, double hi) { return std::min(std::max(x, lo), hi); }

// Python float modulo (sign of the divisor), as in (x + 180.0) % 360.0
inline double py_mod(double x, double y) {
    double m = std::fmod(x, y);
    if (m != 0.0) {
        if ((y < 0) != (m < 0)) m += y;
    } else {
        m = std::copysign(0.0, y);
    }
    return m;
}

// numpy.searchsorted(grid, x, side="right") - 1 clipped to [0, n - 2] and the clipped weight (RotorTable._locate)
inline void locate(const std::vector<double>& g, double x, int& i, double& t) {
    const int n = static_cast<int>(g.size());
    int k = static_cast<int>(std::upper_bound(g.begin(), g.end(), x) - g.begin()) - 1;
    i = std::min(std::max(k, 0), n - 2);
    t = clip((x - g[i]) / (g[i + 1] - g[i]), 0.0, 1.0);
}

// src.aero.airframe._bracket (searchsorted side="left")
inline void bracket(const std::vector<double>& nodes, double x, int& i, double& t) {
    const int n = static_cast<int>(nodes.size());
    if (n == 1) { i = 0; t = 0.0; return; }
    if (x <= nodes[0]) { i = 0; t = 0.0; return; }
    if (x >= nodes[n - 1]) { i = n - 2; t = 1.0; return; }
    i = static_cast<int>(std::lower_bound(nodes.begin(), nodes.end(), x) - nodes.begin()) - 1;
    t = (x - nodes[i]) / (nodes[i + 1] - nodes[i]);
}

std::vector<double> vec(const CArr& a) { return std::vector<double>(a.data(), a.data() + a.size()); }

void need(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(what);
}

}  // namespace

struct FlightCore {
    int N = 0;             // rotors
    double dt = 1e-3, rho = 1.225;
    // rotor mounts
    std::vector<V3> mp;    // hub positions (body)
    std::vector<M3> mR;    // rotor -> body rotation
    std::vector<int> order;    // ccw rotors first, then cw (FlightVehicle._rotors)
    std::vector<double> sgn;   // +1 ccw, -1 cw
    std::vector<double> wake_area;
    // rotor table
    std::vector<double> t_xi, t_th, t_lv, coef;
    int nx = 0, nt = 0, nv = 0;
    double radius = 0, area = 0, rho_ref = 1.225;
    // motors
    std::vector<double> tau_up, tau_down, omega_max, inertia;
    std::vector<V3> spin;
    // airframe (x500)
    std::vector<double> af_th, af_psi, af_T;  // (n_th, n_psi, 7)
    double af_S = 0, af_L = 0, af_rho = 1.225;
    // contact
    std::vector<V3> pts;
    std::vector<V3> box_lo, box_hi;
    double k_c = 0, c_c = 0, mu_c = 0;
    // controller
    double kp, kd, ki, ki_z, k_att, k_rate, ki_rate, tilt_max, a_max;
    std::vector<double> A_inv;  // (N, 4)
    std::vector<double> wake_fraction;
    double k_thrust = 0;

    FlightCore(double dt_, double rho_, CArr mount_p, CArr mount_R, CArr ccw, CArr wake_area_, CArr xi, CArr theta,
               CArr lv, CArr coef_, double radius_, double area_, double rho_ref_, CArr tau_up_, CArr tau_down_,
               CArr omega_max_, CArr inertia_, CArr spin_, CArr af_theta_in, CArr af_psi_in, CArr af_T_, double af_S_,
               double af_L_, double af_rho_, CArr points, CArr box_lo_, CArr box_hi_, double k_contact,
               double c_contact, double mu_contact, CArr gains, CArr A_inv_in, CArr wake_fraction_in, double k_thrust_)
        : dt(dt_), rho(rho_) {
        N = static_cast<int>(ccw.size());
        need(mount_p.size() == size_t(3 * N) && mount_R.size() == size_t(9 * N), "mounts: (N, 3) and (N, 3, 3)");
        for (int i = 0; i < N; ++i) {
            V3 p{{mount_p.data()[3 * i], mount_p.data()[3 * i + 1], mount_p.data()[3 * i + 2]}};
            M3 R;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) R.a[r][c] = mount_R.data()[9 * i + 3 * r + c];
            mp.push_back(p);
            mR.push_back(R);
            sgn.push_back(ccw.data()[i] != 0.0 ? 1.0 : -1.0);
        }
        for (int i = 0; i < N; ++i)
            if (sgn[i] > 0) order.push_back(i);
        for (int i = 0; i < N; ++i)
            if (sgn[i] < 0) order.push_back(i);
        wake_area = vec(wake_area_);
        t_xi = vec(xi);
        t_th = vec(theta);
        t_lv = vec(lv);
        nx = static_cast<int>(t_xi.size());
        nt = static_cast<int>(t_th.size());
        nv = static_cast<int>(t_lv.size());
        need(coef_.size() == size_t(nx) * nt * nv * 6, "coef: (n_xi, n_theta, n_v, 6)");
        coef = vec(coef_);
        radius = radius_;
        area = area_;
        rho_ref = rho_ref_;
        tau_up = vec(tau_up_);
        tau_down = vec(tau_down_);
        omega_max = vec(omega_max_);
        inertia = vec(inertia_);
        for (int i = 0; i < N; ++i) spin.push_back(V3{{spin_.data()[3 * i], spin_.data()[3 * i + 1], spin_.data()[3 * i + 2]}});
        af_th = vec(af_theta_in);
        af_psi = vec(af_psi_in);
        need(af_T_.size() == af_th.size() * af_psi.size() * 7, "airframe table: (n_theta, n_psi, 7)");
        af_T = vec(af_T_);
        af_S = af_S_;
        af_L = af_L_;
        af_rho = af_rho_;
        for (size_t i = 0; i < points.size() / 3; ++i)
            pts.push_back(V3{{points.data()[3 * i], points.data()[3 * i + 1], points.data()[3 * i + 2]}});
        for (size_t i = 0; i < box_lo_.size() / 3; ++i) {
            box_lo.push_back(V3{{box_lo_.data()[3 * i], box_lo_.data()[3 * i + 1], box_lo_.data()[3 * i + 2]}});
            box_hi.push_back(V3{{box_hi_.data()[3 * i], box_hi_.data()[3 * i + 1], box_hi_.data()[3 * i + 2]}});
        }
        k_c = k_contact;
        c_c = c_contact;
        mu_c = mu_contact;
        need(gains.size() == 9, "gains: kp, kd, ki, ki_z, k_att, k_rate, ki_rate, tilt_max, a_max");
        const double* g = gains.data();
        kp = g[0]; kd = g[1]; ki = g[2]; ki_z = g[3]; k_att = g[4]; k_rate = g[5]; ki_rate = g[6]; tilt_max = g[7];
        a_max = g[8];
        need(A_inv_in.size() == size_t(4 * N), "A_inv: (N, 4)");
        A_inv = vec(A_inv_in);
        wake_fraction = vec(wake_fraction_in);
        k_thrust = k_thrust_;
    }

    // ---------------------------------------------------------------- X500Controller.update
    void control(const double* ref, double yaw_ref, double mass, double extra_mass, const M3& I, const double* p,
                 const double* v, const double* q, const double* w, double* int_p, double* int_w,
                 double* cmd) const {
        const M3 R = quat_to_matrix(q);
        V3 e_p, e_v, a;
        for (int i = 0; i < 3; ++i) {
            e_p[i] = ref[i] - p[i];
            e_v[i] = ref[3 + i] - v[i];
        }
        for (int i = 0; i < 3; ++i) int_p[i] = clip(int_p[i] + e_p[i] * dt, -0.5, 0.5);
        const double kvec[3] = {ki, ki, ki_z};
        for (int i = 0; i < 3; ++i) a[i] = kp * e_p[i] + kd * e_v[i] + kvec[i] * int_p[i] + ref[6 + i];
        const double ah = std::sqrt(a[0] * a[0] + a[1] * a[1]);
        if (ah > a_max) {
            const double f = a_max / ah;
            a[0] *= f;
            a[1] *= f;
        }
        const double m = mass + extra_mass;
        V3 F{{m * (a[0] + 0.0), m * (a[1] + 0.0), m * (a[2] + G)}};
        F[2] = std::max(F[2], 0.1 * m * G);
        const double fh = std::sqrt(F[0] * F[0] + F[1] * F[1]);
        const double tilt = std::atan2(fh, F[2]);
        if (tilt > tilt_max) {
            const double f = std::tan(tilt_max) * F[2] / fh;
            F[0] *= f;
            F[1] *= f;
        }
        // yaw_frame(F, yaw_ref)
        const double nF = norm(F);
        const V3 z{{F[0] / nF, F[1] / nF, F[2] / nF}};
        const V3 h{{std::cos(yaw_ref), std::sin(yaw_ref), 0.0}};
        V3 y = cross(z, h);
        const double ny = norm(y);
        for (int i = 0; i < 3; ++i) y[i] /= ny;
        const V3 x = cross(y, z);
        M3 Rd;
        for (int i = 0; i < 3; ++i) {
            Rd.a[i][0] = x[i];
            Rd.a[i][1] = y[i];
            Rd.a[i][2] = z[i];
        }
        const double T = F[0] * R.a[0][2] + F[1] * R.a[1][2] + F[2] * R.a[2][2];
        const M3 A = mtm(Rd, R), B = mtm(R, Rd);
        const V3 e_R{{0.5 * (A.a[2][1] - B.a[2][1]), 0.5 * (A.a[0][2] - B.a[0][2]), 0.5 * (A.a[1][0] - B.a[1][0])}};
        const V3 W{{w[0], w[1], w[2]}};
        V3 e_w;
        for (int i = 0; i < 3; ++i) {
            const double w_cmd = -k_att * e_R[i];
            e_w[i] = w_cmd - w[i];
        }
        for (int i = 0; i < 3; ++i) int_w[i] = clip(int_w[i] + e_w[i] * dt, -0.3, 0.3);
        V3 u;
        for (int i = 0; i < 3; ++i) u[i] = k_rate * e_w[i] + ki_rate * int_w[i];
        const V3 tau = add(mv(I, u), cross(W, mv(I, W)));
        const double rhs[4] = {T, tau[0], tau[1], tau[2]};
        for (int i = 0; i < N; ++i) {
            const double* r = &A_inv[4 * i];
            double Ti = r[0] * rhs[0] + r[1] * rhs[1] + r[2] * rhs[2] + r[3] * rhs[3];
            Ti = std::max(Ti, 0.0) / (1.0 - wake_fraction[i]);
            cmd[i] = std::sqrt(Ti / k_thrust);
        }
    }

    // ---------------------------------------------------------------- RotorTable.lookup + _rotor_frame
    void rotor_forces(double Om, const V3& va_in, double s, V3& force, V3& moment) const {
        V3 va = va_in;
        va[1] *= s;  // mirror y for cw
        const double Vax = -va[2];
        double Vip = std::hypot(va[0], va[1]);
        const double psi = std::atan2(va[1], va[0]);
        const double c = std::cos(psi), sn = std::sin(psi);
        // lookup
        Vip = std::fabs(Vip);
        const double V = std::hypot(Vax, Vip);
        const double ut = Om * radius;
        const double vt2 = ut * ut + V * V;
        const double vtot = std::sqrt(vt2);
        const double xi = std::atan2(V, ut);
        const double th = std::atan2(Vip, Vax);
        const double lv = std::log(std::max(vtot * rho / rho_ref, 1e-9));
        int i, j, k;
        double a, b, cc;
        locate(t_xi, xi, i, a);
        locate(t_th, th, j, b);
        locate(t_lv, lv, k, cc);
        double acc[6] = {0, 0, 0, 0, 0, 0};
        const double wa[2] = {1 - a, a}, wb[2] = {1 - b, b}, wc[2] = {1 - cc, cc};
        for (int di = 0; di < 2; ++di)
            for (int dj = 0; dj < 2; ++dj)
                for (int dk = 0; dk < 2; ++dk) {
                    const double wt = wa[di] * wb[dj] * wc[dk];
                    const double* C = &coef[((size_t(i + di) * nt + (j + dj)) * nv + (k + dk)) * 6];
                    for (int n = 0; n < 6; ++n) acc[n] = acc[n] + wt * C[n];
                }
        const double qd = rho * area * vt2;
        const double qm = qd * radius;
        const double H = acc[0] * qd, S = acc[1] * qd, T = acc[2] * qd;
        const double Mx = acc[3] * qm, My = acc[4] * qm, Q = acc[5] * qm;
        force = V3{{H * c - S * sn, s * (H * sn + S * c), T}};
        moment = V3{{s * (Mx * c - My * sn), Mx * sn + My * c, -s * Q}};
    }

    // ---------------------------------------------------------------- FlightVehicle._rotors
    void rotors(const double* omega, const V3& v_b, const V3& w, V3& F, V3& M, V3& Fw, double* thrust) const {
        F = V3{{0, 0, 0}};
        M = V3{{0, 0, 0}};
        Fw = V3{{0, 0, 0}};
        for (int i : order) {
            // RotorMount.air_velocity: R^T ((0 - v_body) - w x p)
            const V3 wp = cross(w, mp[i]);
            const V3 v{{(0.0 - v_b[0]) - wp[0], (0.0 - v_b[1]) - wp[1], (0.0 - v_b[2]) - wp[2]}};
            const V3 va = mtv(mR[i], v);
            V3 fr, mr;
            rotor_forces(omega[i], va, sgn[i], fr, mr);
            // RotorMount.to_body
            const V3 fb = mv(mR[i], fr);
            const V3 mb = add(mv(mR[i], mr), cross(mp[i], fb));
            F = add(F, fb);
            M = add(M, mb);
            const double T = fr[2];
            thrust[i] = T;
            if (wake_area[i] > 0.0 && T > 0.0) {
                const double vax = -va[2];
                const double vi = vax >= 0 ? -0.5 * vax + std::sqrt(0.25 * vax * vax + T / (2.0 * rho * area))
                                           : std::sqrt(T / (2.0 * rho * area));
                const double wv = WAKE_FACTOR * vi;
                const double fs = -0.5 * rho * (wv * wv) * WAKE_CD * wake_area[i];
                const V3 f{{fs * mR[i].a[0][2], fs * mR[i].a[1][2], fs * mR[i].a[2][2]}};
                Fw = add(Fw, f);
                M = add(M, cross(mp[i], f));
            }
        }
        F = add(F, Fw);
    }

    // ---------------------------------------------------------------- X500Airframe.wrench
    void airframe(const V3& v_rel, V3& F, V3& M) const {
        const double vx = v_rel[0], vy = v_rel[1], vz = v_rel[2];
        const double V2 = vx * vx + vy * vy + vz * vz;
        if (V2 < 1e-12) {
            F = V3{{0, 0, 0}};
            M = V3{{0, 0, 0}};
            return;
        }
        const double V = std::sqrt(V2);
        const double psi_deg = std::atan2(vy, vx) * RAD_TO_DEG;
        const double theta_deg = std::asin(std::max(-1.0, std::min(1.0, vz / V))) * RAD_TO_DEG;
        int it, ip;
        double tt, tp;
        bracket(af_th, theta_deg, it, tt);
        bracket(af_psi, py_mod(psi_deg + 180.0, 360.0) - 180.0, ip, tp);
        const size_t np_ = af_psi.size();
        auto T = [&](int a, int b) { return &af_T[(size_t(a) * np_ + b) * 7]; };
        double t[7];
        for (int n = 0; n < 7; ++n) {
            const double r0 = (1 - tp) * T(it, ip)[n] + tp * T(it, ip + 1)[n];
            const double r1 = (1 - tp) * T(it + 1, ip)[n] + tp * T(it + 1, ip + 1)[n];
            t[n] = (1 - tt) * r0 + tt * r1;
        }
        const double p = psi_deg * DEG_TO_RAD, h = theta_deg * DEG_TO_RAD;
        const double d[3] = {std::cos(h) * std::cos(p), std::cos(h) * std::sin(p), std::sin(h)};
        double c[6];
        for (int n = 0; n < 3; ++n) c[n] = -t[0] * d[n] + t[1 + n];
        for (int n = 0; n < 3; ++n) c[3 + n] = t[4 + n];
        const double qS = 0.5 * af_rho * V2 * af_S;
        for (int n = 0; n < 3; ++n) F[n] = qS * c[n] * 1.0;
        for (int n = 0; n < 3; ++n) M[n] = qS * c[3 + n] * af_L;
    }

    // ---------------------------------------------------------------- FlightVehicle._contact
    int contact(const M3& R, const V3& p, const V3& v, const V3& w_world, V3& F, V3& M) const {
        F = V3{{0, 0, 0}};
        M = V3{{0, 0, 0}};
        int n = 0;
        const size_t np_ = pts.size();
        std::vector<V3> X(np_);
        for (size_t i = 0; i < np_; ++i) {
            const V3& q = pts[i];
            for (int r = 0; r < 3; ++r) X[i][r] = p[r] + (q[0] * R.a[r][0] + q[1] * R.a[r][1] + q[2] * R.a[r][2]);
        }
        for (size_t b = 0; b < box_lo.size(); ++b) {
            const V3 &lo = box_lo[b], &hi = box_hi[b];
            for (size_t i = 0; i < np_; ++i) {
                const V3& x = X[i];
                const bool inside = x[0] >= lo[0] && x[1] >= lo[1] && x[0] <= hi[0] && x[1] <= hi[1] && x[2] < hi[2] &&
                                    x[2] > hi[2] - 0.1;
                if (!inside) continue;
                const V3 r = sub(x, p);
                const V3 vel = add(v, cross(w_world, r));
                const double d = hi[2] - x[2];
                const double fn = std::max(k_c * d - c_c * vel[2], 0.0);
                const V3 vt{{vel[0], vel[1], 0.0}};
                const double s = norm(vt);
                V3 ft{{0, 0, 0}};
                if (s > 1e-9) {
                    const double m = -std::min(mu_c * fn, c_c * 4.0 * s);
                    for (int k = 0; k < 3; ++k) ft[k] = m * vt[k] / s;
                }
                const V3 f = add(V3{{0.0, 0.0, fn}}, ft);
                F = add(F, f);
                M = add(M, cross(r, f));
                ++n;
            }
        }
        return n;
    }

    // ---------------------------------------------------------------- one FlightVehicle.step
    // x: p(3) v(3) q(4) w(3) omega(N) omega_dot(N); info: F_rotor M_rotor F_air M_air F_wake F_contact thrust(N) n
    void step(const double* cmd_in, const V3& f_ext, const V3& m_ext, double mass, const M3& I, const M3& I_inv,
              double* x, double* info) const {
        double* p = x;
        double* v = x + 3;
        double* q = x + 6;
        double* w = x + 10;
        double* omega = x + 13;
        double* omega_dot = x + 13 + N;
        const M3 R = quat_to_matrix(q);
        // MotorBank.step
        for (int i = 0; i < N; ++i) {
            const double cmd = clip(cmd_in[i], 0.0, omega_max[i]);
            const double tau = cmd > omega[i] ? tau_up[i] : tau_down[i];
            const double nw = cmd + (omega[i] - cmd) * std::exp(-dt / tau);
            omega_dot[i] = (nw - omega[i]) / dt;
            omega[i] = nw;
        }
        const V3 vw{{v[0] - 0.0, v[1] - 0.0, v[2] - 0.0}};
        const V3 v_b = mtv(R, vw);
        const V3 W{{w[0], w[1], w[2]}};
        V3 Fr, Mr, Fw;
        double* thrust = info + 18;
        rotors(omega, v_b, W, Fr, Mr, Fw, thrust);
        // MotorBank.airframe_moment
        V3 hs{{0, 0, 0}}, hd{{0, 0, 0}};
        for (int i = 0; i < N; ++i) {
            const double a = inertia[i] * omega[i], b = inertia[i] * omega_dot[i];
            const V3 h = scale(a, spin[i]), hdi = scale(b, spin[i]);
            if (i == 0) {
                hs = h;
                hd = hdi;
            } else {
                hs = add(hs, h);
                hd = add(hd, hdi);
            }
        }
        const V3 hx = cross(W, hs);
        for (int k = 0; k < 3; ++k) Mr[k] = Mr[k] + -(hd[k] + hx[k]);
        V3 Fa, Ma;
        airframe(v_b, Fa, Ma);
        V3 Fc, Mc;
        const V3 P{{p[0], p[1], p[2]}}, Vv{{v[0], v[1], v[2]}};
        const int nc = contact(R, P, Vv, mv(R, W), Fc, Mc);
        const V3 RF = mv(R, add(Fr, Fa));
        V3 F_world{{RF[0] + Fc[0] + 0.0, RF[1] + Fc[1] + 0.0, RF[2] + Fc[2] + -G * mass}};
        V3 M_body = add(add(Mr, Ma), mtv(R, Mc));
        F_world = add(F_world, f_ext);
        M_body = add(M_body, mtv(R, m_ext));
        // semi-implicit Euler
        const V3 gyro = cross(W, mv(I, W));
        const V3 wd = mv(I_inv, sub(M_body, gyro));
        for (int k = 0; k < 3; ++k) w[k] = w[k] + dt * wd[k];
        for (int k = 0; k < 3; ++k) v[k] = v[k] + dt * F_world[k] / mass;
        for (int k = 0; k < 3; ++k) p[k] = p[k] + dt * v[k];
        // quat_exp(w, dt), quat_mul, normalise
        const V3 Wn{{w[0], w[1], w[2]}};
        const double nw = norm(Wn);
        const double th = nw * dt;
        double e[4];
        if (th < 1e-12) {
            e[0] = 1.0;
            e[1] = 0.5 * w[0] * dt;
            e[2] = 0.5 * w[1] * dt;
            e[3] = 0.5 * w[2] * dt;
        } else {
            const double s = std::sin(0.5 * th);
            e[0] = std::cos(0.5 * th);
            for (int k = 0; k < 3; ++k) e[1 + k] = (w[k] / nw) * s;
        }
        const double w1 = q[0], x1 = q[1], y1 = q[2], z1 = q[3];
        const double w2 = e[0], x2 = e[1], y2 = e[2], z2 = e[3];
        double qn[4] = {w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2};
        const double nq = std::sqrt(qn[0] * qn[0] + qn[1] * qn[1] + qn[2] * qn[2] + qn[3] * qn[3]);
        for (int k = 0; k < 4; ++k) q[k] = qn[k] / nq;
        for (int k = 0; k < 3; ++k) {
            info[k] = Fr[k];
            info[3 + k] = Mr[k];
            info[6 + k] = Fa[k];
            info[9 + k] = Ma[k];
            info[12 + k] = Fw[k];
            info[15 + k] = Fc[k];
        }
        info[18 + N] = nc;
    }

    // ---------------------------------------------------------------- n flight steps
    // refs: (n, 9) p_ref v_ref a_ref per step; ctl: int_p(3) int_w(3) (in/out); x: state (in/out); info (out)
    // ctrl: (n, N) out, the commands of every step (for checks)
    void fly(CArr refs, double yaw_ref, CArr f_ext, CArr m_ext, double mass, double extra_mass, CArr I_, CArr I_inv_,
             WArr x, WArr ctl, WArr info, WArr cmd_out, bool with_ctrl) const {
        need(refs.ndim() == 2 && refs.shape(1) == 9, "refs: (n, 9)");
        need(x.size() == size_t(13 + 2 * N) && ctl.size() == 6 && info.size() == size_t(19 + N), "state sizes");
        const size_t n = refs.shape(0);
        need(cmd_out.size() >= n * N, "cmd_out: (n, N)");
        M3 I, Ii;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) {
                I.a[r][c] = I_.data()[3 * r + c];
                Ii.a[r][c] = I_inv_.data()[3 * r + c];
            }
        const V3 fe{{f_ext.data()[0], f_ext.data()[1], f_ext.data()[2]}};
        const V3 me{{m_ext.data()[0], m_ext.data()[1], m_ext.data()[2]}};
        double* X = x.data();
        double* C = ctl.data();
        double* cmd = cmd_out.data();
        for (size_t s = 0; s < n; ++s) {
            double* u = cmd + s * N;
            if (with_ctrl)
                control(refs.data() + 9 * s, yaw_ref, mass, extra_mass, I, X, X + 3, X + 6, X + 10, C, C + 3, u);
            step(u, fe, me, mass, I, Ii, X, info.data());
        }
    }
};

// ==================================================================== Fin Ray gripper (src.aero.gripper)
// The per-coupling-step geometry and loads of FinRayGripper (finger_frame, faces, generalised_loads /
// update_deflection, wrench) and DroneDeliverySim._cops, operation by operation as the Python reference.
struct GripperCore {
    double W, H, x0, x1, xc, root_z, belly_z, rail_t, carriage_h, rail_m, carriage_m, finger_m, finger_L;

    GripperCore(double W_, double H_, double x0_, double x1_, double xc_, double root_z_, double belly_z_,
                double rail_t_, double carriage_h_, double rail_m_, double carriage_m_, double finger_m_,
                double finger_L_)
        : W(W_), H(H_), x0(x0_), x1(x1_), xc(xc_), root_z(root_z_), belly_z(belly_z_), rail_t(rail_t_),
          carriage_h(carriage_h_), rail_m(rail_m_), carriage_m(carriage_m_), finger_m(finger_m_), finger_L(finger_L_) {}

    static void pose(const double* T, M3& R, V3& p) {
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) R.a[r][c] = T[4 * r + c];
            p[r] = T[4 * r + 3];
        }
    }

    // FinRayGripper.finger_frame: world rotation (finger x, y, z) and origin
    void frame(int side, const M3& TR, const V3& Tp, double gap, M3& R, V3& o) const {
        const double sd = static_cast<double>(side);
        const V3 xf{{0.0, 0.0, -1.0}}, yf{{0.0, -sd, 0.0}};
        const V3 zf = cross(xf, yf);
        M3 Rb;
        for (int i = 0; i < 3; ++i) {
            Rb.a[i][0] = xf[i];
            Rb.a[i][1] = yf[i];
            Rb.a[i][2] = zf[i];
        }
        const double hh = 0.5 * H;
        const V3 ob{{0.0 - hh * zf[0], sd * (0.5 * gap + W) - hh * zf[1], root_z - hh * zf[2]}};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) R.a[i][j] = TR.a[i][0] * Rb.a[0][j] + TR.a[i][1] * Rb.a[1][j] + TR.a[i][2] * Rb.a[2][j];
        o = add(mv(TR, ob), Tp);
    }

    // FinRayGripper.faces: (2, 12) centre and rotation (columns e1, e2, n; row-major) of the left and right face
    void faces(CArr T, double gap, CArr q, WArr out) const {
        need(T.size() == 16 && q.size() == 6 && out.size() == 24, "faces: T (4, 4), q (2, 3), out (2, 12)");
        M3 TR;
        V3 Tp;
        pose(T.data(), TR, Tp);
        for (int k = 0; k < 2; ++k) {
            const int side = k == 0 ? +1 : -1;
            M3 R;
            V3 o;
            frame(side, TR, Tp, gap, R, o);
            const double dn = q.data()[3 * k], th = q.data()[3 * k + 1], dt = q.data()[3 * k + 2];
            const V3 loc{{0.5 * (x0 + x1) + dt, W - dn - th * (0.5 * (x0 + x1) - xc), 0.5 * H}};
            const V3 c = add(o, mv(R, loc));
            V3 e1p{{R.a[0][0] - th * R.a[0][1], R.a[1][0] - th * R.a[1][1], R.a[2][0] - th * R.a[2][1]}};
            const double n1 = norm(e1p);
            for (int i = 0; i < 3; ++i) e1p[i] /= n1;
            V3 np_ = cross(e1p, V3{{-R.a[0][2], -R.a[1][2], -R.a[2][2]}});
            const double n2 = norm(np_);
            for (int i = 0; i < 3; ++i) np_[i] /= n2;
            const V3 e2 = cross(np_, e1p);
            double* d = out.data() + 12 * k;
            for (int i = 0; i < 3; ++i) {
                d[i] = c[i];
                d[3 + 3 * i] = e1p[i];
                d[3 + 3 * i + 1] = e2[i];
                d[3 + 3 * i + 2] = np_[i];
            }
        }
    }

    // FinRayGripper.generalised_loads + update_deflection: g (2, 3) and the explicit deflection q = Ce g (2, 3)
    void deflect(CArr T, double gap, CArr F, CArr cop, CArr has_cop, CArr Ce, WArr g_out, WArr q_out) const {
        need(T.size() == 16 && F.size() == 6 && cop.size() == 6 && has_cop.size() == 2 && Ce.size() == 9 &&
                 g_out.size() == 6 && q_out.size() == 6, "deflect: sizes");
        M3 TR;
        V3 Tp;
        pose(T.data(), TR, Tp);
        for (int k = 0; k < 2; ++k) {
            const int side = k == 0 ? +1 : -1;
            M3 R;
            V3 o;
            frame(side, TR, Tp, gap, R, o);
            const double* f = F.data() + 3 * k;
            const V3 Ff{{-f[0], -f[1], -f[2]}};
            const double N = -(Ff[0] * R.a[0][1] + Ff[1] * R.a[1][1] + Ff[2] * R.a[2][1]);
            const double Tt = Ff[0] * R.a[0][0] + Ff[1] * R.a[1][0] + Ff[2] * R.a[2][0];
            double x_cop = xc;
            if (has_cop.data()[k] != 0.0) {
                const double* cp = cop.data() + 3 * k;
                const V3 d{{cp[0] - o[0], cp[1] - o[1], cp[2] - o[2]}};
                x_cop = R.a[0][0] * d[0] + R.a[1][0] * d[1] + R.a[2][0] * d[2];
            }
            double g[3] = {N, N * (x_cop - xc), Tt};
            if (g[0] <= 0.0) g[0] = g[1] = g[2] = 0.0;
            const double* C = Ce.data();
            for (int i = 0; i < 3; ++i) {
                g_out.data()[3 * k + i] = g[i];
                q_out.data()[3 * k + i] = C[3 * i] * g[0] + C[3 * i + 1] * g[1] + C[3 * i + 2] * g[2];
            }
        }
    }

    // FinRayGripper.wrench: world force and moment about the base_link origin, out (6,)
    void wrench(CArr T, double gap, CArr force, CArr cop, CArr has_cop, WArr out) const {
        need(T.size() == 16 && force.size() == 6 && cop.size() == 6 && has_cop.size() == 2 && out.size() == 6,
             "wrench: sizes");
        M3 TR;
        V3 Tp;
        pose(T.data(), TR, Tp);
        V3 F{{0, 0, 0}}, M{{0, 0, 0}};
        for (int k = 0; k < 2; ++k) {
            const int side = k == 0 ? +1 : -1;
            const double* fp = force.data() + 3 * k;
            if (fp[0] == 0.0 && fp[1] == 0.0 && fp[2] == 0.0) continue;  // not np.any(f)
            const V3 f{{fp[0], fp[1], fp[2]}};
            V3 r;
            if (has_cop.data()[k] != 0.0) {
                const double* cp = cop.data() + 3 * k;
                r = V3{{cp[0] - Tp[0], cp[1] - Tp[1], cp[2] - Tp[2]}};
            } else {
                M3 R;
                V3 o;
                frame(side, TR, Tp, gap, R, o);
                r = sub(add(o, mv(R, V3{{xc, W, 0.5 * H}})), Tp);
            }
            F = add(F, f);
            M = add(M, cross(r, f));
        }
        // centre_of_mass (mass_points: rail, then carriage and finger of the left and the right side)
        const double fz = root_z - 0.5 * finger_L, cz = root_z + 0.5 * carriage_h, rz = belly_z - 0.5 * rail_t;
        V3 sp{{0.0 + rail_m * 0.0, 0.0 + rail_m * 0.0, 0.0 + rail_m * rz}};
        double sm = 0.0 + rail_m;
        for (int side = +1; side >= -1; side -= 2) {
            const double y = side * (0.5 * gap + 0.5 * W);
            const V3 pc{{0.0, y, cz}}, pf{{0.0, y, fz}};
            sp = add(sp, scale(carriage_m, pc));
            sm = sm + carriage_m;
            sp = add(sp, scale(finger_m, pf));
            sm = sm + finger_m;
        }
        const V3 com{{sp[0] / sm, sp[1] / sm, sp[2] / sm}};
        const V3 rc = mv(TR, com);
        const double mass = rail_m + 2.0 * (carriage_m + finger_m);
        M = add(M, cross(rc, V3{{0.0, 0.0, -G * mass}}));
        for (int i = 0; i < 3; ++i) {
            out.data()[i] = F[i];
            out.data()[3 + i] = M[i];
        }
    }

    // DroneDeliverySim._cops: penetration-weighted centre of pressure of the side nodes X (n, 3) behind each
    // face (faces: (2, 12) as from faces(), half (2, 2)); cop (2, 3), has (2,) 1 where a node is behind the face
    static void cops(CArr X, CArr faces, CArr half, WArr cop, WArr has) {
        need(X.ndim() == 2 && X.shape(1) == 3 && faces.size() == 24 && half.size() == 4 && cop.size() == 6 &&
                 has.size() == 2, "cops: sizes");
        const size_t n = X.shape(0);
        const double* x = X.data();
        for (int k = 0; k < 2; ++k) {
            const double* f = faces.data() + 12 * k;
            const double* R = f + 3;  // row-major, columns e1, e2, n
            const double a1 = half.data()[2 * k], a2 = half.data()[2 * k + 1];
            double sw = 0.0, sw1 = 0.0, sw2 = 0.0;
            for (size_t i = 0; i < n; ++i) {
                const double r0 = x[3 * i] - f[0], r1 = x[3 * i + 1] - f[1], r2 = x[3 * i + 2] - f[2];
                const double gp = r0 * R[2] + r1 * R[5] + r2 * R[8];
                const double s1 = r0 * R[0] + r1 * R[3] + r2 * R[6];
                const double s2 = r0 * R[1] + r1 * R[4] + r2 * R[7];
                const double w = (gp < 0.0 && std::fabs(s1) <= a1 && std::fabs(s2) <= a2) ? -gp : 0.0;
                sw += w;
                sw1 += w * s1;
                sw2 += w * s2;
            }
            if (sw <= 0.0) {
                has.data()[k] = 0.0;
                for (int i = 0; i < 3; ++i) cop.data()[3 * k + i] = 0.0;
                continue;
            }
            has.data()[k] = 1.0;
            const double cs1 = sw1 / sw, cs2 = sw2 / sw;
            for (int i = 0; i < 3; ++i) cop.data()[3 * k + i] = f[i] + cs1 * R[3 * i] + cs2 * R[3 * i + 1];
        }
    }
};

NB_MODULE(_flight_native, m) {
    nb::class_<GripperCore>(m, "GripperCore")
        .def(nb::init<double, double, double, double, double, double, double, double, double, double, double, double,
                      double>(),
             "W"_a, "H"_a, "x0"_a, "x1"_a, "xc"_a, "root_z"_a, "belly_z"_a, "rail_thickness"_a, "carriage_height"_a,
             "rail_mass"_a, "carriage_mass"_a, "finger_mass"_a, "finger_length"_a)
        .def("faces", &GripperCore::faces, "T"_a, "gap"_a, "q"_a, "out"_a)
        .def("deflect", &GripperCore::deflect, "T"_a, "gap"_a, "F"_a, "cop"_a, "has_cop"_a, "Ce"_a, "g"_a, "q"_a)
        .def("wrench", &GripperCore::wrench, "T"_a, "gap"_a, "force"_a, "cop"_a, "has_cop"_a, "out"_a)
        .def_static("cops", &GripperCore::cops, "X"_a, "faces"_a, "half"_a, "cop"_a, "has"_a);
    m.doc() = "Native flight steps of the PX4 x500 (src/aero/flight_native.py; Python reference: src/aero/dynamics.py, control.py)";
    nb::class_<FlightCore>(m, "FlightCore")
        .def(nb::init<double, double, CArr, CArr, CArr, CArr, CArr, CArr, CArr, CArr, double, double, double, CArr,
                      CArr, CArr, CArr, CArr, CArr, CArr, CArr, double, double, double, CArr, CArr, CArr, double,
                      double, double, CArr, CArr, CArr, double>())
        .def("fly", &FlightCore::fly, "refs"_a, "yaw_ref"_a, "f_ext"_a, "m_ext"_a, "mass"_a, "extra_mass"_a, "I"_a,
             "I_inv"_a, "x"_a, "ctl"_a, "info"_a, "cmd"_a, "with_ctrl"_a,
             "n flight steps (controller + FlightVehicle.step); x, ctl, info, cmd written in place")
        .def_ro("n_rotors", &FlightCore::N);
}
