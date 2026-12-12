// Port of src/nonlinear/face_contact.py (compiled path) and src/nonlinear/contact_kernels.py.
#include "fem_native.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace femn {

Face unpack_face(const double* p) {
    Face f;
    std::memcpy(f.c0, p, 3 * sizeof(double));
    std::memcpy(f.R0, p + 3, 9 * sizeof(double));
    std::memcpy(f.c1, p + 12, 3 * sizeof(double));
    std::memcpy(f.R1, p + 15, 9 * sizeof(double));
    f.half0 = p[24];
    f.half1 = p[25];
    f.band = p[26];
    f.depth = p[27];
    f.eps = p[28];
    f.epst = p[29];
    f.mu = p[30];
    f.finite = p[31] != 0.0;
    // Packed slot 32 is reserved for ABI compatibility.
    f.tau_t = p[33];
    return f;
}

std::vector<Face> unpack_faces(const double* p, int K) {
    std::vector<Face> out;
    out.reserve(K);
    for (int k = 0; k < K; ++k) out.push_back(unpack_face(p + FACE_PARAMS * k));
    return out;
}

// ------------------------------------------------------------------ rotations (scipy conventions)
static void quat_from_matrix(const double* m, double q[4]) {
    // scipy.spatial.transform.Rotation.from_matrix (Markley): q = (x, y, z, w)
    const double tr = m[0] + m[4] + m[8];
    const double dec[4] = {m[0], m[4], m[8], tr};
    int choice = 0;
    for (int i = 1; i < 4; ++i)
        if (dec[i] > dec[choice]) choice = i;
    if (choice != 3) {
        const int i = choice, j = (i + 1) % 3, k = (j + 1) % 3;
        q[i] = 1.0 - dec[3] + 2.0 * m[3 * i + i];
        q[j] = m[3 * j + i] + m[3 * i + j];
        q[k] = m[3 * k + i] + m[3 * i + k];
        q[3] = m[3 * k + j] - m[3 * j + k];
    } else {
        q[0] = m[3 * 2 + 1] - m[3 * 1 + 2];
        q[1] = m[3 * 0 + 2] - m[3 * 2 + 0];
        q[2] = m[3 * 1 + 0] - m[3 * 0 + 1];
        q[3] = 1.0 + dec[3];
    }
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    for (int i = 0; i < 4; ++i) q[i] /= n;
}

static void rotvec_from_quat(double q[4], double rv[3]) {
    if (q[3] < 0.0)
        for (int i = 0; i < 4; ++i) q[i] = -q[i];
    const double nv = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
    const double angle = 2.0 * std::atan2(nv, q[3]);
    double scale;
    if (angle <= 1e-3) {
        const double a2 = angle * angle;
        scale = 2.0 + a2 / 12.0 + 7.0 * a2 * a2 / 2880.0;
    } else {
        scale = angle / std::sin(angle / 2.0);
    }
    for (int i = 0; i < 3; ++i) rv[i] = scale * q[i];
}

static void matrix_from_rotvec(const double rv[3], double m[9]) {
    const double angle = std::sqrt(rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2]);
    double scale;
    if (angle <= 1e-3) {
        const double a2 = angle * angle;
        scale = 0.5 - a2 / 48.0 + a2 * a2 / 3840.0;
    } else {
        scale = std::sin(angle / 2.0) / angle;
    }
    const double x = scale * rv[0], y = scale * rv[1], z = scale * rv[2], w = std::cos(angle / 2.0);
    const double x2 = x * x, y2 = y * y, z2 = z * z, w2 = w * w;
    const double xy = x * y, zw = z * w, xz = x * z, yw = y * w, yz = y * z, xw = x * w;
    m[0] = x2 - y2 - z2 + w2;
    m[4] = -x2 + y2 - z2 + w2;
    m[8] = -x2 - y2 + z2 + w2;
    m[1] = 2.0 * (xy - zw);
    m[2] = 2.0 * (xz + yw);
    m[3] = 2.0 * (xy + zw);
    m[5] = 2.0 * (yz - xw);
    m[6] = 2.0 * (xz - yw);
    m[7] = 2.0 * (yz + xw);
}

static void matmul3(const double* A, const double* B, double* C) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) C[3 * i + j] = A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j];
}

void interpolate_pose(const Face& f, double t, double c[3], double R[9]) {
    for (int i = 0; i < 3; ++i) c[i] = (1.0 - t) * f.c0[i] + t * f.c1[i];
    if (t == 0.0) {
        std::memcpy(R, f.R0, 9 * sizeof(double));
        return;
    }
    if (t == 1.0) {
        std::memcpy(R, f.R1, 9 * sizeof(double));
        return;
    }
    bool equal = true;
    for (int i = 0; i < 9; ++i) equal = equal && (f.R0[i] == f.R1[i]);
    double dR[9];  // R0^T R1
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            dR[3 * i + j] = f.R0[i] * f.R1[j] + f.R0[3 + i] * f.R1[3 + j] + f.R0[6 + i] * f.R1[6 + j];
    double dev = 0.0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) dev = std::max(dev, std::abs(dR[3 * i + j] - (i == j ? 1.0 : 0.0)));
    if (equal || dev < 1e-15) {  // pure translation (the usual case)
        std::memcpy(R, f.R0, 9 * sizeof(double));
        return;
    }
    double q[4], rv[3], E[9];
    quat_from_matrix(dR, q);
    rotvec_from_quat(q, rv);
    for (int i = 0; i < 3; ++i) rv[i] *= t;
    matrix_from_rotvec(rv, E);
    matmul3(f.R0, E, R);
}

// ------------------------------------------------------------------ point kernel
static inline void window(double xi, double a, double b, double& S, double& dS1, double& d2S1) {
    // contact_kernels._window
    if (!std::isfinite(a)) {
        S = 1.0;
        dS1 = 0.0;
        d2S1 = 0.0;
        return;
    }
    if (b <= 0.0) {
        S = std::abs(xi) <= a ? 1.0 : 0.0;
        dS1 = 0.0;
        d2S1 = 0.0;
        return;
    }
    const double s = (a - std::abs(xi)) / b;
    const double sc = std::min(std::max(s, 0.0), 1.0);
    S = sc * sc * sc * (10.0 - 15.0 * sc + 6.0 * sc * sc);
    if (s <= 0.0 || s >= 1.0) {
        dS1 = 0.0;
        d2S1 = 0.0;
        return;
    }
    const double dS = 30.0 * sc * sc * (sc - 1.0) * (sc - 1.0);
    const double d2S = 60.0 * sc * (2.0 * sc - 1.0) * (sc - 1.0);
    const double sg = xi > 0.0 ? 1.0 : (xi < 0.0 ? -1.0 : 0.0);
    dS1 = -sg * dS / b;
    d2S1 = d2S / (b * b);
}

Surface::Surface(int n_local, const double* X_, int F_, const int64_t* tris_, const double* N_, const double* dA_)
    : nl(n_local), F(F_), X(X_, X_ + 3 * n_local), tris(6 * F_), N(N_, N_ + 6 * NQ), dA(dA_, dA_ + NQ * F_) {
    for (int i = 0; i < 6 * F; ++i) tris[i] = static_cast<int32_t>(tris_[i]);
}

void Surface::quadrature_points(const double* u, const int32_t* faces, int nf, double* xq) const {
    // x_q = sum_a N_qa (X_a + u_a), summed over a in order from 0 (the same operations per entry as accumulating
    // into a zeroed array node by node), in registers per face
    double Nt[6][NQ];
    for (int a = 0; a < 6; ++a)
        for (int q = 0; q < NQ; ++q) Nt[a][q] = N[6 * q + a];
    for (int r = 0; r < nf; ++r) {
        const int fi = faces ? faces[r] : r;
        double xn[6][3];
        for (int a = 0; a < 6; ++a) {
            const int j = tris[6 * fi + a];
            xn[a][0] = X[3 * j] + u[3 * j];
            xn[a][1] = X[3 * j + 1] + u[3 * j + 1];
            xn[a][2] = X[3 * j + 2] + u[3 * j + 2];
        }
        double acc[3][NQ];
        for (int i = 0; i < 3; ++i)
            for (int q = 0; q < NQ; ++q) acc[i][q] = 0.0 + Nt[0][q] * xn[0][i];
        for (int a = 1; a < 6; ++a)
            for (int i = 0; i < 3; ++i)
                for (int q = 0; q < NQ; ++q) acc[i][q] += Nt[a][q] * xn[a][i];
        double* xr = xq + 3 * NQ * r;
        for (int q = 0; q < NQ; ++q)
            for (int i = 0; i < 3; ++i) xr[3 * q + i] = acc[i][q];
    }
}

void Surface::face_points(const double* xq, const int32_t* faces, int nf, const double* c, const double* R,
                          const Face& fp, const FaceHistory& hist, double h, bool tangent, double* f, double* Kf,
                          uint8_t* active, int8_t* state, double* tT, double* gdot, double& energy, double ftot[3],
                          int& n_act, int& n_slip, double& max_pen, FaceInfo* imp, const int32_t* sub,
                          int nsub, PointTangents* pt) const {
    const double e1[3] = {R[0], R[3], R[6]};
    const double e2[3] = {R[1], R[4], R[7]};
    const double n[3] = {R[2], R[5], R[8]};
    const bool finite = fp.finite && fp.band >= 0.0;
    const bool use_grad = finite && fp.band > 0.0;
    const double eps = fp.eps, epst = fp.epst, mu = fp.mu, depth = fp.depth;
    // damping (h <= 0: none): optional tangential dashpot on the stick spring
    const bool damp = h > 0.0;
    const double tau_t = damp ? fp.tau_t : 0.0;
    const double kT = damp ? 1.0 + tau_t / h : 1.0;  // d t_tr / dx = -eps_T kT P_T
    const double* anchor = hist.anchor;
    energy = 0.0;
    ftot[0] = ftot[1] = ftot[2] = 0.0;
    n_act = 0;
    n_slip = 0;
    max_pen = 0.0;
    double k_n = 0.0, t_hit = std::numeric_limits<double>::infinity();
    int n_imp = 0;
    double tau[3] = {0, 0, 0}, D[3][3] = {}, gw[3] = {0, 0, 0}, dpc[3] = {0, 0, 0};
    double mom[3] = {0.0, 0.0, 0.0};
    const int nrow = sub ? nsub : nf;
    for (int jr = 0; jr < nrow; ++jr) {
        const int r = sub ? sub[jr] : jr;
        const int fi = faces ? faces[r] : r;
        for (int q = 0; q < NQ; ++q) {
            const int pq = NQ * r + q;
            const int hq = NQ * fi + q;  // index in the history arrays
            state[pq] = 0;
            if (gdot) gdot[pq] = 0.0;
            double* tt = tT + 3 * pq;
            tt[0] = tt[1] = tt[2] = 0.0;
            const double* x = xq + 3 * pq;
            const double d0 = x[0] - c[0], d1 = x[1] - c[1], d2 = x[2] - c[2];
            const double g = d0 * n[0] + d1 * n[1] + d2 * n[2];
            if (damp && g >= 0.0) {  // in front of the face: approaching fast enough?
                const double gd = (hist.gap0[hq] - g) / h;
                if (gd > V_IMPACT) {
                    bool inside = true;
                    if (finite) {
                        double wa, wb, a1, a2;
                        window(d0 * e1[0] + d1 * e1[1] + d2 * e1[2], fp.half0, fp.band, wa, a1, a2);
                        window(d0 * e2[0] + d1 * e2[1] + d2 * e2[2], fp.half1, fp.band, wb, a1, a2);
                        inside = wa * wb > 0.0;
                    }
                    if (inside && g / gd < t_hit) t_hit = g / gd;
                }
            }
            if (!(g < 0.0 && g > -depth)) continue;
            double w1, dw1, d2w1, w2, dw2, d2w2;
            if (finite) {
                window(d0 * e1[0] + d1 * e1[1] + d2 * e1[2], fp.half0, fp.band, w1, dw1, d2w1);
                window(d0 * e2[0] + d1 * e2[1] + d2 * e2[2], fp.half1, fp.band, w2, dw2, d2w2);
            } else {
                w1 = 1.0, dw1 = 0.0, d2w1 = 0.0, w2 = 1.0, dw2 = 0.0, d2w2 = 0.0;
            }
            const double w = w1 * w2;
            if (w <= 0.0) continue;
            const double p = -eps * g;
            const double q2 = p * p / (2.0 * eps);
            // normal damping p_d = p c delta_dot / v_ref, clamped to p + p_d >= 0 (no adhesion); the operation
            // order of contact_kernels.face_points
            for (int i = 0; i < 3; ++i) {
                gw[i] = use_grad ? (dw1 * w2 * e1[i] + w1 * dw2 * e2[i]) : 0.0;
                tau[i] = p * w * n[i] - q2 * gw[i];
                dpc[i] = -eps * w * n[i] + p * gw[i];  // d(p w)/dx
            }
            if (tangent) {
                for (int i = 0; i < 3; ++i)
                    for (int k = 0; k < 3; ++k) {
                        D[i][k] = -eps * w * n[i] * n[k];
                        if (use_grad) {
                            const double H = (d2w1 * w2 * e1[i] * e1[k] + w1 * d2w2 * e2[i] * e2[k] +
                                              dw1 * dw2 * (e1[i] * e2[k] + e2[i] * e1[k]));
                            D[i][k] += p * (n[i] * gw[k] + gw[i] * n[k]) - q2 * H;
                        }
                    }
            }
            if (damp) {
                const double ddot = (hist.gap0[hq] - g) / h;
                if (gdot) gdot[pq] = ddot;
                k_n += eps * w * dA[hq];
                if (std::abs(ddot) > V_IMPACT) n_imp += 1;

            }
            int st = 1;
            if (mu > 0.0) {
                const double* an = anchor + 3 * hq;
                const double ax = c[0] + R[0] * an[0] + R[1] * an[1] + R[2] * an[2];
                const double ay = c[1] + R[3] * an[0] + R[4] * an[1] + R[5] * an[2];
                const double az = c[2] + R[6] * an[0] + R[7] * an[1] + R[8] * an[2];
                const double r0 = x[0] - ax, r1 = x[1] - ay, r2 = x[2] - az;
                const double rn = r0 * n[0] + r1 * n[1] + r2 * n[2];
                const double s0 = r0 - rn * n[0], s1 = r1 - rn * n[1], s2 = r2 - rn * n[2];
                double t0, t1, t2;
                if (tau_t > 0.0) {  // t_tr = -eps_T (s + tau_T (s - s_prev) / h), s_prev = R sprev
                    const double* sp = hist.sprev + 3 * hq;
                    const double p0 = R[0] * sp[0] + R[1] * sp[1] + R[2] * sp[2];
                    const double p1 = R[3] * sp[0] + R[4] * sp[1] + R[5] * sp[2];
                    const double p2 = R[6] * sp[0] + R[7] * sp[1] + R[8] * sp[2];
                    t0 = -epst * (s0 + tau_t * (s0 - p0) / h);
                    t1 = -epst * (s1 + tau_t * (s1 - p1) / h);
                    t2 = -epst * (s2 + tau_t * (s2 - p2) / h);
                } else {
                    t0 = -epst * s0;
                    t1 = -epst * s1;
                    t2 = -epst * s2;
                }
                const double nt = std::sqrt(t0 * t0 + t1 * t1 + t2 * t2);
                const double pc = p * w;
                const bool slip = nt > mu * pc * (1.0 + SLIP_TOL);
                double ev[3] = {0.0, 0.0, 0.0};
                if (nt > 0.0) {
                    ev[0] = t0 / nt;
                    ev[1] = t1 / nt;
                    ev[2] = t2 / nt;
                }
                if (slip) {
                    st = 2;
                    tt[0] = mu * pc * ev[0];
                    tt[1] = mu * pc * ev[1];
                    tt[2] = mu * pc * ev[2];
                } else {
                    tt[0] = t0;
                    tt[1] = t1;
                    tt[2] = t2;
                }
                tau[0] += tt[0];
                tau[1] += tt[1];
                tau[2] += tt[2];
                if (tangent) {
                    const double fac = nt > 0.0 ? mu * pc * epst * kT / nt : 0.0;
                    for (int i = 0; i < 3; ++i)
                        for (int k = 0; k < 3; ++k) {
                            const double PT = (i == k ? 1.0 : 0.0) - n[i] * n[k];
                            if (slip) {
                                D[i][k] += -fac * (PT - ev[i] * ev[k]) + mu * ev[i] * dpc[k];
                            } else {
                                D[i][k] += -epst * kT * PT;
                            }
                        }
                }
            }
            state[pq] = static_cast<int8_t>(st);
            n_act += 1;
            if (st == 2) n_slip += 1;
            if (-g > max_pen) max_pen = -g;
            const double wq = dA[NQ * fi + q];
            energy += 0.5 * eps * wq * w * g * g;
            active[r] = 1;
            for (int i = 0; i < 3; ++i) ftot[i] += wq * tau[i];
            if (imp) {
                mom[0] += wq * (d1 * tau[2] - d2 * tau[1]);
                mom[1] += wq * (d2 * tau[0] - d0 * tau[2]);
                mom[2] += wq * (d0 * tau[1] - d1 * tau[0]);
            }
            if (tangent && pt) {
                pt->p.push_back(hq);
                pt->k.push_back(static_cast<int8_t>(pt->cur_k));
                for (int i = 0; i < 3; ++i)
                    for (int k = 0; k < 3; ++k) pt->D.push_back(wq * D[i][k]);
            }
            double* fr = f + 18 * r;
            for (int a = 0; a < 6; ++a) {
                const double Na = N[6 * q + a] * wq;
                for (int i = 0; i < 3; ++i) fr[3 * a + i] += Na * tau[i];
                if (tangent && Kf) {
                    double* Kr = Kf + 324 * r;
                    for (int b = 0; b < 6; ++b) {
                        const double Nab = Na * N[6 * q + b];
                        for (int i = 0; i < 3; ++i)
                            for (int k = 0; k < 3; ++k) Kr[18 * (3 * a + i) + 3 * b + k] += Nab * D[i][k];
                    }
                }
            }
        }
    }
    if (imp) {
        imp->k_n = k_n;
        imp->n_impact = n_imp;
        imp->t_hit = t_hit;
        for (int i = 0; i < 3; ++i) imp->moment[i] = mom[i];
    }
}

void Surface::evaluate(const double* u, double t, double h, bool tangent, const std::vector<Face>& faces,
                       const std::vector<FaceHistory>& hist, bool use_sel, const std::vector<int32_t>& sel,
                       EvalResult& out, PointTangents* pt) const {
    if (pt) pt->clear();
    const bool blocks = tangent && !pt;
    const int nf = use_sel ? static_cast<int>(sel.size()) : F;
    const int32_t* rows = use_sel ? sel.data() : nullptr;
    xq_buf_.resize(3 * NQ * nf);
    quadrature_points(u, rows, nf, xq_buf_.data());
    f_buf_.assign(18 * nf, 0.0);
    if (blocks && Kf_buf_.size() < 324 * static_cast<size_t>(nf)) Kf_buf_.assign(324 * nf, 0.0);  // kept zero between calls
    act_buf_.assign(nf, 0);
    st_buf_.resize(NQ * nf);
    tT_buf_.resize(3 * NQ * nf);
    const int K = static_cast<int>(faces.size());
    out.info.assign(K, FaceInfo());
    out.energy = 0.0;
    for (int k = 0; k < K; ++k) {
        double c[3], R[9];
        interpolate_pose(faces[k], t, c, R);
        FaceInfo& fi = out.info[k];
        double e;
        if (pt) pt->cur_k = k;
        face_points(xq_buf_.data(), rows, nf, c, R, faces[k], hist[k], h, tangent, f_buf_.data(),
                    blocks ? Kf_buf_.data() : nullptr, act_buf_.data(), st_buf_.data(), tT_buf_.data(), nullptr, e,
                    fi.force, fi.n_active, fi.n_slip, fi.max_pen, &fi, nullptr, 0, pt);
        out.energy += e;
        fi.normal[0] = R[2];
        fi.normal[1] = R[5];
        fi.normal[2] = R[8];
    }
    out.fl.assign(3 * nl, 0.0);
    for (int r = 0; r < nf; ++r) {
        const int fi = rows ? rows[r] : r;
        for (int a = 0; a < 6; ++a) {
            const int j = tris[6 * fi + a];
            for (int i = 0; i < 3; ++i) out.fl[3 * j + i] += f_buf_[18 * r + 3 * a + i];
        }
    }
    out.act.clear();
    out.Ke.clear();
    for (int r = 0; r < nf; ++r) {
        if (!act_buf_[r]) continue;
        out.act.push_back(rows ? rows[r] : r);
        if (blocks) {
            double* Kr = Kf_buf_.data() + 324 * static_cast<size_t>(r);
            out.Ke.insert(out.Ke.end(), Kr, Kr + 324);
            std::fill(Kr, Kr + 324, 0.0);
        }
    }
}

void Surface::margins(const double* xq, const int32_t* faces, int nf, const double* c, const double* R, const Face& fp,
                      const FaceHistory& hist, double h, bool need_hit, double* m) const {
    const double e1[3] = {R[0], R[3], R[6]};
    const double e2[3] = {R[1], R[4], R[7]};
    const double n[3] = {R[2], R[5], R[8]};
    const bool finite = fp.finite && fp.band >= 0.0;
    const bool damp = h > 0.0;
    const double inf = std::numeric_limits<double>::infinity();
    for (int r = 0; r < nf; ++r) {
        const int fi = faces ? faces[r] : r;
        double mr = inf;
        for (int q = 0; q < NQ; ++q) {
            const double* x = xq + 3 * (NQ * r + q);
            const double d0 = x[0] - c[0], d1 = x[1] - c[1], d2 = x[2] - c[2];
            const double g = d0 * n[0] + d1 * n[1] + d2 * n[2];
            // in front (g > 0), and with damping not approaching faster than V_IMPACT / 2: (gap0 - g) <= V h / 2
            double ma = g;
            if (damp && need_hit) ma = std::min(g, g - hist.gap0[NQ * fi + q] + 0.5 * V_IMPACT * h);
            const double mb = -g - fp.depth;  // behind the depth of the face
            double mc = -inf;                 // outside a finite extent (window zero)
            if (finite) {
                const double xi0 = d0 * e1[0] + d1 * e1[1] + d2 * e1[2];
                const double xi1 = d0 * e2[0] + d1 * e2[1] + d2 * e2[2];
                mc = std::max(std::abs(xi0) - fp.half0, std::abs(xi1) - fp.half1);
            }
            const double mq = std::max(ma, std::max(mb, mc));
            mr = std::min(mr, mq);
        }
        m[r] = std::isnan(mr) ? -inf : mr;
    }
}

void Surface::evaluate_rows(const double* xq, const int32_t* rows, int nf, const std::vector<std::vector<int32_t>>& krows,
                            double t, double h, bool tangent, const std::vector<Face>& faces,
                            const std::vector<FaceHistory>& hist, EvalResult& out, PointTangents* pt) const {
    if (pt) pt->clear();
    const bool blocks = tangent && !pt;
    f_buf_.assign(18 * static_cast<size_t>(nf), 0.0);
    if (blocks && Kf_buf_.size() < 324 * static_cast<size_t>(nf)) Kf_buf_.assign(324 * static_cast<size_t>(nf), 0.0);
    act_buf_.assign(nf, 0);
    st_buf_.resize(NQ * static_cast<size_t>(nf));
    tT_buf_.resize(3 * NQ * static_cast<size_t>(nf));
    const int K = static_cast<int>(faces.size());
    out.info.assign(K, FaceInfo());
    out.energy = 0.0;
    for (int k = 0; k < K; ++k) {
        double c[3], R[9];
        interpolate_pose(faces[k], t, c, R);
        FaceInfo& fi = out.info[k];
        double e;
        if (pt) pt->cur_k = k;
        face_points(xq, rows, nf, c, R, faces[k], hist[k], h, tangent, f_buf_.data(), blocks ? Kf_buf_.data() : nullptr,
                    act_buf_.data(), st_buf_.data(), tT_buf_.data(), nullptr, e, fi.force, fi.n_active, fi.n_slip,
                    fi.max_pen, &fi, krows[k].data(), static_cast<int>(krows[k].size()), pt);
        out.energy += e;
        fi.normal[0] = R[2];
        fi.normal[1] = R[5];
        fi.normal[2] = R[8];
    }
    out.fl.assign(3 * static_cast<size_t>(nl), 0.0);
    for (int r = 0; r < nf; ++r) {
        if (!act_buf_[r]) continue;  // rows without an active point add zeros
        const int fi = rows[r];
        for (int a = 0; a < 6; ++a) {
            const int j = tris[6 * fi + a];
            for (int i = 0; i < 3; ++i) out.fl[3 * j + i] += f_buf_[18 * r + 3 * a + i];
        }
    }
    out.act.clear();
    out.Ke.clear();
    for (int r = 0; r < nf; ++r) {
        if (!act_buf_[r]) continue;
        out.act.push_back(rows[r]);
        if (blocks) {
            double* Kr = Kf_buf_.data() + 324 * static_cast<size_t>(r);
            out.Ke.insert(out.Ke.end(), Kr, Kr + 324);
            std::fill(Kr, Kr + 324, 0.0);
        }
    }
}

std::vector<int32_t> Surface::select(const double* u, double margin, const std::vector<Face>& faces) const {
    xq_buf_.resize(3 * NQ * F);
    quadrature_points(u, nullptr, F, xq_buf_.data());
    std::vector<uint8_t> near(F, 0);
    for (size_t k = 0; k < faces.size(); ++k) {
        const Face& fc = faces[k];
        for (double t : {0.0, 1.0}) {
            double c[3], R[9];
            interpolate_pose(fc, t, c, R);
            for (int fi = 0; fi < F; ++fi) {
                if (near[fi]) continue;
                for (int q = 0; q < NQ; ++q) {
                    const double* x = xq_buf_.data() + 3 * (NQ * fi + q);
                    const double d0 = x[0] - c[0], d1 = x[1] - c[1], d2 = x[2] - c[2];
                    const double g = d0 * R[2] + d1 * R[5] + d2 * R[8];
                    bool ok = (g < margin) && (g > -fc.depth - margin);
                    if (ok && fc.finite) {
                        const double xi0 = d0 * R[0] + d1 * R[3] + d2 * R[6];
                        const double xi1 = d0 * R[1] + d1 * R[4] + d2 * R[7];
                        ok = std::abs(xi0) <= fc.half0 + margin && std::abs(xi1) <= fc.half1 + margin;
                    }
                    if (ok) {
                        near[fi] = 1;
                        break;
                    }
                }
            }
        }
    }
    std::vector<int32_t> sel;
    for (int fi = 0; fi < F; ++fi)
        if (near[fi]) sel.push_back(fi);
    return sel;
}

double Surface::onset_approach(const double* u, double t, const std::vector<Face>& faces,
                               const std::vector<FaceHistory>& hist, bool use_sel,
                               const std::vector<int32_t>& sel) const {
    const int nf = use_sel ? static_cast<int>(sel.size()) : F;
    const int32_t* rows = use_sel ? sel.data() : nullptr;
    xq_buf_.resize(3 * NQ * nf);
    quadrature_points(u, rows, nf, xq_buf_.data());
    double worst = 0.0;
    for (size_t k = 0; k < faces.size(); ++k) {
        const Face& fp = faces[k];
        double c[3], R[9];
        interpolate_pose(fp, t, c, R);
        const bool finite = fp.finite && fp.band >= 0.0;
        for (int r = 0; r < nf; ++r) {
            const int fi = rows ? rows[r] : r;
            for (int q = 0; q < NQ; ++q) {
                const int hq = NQ * fi + q;
                if (hist[k].vimp[hq] > 0.0) continue;  // already in contact at the committed state
                const double* x = xq_buf_.data() + 3 * (NQ * r + q);
                const double d0 = x[0] - c[0], d1 = x[1] - c[1], d2 = x[2] - c[2];
                const double g = d0 * R[2] + d1 * R[5] + d2 * R[8];
                if (!(g < 0.0 && g > -fp.depth)) continue;
                if (finite) {
                    double w1, w2, a1, a2;
                    window(d0 * R[0] + d1 * R[3] + d2 * R[6], fp.half0, fp.band, w1, a1, a2);
                    window(d0 * R[1] + d1 * R[4] + d2 * R[7], fp.half1, fp.band, w2, a1, a2);
                    if (w1 * w2 <= 0.0) continue;
                }
                worst = std::max(worst, hist[k].gap0[hq] - g);
            }
        }
    }
    return worst;
}

int Surface::commit(const double* u, double t, double h, std::vector<Face>& faces,
                    const std::vector<FaceHistory>& hist, bool use_sel, std::vector<int32_t>& sel,
                    const std::vector<std::vector<uint8_t>>* skip) const {
    // (buffers: f is scratch, tT and gd are read only where the kernel wrote them, state is set for every point)
    std::vector<double>& xq = cxq_;
    xq.resize(3 * NQ * static_cast<size_t>(F));
    quadrature_points(u, nullptr, F, xq.data());
    std::vector<double>& f = cf_;
    std::vector<double>& tT = ctT_;
    std::vector<double>& gd = cgd_;
    f.resize(18 * static_cast<size_t>(F));
    tT.resize(3 * NQ * static_cast<size_t>(F));
    gd.resize(NQ * static_cast<size_t>(F));
    std::vector<uint8_t> active(F, 0);
    std::vector<int8_t>& state = cst_;
    state.resize(NQ * static_cast<size_t>(F));
    for (size_t k = 0; k < faces.size(); ++k) {
        Face& fc = faces[k];
        const FaceHistory& H = hist[k];
        double c[3], R[9];
        interpolate_pose(fc, t, c, R);
        double e, ft[3], mp;
        int na, ns;
        const uint8_t* sk = skip ? (*skip)[k].data() : nullptr;
        // with the history of the last commit (gap0, vimp, sprev enter the damped traction)
        if (sk) {
            rows_buf_.clear();
            for (int fi = 0; fi < F; ++fi)
                if (!sk[fi]) rows_buf_.push_back(fi);
            face_points(xq.data(), nullptr, F, c, R, fc, H, h, false, f.data(), nullptr, active.data(), state.data(),
                        tT.data(), gd.data(), e, ft, na, ns, mp, nullptr, rows_buf_.data(),
                        static_cast<int>(rows_buf_.size()));
        } else {
            face_points(xq.data(), nullptr, F, c, R, fc, H, h, false, f.data(), nullptr, active.data(), state.data(),
                        tT.data(), gd.data(), e, ft, na, ns, mp);
        }
        double* an = H.anchor;
        const double n[3] = {R[2], R[5], R[8]};
        auto nz0 = [](double v) { return v != 0.0 || std::signbit(v); };  // not +0.0
        for (int p = 0; p < NQ * F; ++p) {
            const double* x = xq.data() + 3 * p;
            if (sk && sk[p / NQ]) {  // screened out: a point out of contact (state 0, no trial traction), the same
                state[p] = 0;        // operations as the general branch below for st = 0 (zeros written only if not zero)
                const double d0 = x[0] - c[0], d1 = x[1] - c[1], d2 = x[2] - c[2];
                for (int j = 0; j < 3; ++j) an[3 * p + j] = d0 * R[j] + d1 * R[3 + j] + d2 * R[6 + j];
                H.gap0[p] = (x[0] - c[0]) * n[0] + (x[1] - c[1]) * n[1] + (x[2] - c[2]) * n[2];
                if (nz0(H.vimp[p])) H.vimp[p] = 0.0;
                double* sp = H.sprev + 3 * p;
                if (nz0(sp[0]) || nz0(sp[1]) || nz0(sp[2])) sp[0] = sp[1] = sp[2] = 0.0;
                continue;
            }
            const int st = state[p];
            if (!(fc.mu > 0.0 && st == 1)) {  // stick: anchor kept
                double y[3];
                if (fc.mu > 0.0 && st == 2) {
                    // backward-Euler return of the element (spring eps_T || dashpot eps_T tau_T, in series with the
                    // Coulomb slider): the element force at the commit is the cone traction,
                    // -tT = eps_T ((1 + b) s' - b R sprev), b = tau_T / h, so s' = (-tT / eps_T + b R sprev) / (1 + b)
                    // and the anchor y = x - s' (FaceContact.commit; b = 0 without damping: y = x + tT / eps_T).
                    // H.sprev still holds the spring of the last commit here (overwritten below).
                    const double b = (h > 0.0 && fc.tau_t > 0.0) ? fc.tau_t / h : 0.0;
                    if (b > 0.0) {
                        const double* sq = H.sprev + 3 * p;
                        for (int i = 0; i < 3; ++i) {
                            const double rs = R[3 * i] * sq[0] + R[3 * i + 1] * sq[1] + R[3 * i + 2] * sq[2];
                            y[i] = x[i] + (tT[3 * p + i] / fc.epst - b * rs) / (1.0 + b);
                        }
                    } else {
                        for (int i = 0; i < 3; ++i) y[i] = x[i] + tT[3 * p + i] / fc.epst;
                    }
                } else {
                    y[0] = x[0], y[1] = x[1], y[2] = x[2];
                }
                const double d0 = y[0] - c[0], d1 = y[1] - c[1], d2 = y[2] - c[2];
                for (int j = 0; j < 3; ++j) an[3 * p + j] = d0 * R[j] + d1 * R[3 + j] + d2 * R[6 + j];
            }
            // gap at the committed state (every point)
            const double g = (x[0] - c[0]) * n[0] + (x[1] - c[1]) * n[1] + (x[2] - c[2]) * n[2];
            H.gap0[p] = g;
            double* sp = H.sprev + 3 * p;
            if (st > 0) {
                // onset speed of a newly active point; spring s = P_T (x - a) after the anchor update, face-local
                if (H.vimp[p] == 0.0) H.vimp[p] = std::max(gd[p], V_FLOOR);  // (st > 0: never screened out)
                const double* a = an + 3 * p;  // s_loc = R^T (x - c) - a_loc, normal component zeroed
                const double d0 = x[0] - c[0], d1 = x[1] - c[1], d2 = x[2] - c[2];
                for (int j = 0; j < 2; ++j) sp[j] = (d0 * R[j] + d1 * R[3 + j] + d2 * R[6 + j]) - a[j];
                sp[2] = 0.0;
            } else {
                H.vimp[p] = 0.0;
                sp[0] = sp[1] = sp[2] = 0.0;
            }
        }
        if (fc.mu > 0.0) std::memcpy(H.state, state.data(), NQ * F);
        std::memcpy(fc.c0, c, 3 * sizeof(double));
        std::memcpy(fc.R0, R, 9 * sizeof(double));
    }
    int missed = 0;
    if (use_sel) {
        std::vector<int32_t> merged;
        size_t s = 0;
        for (int fi = 0; fi < F; ++fi) {
            while (s < sel.size() && sel[s] < fi) merged.push_back(sel[s++]);
            const bool in = s < sel.size() && sel[s] == fi;
            if (in) {
                merged.push_back(sel[s++]);
            } else if (active[fi]) {
                merged.push_back(fi);
                ++missed;
            }
        }
        while (s < sel.size()) merged.push_back(sel[s++]);
        sel.swap(merged);
    }
    return missed;
}

}  // namespace femn
