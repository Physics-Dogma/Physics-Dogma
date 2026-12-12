// Native discrete elastic rod engine; see rod.hpp. Every function follows its counterpart in src/rod/*.py.
#include "rod.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace rodn {

using Vec11 = Eigen::Matrix<double, 11, 1>;
using Mat11 = Eigen::Matrix<double, 11, 11>;
using Vec12 = Eigen::Matrix<double, 12, 1>;
using Mat12 = Eigen::Matrix<double, 12, 12>;
using Mat6 = Eigen::Matrix<double, 6, 6>;

namespace {

const double EPS_PT = 1e-14;

Mat3 cross_mat(const Vec3& a) {
    Mat3 m;
    m << 0.0, -a(2), a(1), a(2), 0.0, -a(0), -a(1), a(0), 0.0;
    return m;
}

Vec3 parallel_transport(const Vec3& u, const Vec3& t1, const Vec3& t2) {
    Vec3 b = t1.cross(t2);
    double nb = b.norm();
    if (nb < EPS_PT) return u;
    b /= nb;
    Vec3 n1 = t1.cross(b), n2 = t2.cross(b);
    return u.dot(t1) * t2 + u.dot(n1) * n2 + u.dot(b) * b;
}

double signed_angle(const Vec3& u, const Vec3& v, const Vec3& n) {
    Vec3 w = u.cross(v);
    double a = std::atan2(w.norm(), u.dot(v));
    return n.dot(w) < 0.0 ? -a : a;
}

Vec3 rotate_axis_angle(const Vec3& v, const Vec3& z, double th) {
    if (th == 0.0) return v;
    double c = std::cos(th), s = std::sin(th);
    return c * v + s * z.cross(v) + z.dot(v) * (1.0 - c) * z;
}

Mat3 so3_exp(const Vec3& w) {
    double th = w.norm();
    if (th < 1e-15) return Mat3::Identity();
    Vec3 k = w / th;
    Mat3 K = cross_mat(k);
    return Mat3::Identity() + std::sin(th) * K + (1.0 - std::cos(th)) * K * K;
}

Vec3 so3_log(const Mat3& R) {
    double c = std::min(1.0, std::max(-1.0, 0.5 * (R.trace() - 1.0)));
    double th = std::acos(c);
    Vec3 w(0.5 * (R(2, 1) - R(1, 2)), 0.5 * (R(0, 2) - R(2, 0)), 0.5 * (R(1, 0) - R(0, 1)));
    return th < 1e-9 ? w : Vec3(w * th / std::sin(th));
}

void interp_pose(const Mat3& R0, const Vec3& p0, const Mat3& R1, const Vec3& p1, double s, Mat3& R, Vec3& p) {
    R = R0 * so3_exp(s * so3_log(R0.transpose() * R1));
    p = (1.0 - s) * p0 + s * p1;
}

// --------------------------------------------------------------------------------------- elastic stencils
void stretch(const Vec3& x0, const Vec3& x1, double l_bar, double EA, Eigen::Matrix<double, 6, 1>& G, Mat6& H) {
    Vec3 e = x1 - x0;
    double L = e.norm();
    Vec3 t = e / L;
    double eps = L / l_bar - 1.0;
    Vec3 g1 = EA * eps * t;
    Mat3 tt = t * t.transpose();
    Mat3 H11 = EA * (tt / l_bar + eps / L * (Mat3::Identity() - tt));
    G << -g1, g1;
    H << H11, -H11, -H11, H11;
}

double stretch_energy(const Vec3& x0, const Vec3& x1, double l_bar, double EA) {
    double eps = (x1 - x0).norm() / l_bar - 1.0;
    return 0.5 * EA * eps * eps * l_bar;
}

Mat11 assemble_dd(const Mat3& De2, const Mat3& Df2, const Mat3& DeDf, const Mat3& DfDe, double The2, double Thf2,
                  const Vec3& DeThe, const Vec3& DeThf, const Vec3& DfThe, const Vec3& DfThf) {
    Mat11 H = Mat11::Zero();
    H.block<3, 3>(0, 0) = De2;
    H.block<3, 3>(0, 4) = -De2 + DeDf;
    H.block<3, 3>(0, 8) = -DeDf;
    H.block<3, 3>(4, 0) = -De2 + DfDe;
    H.block<3, 3>(4, 4) = De2 - DeDf - DfDe + Df2;
    H.block<3, 3>(4, 8) = DeDf - Df2;
    H.block<3, 3>(8, 0) = -DfDe;
    H.block<3, 3>(8, 4) = DfDe - Df2;
    H.block<3, 3>(8, 8) = Df2;
    H(3, 3) = The2;
    H(7, 7) = Thf2;
    H.block<3, 1>(0, 3) = -DeThe;
    H.block<3, 1>(4, 3) = DeThe - DfThe;
    H.block<3, 1>(8, 3) = DfThe;
    H.block<1, 3>(3, 0) = H.block<3, 1>(0, 3).transpose();
    H.block<1, 3>(3, 4) = H.block<3, 1>(4, 3).transpose();
    H.block<1, 3>(3, 8) = H.block<3, 1>(8, 3).transpose();
    H.block<3, 1>(0, 7) = -DeThf;
    H.block<3, 1>(4, 7) = DeThf - DfThf;
    H.block<3, 1>(8, 7) = DfThf;
    H.block<1, 3>(7, 0) = H.block<3, 1>(0, 7).transpose();
    H.block<1, 3>(7, 4) = H.block<3, 1>(4, 7).transpose();
    H.block<1, 3>(7, 8) = H.block<3, 1>(8, 7).transpose();
    return H;
}

void bend(const Vec3& x0, const Vec3& x1, const Vec3& x2, const Vec3& m1e, const Vec3& m2e, const Vec3& m1f,
          const Vec3& m2f, double kb1, double kb2, double l_i, double EI, Vec11& G, Mat11& H, double* E,
          bool want_H = true) {
    const Mat3 I3 = Mat3::Identity();
    Vec3 ee = x1 - x0, ef = x2 - x1;
    double ne = ee.norm(), nf = ef.norm();
    Vec3 te = ee / ne, tf = ef / nf;
    double chi = 1.0 + te.dot(tf);
    Vec3 tt = (te + tf) / chi;
    Vec3 d1t = (m1e + m1f) / chi, d2t = (m2e + m2f) / chi;
    Vec3 kb = 2.0 * te.cross(tf) / chi;
    double k1 = 0.5 * kb.dot(m2e + m2f);
    double k2 = -0.5 * kb.dot(m1e + m1f);
    Vec3 Dk1De = (-k1 * tt + tf.cross(d2t)) / ne;
    Vec3 Dk1Df = (-k1 * tt - te.cross(d2t)) / nf;
    Vec3 Dk2De = (-k2 * tt - tf.cross(d1t)) / ne;
    Vec3 Dk2Df = (-k2 * tt + te.cross(d1t)) / nf;
    Vec11 gk1 = Vec11::Zero(), gk2 = Vec11::Zero();
    gk1.segment<3>(0) = -Dk1De;
    gk1.segment<3>(4) = Dk1De - Dk1Df;
    gk1.segment<3>(8) = Dk1Df;
    gk2.segment<3>(0) = -Dk2De;
    gk2.segment<3>(4) = Dk2De - Dk2Df;
    gk2.segment<3>(8) = Dk2Df;
    gk1(3) = -0.5 * kb.dot(m1e);
    gk1(7) = -0.5 * kb.dot(m1f);
    gk2(3) = -0.5 * kb.dot(m2e);
    gk2(7) = -0.5 * kb.dot(m2f);
    double c0 = EI / l_i, r1 = k1 - kb1, r2 = k2 - kb2;
    if (E) *E = 0.5 * c0 * (r1 * r1 + r2 * r2);
    G = c0 * (r1 * gk1 + r2 * gk2);
    if (!want_H) return;

    double ne2 = ne * ne, nf2 = nf * nf;
    Mat3 tt_o_tt = tt * tt.transpose();
    Mat3 a = tf.cross(d2t) * tt.transpose();
    Mat3 b = kb * m2e.transpose();
    Mat3 D2k1De2 = (2 * k1 * tt_o_tt - a - a.transpose()) / ne2 - k1 / (chi * ne2) * (I3 - te * te.transpose()) +
                   (b + b.transpose()) / (4 * ne2);
    Mat3 c = te.cross(d2t) * tt.transpose();
    Mat3 d = kb * m2f.transpose();
    Mat3 D2k1Df2 = (2 * k1 * tt_o_tt + c + c.transpose()) / nf2 - k1 / (chi * nf2) * (I3 - tf * tf.transpose()) +
                   (d + d.transpose()) / (4 * nf2);
    Mat3 D2k1DeDf = -k1 / (chi * ne * nf) * (I3 + te * tf.transpose()) +
                    (2 * k1 * tt_o_tt - a + c.transpose() - cross_mat(d2t)) / (ne * nf);
    Mat3 D2k1DfDe = D2k1DeDf.transpose();
    Mat3 a2 = tf.cross(d1t) * tt.transpose();
    Mat3 b2 = kb * m1e.transpose();
    Mat3 D2k2De2 = (2 * k2 * tt_o_tt + a2 + a2.transpose()) / ne2 - k2 / (chi * ne2) * (I3 - te * te.transpose()) -
                   (b2 + b2.transpose()) / (4 * ne2);
    Mat3 c2 = te.cross(d1t) * tt.transpose();
    Mat3 d2 = kb * m1f.transpose();
    Mat3 D2k2Df2 = (2 * k2 * tt_o_tt - c2 - c2.transpose()) / nf2 - k2 / (chi * nf2) * (I3 - tf * tf.transpose()) -
                   (d2 + d2.transpose()) / (4 * nf2);
    Mat3 D2k2DeDf = -k2 / (chi * ne * nf) * (I3 + te * tf.transpose()) +
                    (2 * k2 * tt_o_tt + a2 - c2.transpose() + cross_mat(d1t)) / (ne * nf);
    Mat3 D2k2DfDe = D2k2DeDf.transpose();
    double D2k1Dthe2 = -0.5 * kb.dot(m2e), D2k1Dthf2 = -0.5 * kb.dot(m2f);
    double D2k2Dthe2 = 0.5 * kb.dot(m1e), D2k2Dthf2 = 0.5 * kb.dot(m1f);
    Vec3 D2k1DeDthe = (0.5 * kb.dot(m1e) * tt - tf.cross(m1e) / chi) / ne;
    Vec3 D2k1DeDthf = (0.5 * kb.dot(m1f) * tt - tf.cross(m1f) / chi) / ne;
    Vec3 D2k1DfDthe = (0.5 * kb.dot(m1e) * tt + te.cross(m1e) / chi) / nf;
    Vec3 D2k1DfDthf = (0.5 * kb.dot(m1f) * tt + te.cross(m1f) / chi) / nf;
    Vec3 D2k2DeDthe = (0.5 * kb.dot(m2e) * tt - tf.cross(m2e) / chi) / ne;
    Vec3 D2k2DeDthf = (0.5 * kb.dot(m2f) * tt - tf.cross(m2f) / chi) / ne;
    Vec3 D2k2DfDthe = (0.5 * kb.dot(m2e) * tt + te.cross(m2e) / chi) / nf;
    Vec3 D2k2DfDthf = (0.5 * kb.dot(m2f) * tt + te.cross(m2f) / chi) / nf;
    Mat11 DD1 = assemble_dd(D2k1De2, D2k1Df2, D2k1DeDf, D2k1DfDe, D2k1Dthe2, D2k1Dthf2, D2k1DeDthe, D2k1DeDthf,
                            D2k1DfDthe, D2k1DfDthf);
    Mat11 DD2 = assemble_dd(D2k2De2, D2k2Df2, D2k2DeDf, D2k2DfDe, D2k2Dthe2, D2k2Dthf2, D2k2DeDthe, D2k2DeDthf,
                            D2k2DfDthe, D2k2DfDthf);
    H = c0 * (gk1 * gk1.transpose() + r1 * DD1 + gk2 * gk2.transpose() + r2 * DD2);
}

void twist(const Vec3& x0, const Vec3& x1, const Vec3& x2, double the, double thf, double reft, double mbar,
           double l_i, double GJ, Vec11& G, Mat11& H, double* E, bool want_H = true) {
    Vec3 ee = x1 - x0, ef = x2 - x1;
    double ne = ee.norm(), nf = ef.norm();
    Vec3 te = ee / ne, tf = ef / nf;
    double chi = 1.0 + te.dot(tf);
    Vec3 tt = (te + tf) / chi;
    Vec3 kb = 2.0 * te.cross(tf) / chi;
    Vec11 g = Vec11::Zero();
    g.segment<3>(0) = -0.5 / ne * kb;
    g.segment<3>(8) = 0.5 / nf * kb;
    g.segment<3>(4) = -(g.segment<3>(0) + g.segment<3>(8));
    g(3) = -1.0;
    g(7) = 1.0;
    if (!want_H) {
        double c0 = GJ / l_i, r = thf - the + reft - mbar;
        if (E) *E = 0.5 * c0 * r * r;
        G = c0 * r * g;
        return;
    }
    Mat3 a = kb * (te + tt).transpose();
    Mat3 b = kb * (tf + tt).transpose();
    Mat3 D2mDe2 = -0.25 / (ne * ne) * (a + a.transpose());
    Mat3 D2mDf2 = -0.25 / (nf * nf) * (b + b.transpose());
    Mat3 D2mDeDf = 0.5 / (ne * nf) * (2.0 / chi * cross_mat(te) - kb * tt.transpose());
    Mat3 D2mDfDe = D2mDeDf.transpose();
    Mat11 DD = Mat11::Zero();
    DD.block<3, 3>(0, 0) = D2mDe2;
    DD.block<3, 3>(0, 4) = -D2mDe2 + D2mDeDf;
    DD.block<3, 3>(4, 0) = -D2mDe2 + D2mDfDe;
    DD.block<3, 3>(4, 4) = D2mDe2 - (D2mDeDf + D2mDfDe) + D2mDf2;
    DD.block<3, 3>(0, 8) = -D2mDeDf;
    DD.block<3, 3>(8, 0) = -D2mDfDe;
    DD.block<3, 3>(8, 4) = D2mDfDe - D2mDf2;
    DD.block<3, 3>(4, 8) = D2mDeDf - D2mDf2;
    DD.block<3, 3>(8, 8) = D2mDf2;
    double m = thf - the + reft;
    double c0 = GJ / l_i, r = m - mbar;
    if (E) *E = 0.5 * c0 * r * r;
    G = c0 * r * g;
    if (!want_H) return;
    H = c0 * (g * g.transpose() + r * DD);
}

// --------------------------------------------------------------------------------------- drag, contact, friction
const double CD_A = 1.18, CD_B = 6.8, CD_PB = 0.89, CD_C = 1.96, CD_D = 4.0e-4, CD_E = 3.64e-7;

void drag_phi(double u, double d, double rho, double mu, double& phi, double& dphi) {
    if (u <= 0.0) {
        phi = dphi = 0.0;
        return;
    }
    double a = rho * d / mu, Re = a * u, k = 0.5 * rho * d;
    double t1 = CD_A * u * u;
    double t2 = CD_B * std::pow(a, -CD_PB) * std::pow(u, 2.0 - CD_PB);
    double t3 = CD_C * std::pow(a, -0.5) * std::pow(u, 1.5);
    double den = 1.0 + CD_E * Re * Re;
    double t4 = -CD_D * a * u * u * u / den;
    phi = k * (t1 + t2 + t3 + t4);
    double dt1 = 2.0 * CD_A * u;
    double dt2 = (2.0 - CD_PB) * CD_B * std::pow(a, -CD_PB) * std::pow(u, 1.0 - CD_PB);
    double dt3 = 1.5 * CD_C * std::pow(a, -0.5) * std::pow(u, 0.5);
    double dt4 = -CD_D * a * (3.0 * u * u * den - u * u * u * 2.0 * CD_E * a * a * u) / (den * den);
    dphi = k * (dt1 + dt2 + dt3 + dt4);
}

void drag_node(const Vec3& v, const Vec3& t, double L, double d, double rho, double mu, Vec3& f, Mat3& K) {
    double vt = v.dot(t);
    Vec3 vn = v - vt * t;
    f.setZero();
    K.setZero();
    double un = vn.norm();
    if (un > 0.0) {
        double phi, dphi;
        drag_phi(un, d, rho, mu, phi, dphi);
        Vec3 uh = vn / un;
        f -= L * phi * uh;
        Mat3 P = Mat3::Identity() - t * t.transpose();
        K += L * (dphi * uh * uh.transpose() + phi / un * (P - uh * uh.transpose()));
    }
    double ut = std::abs(vt);
    if (ut > 0.0) {
        double phi, dphi;
        drag_phi(ut, d, rho, mu, phi, dphi);
        f -= 0.5 * L * phi * (vt > 0 ? 1.0 : (vt < 0 ? -1.0 : 0.0)) * t;
        K += 0.5 * L * dphi * t * t.transpose();
    }
}

void softplus(double K1, double delta, double& sp, double& sig) {
    double z = K1 * delta;
    if (z > 30.0)
        sp = delta + std::log1p(std::exp(-z)) / K1;
    else
        sp = std::log1p(std::exp(z)) / K1;
    sig = z > -700 ? 1.0 / (1.0 + std::exp(-z)) : 0.0;
}

void sdf_round_box(const Vec3& p, const Vec3& half, double r, double& dist, Vec3& n, Mat3& H) {
    Vec3 s, q;
    for (int k = 0; k < 3; ++k) {
        s(k) = p(k) >= 0.0 ? 1.0 : -1.0;
        q(k) = std::abs(p(k)) - (half(k) - r);
    }
    int npos = 0;
    Vec3 m;
    for (int k = 0; k < 3; ++k) {
        m(k) = q(k) > 0.0 ? q(k) : 0.0;
        npos += q(k) > 0.0;
    }
    H.setZero();
    if (npos > 0) {
        double nm = m.norm();
        Vec3 nmu = m / nm;
        n = s.cwiseProduct(nmu);
        if (npos >= 2) {
            Mat3 Mk = Mat3::Zero();
            for (int k = 0; k < 3; ++k) Mk(k, k) = q(k) > 0.0 ? 1.0 : 0.0;
            Mat3 S = s.asDiagonal();
            H = S * (Mk - nmu * nmu.transpose()) * S / nm;
        }
        dist = nm - r;
        return;
    }
    int k = 0;
    for (int j = 1; j < 3; ++j)
        if (q(j) > q(k)) k = j;
    n.setZero();
    n(k) = s(k);
    dist = q(k) - r;
}

void sdf_world(const Box& b, const Vec3& c, const Mat3& R, const Vec3& x, double& d, Vec3& n, Mat3& H) {
    Vec3 nl;
    Mat3 Hl;
    sdf_round_box(R.transpose() * (x - c), b.half, b.rounding, d, nl, Hl);
    n = R * nl;
    H = R * Hl * R.transpose();
}

// friction force on the rod point and -dF/dx (3x3)
void friction(const Vec3& vrel, const Vec3& n, double fn, const Vec3& dfn_dx, double mu, double K2, double dt, Vec3& F,
              Mat3& Kf) {
    Vec3 vT = vrel - vrel.dot(n) * n;
    double u = vT.norm();
    double x = 0.5 * K2 * u;
    double g = std::tanh(x);
    double gu = x < 1e-4 ? 0.5 * K2 * (1.0 - x * x / 3.0) : g / u;
    double dg = 0.5 * K2 * (1.0 - g * g);
    Mat3 P = Mat3::Identity() - n * n.transpose();
    if (u > 0.0) {
        Vec3 vh = vT / u;
        F = -mu * fn * g * vh;
        Mat3 dFdv = -mu * fn * ((dg - gu) * vh * vh.transpose() + gu * P);
        Mat3 dFdx = dFdv / dt - mu * g * vh * dfn_dx.transpose();
        Kf = -dFdx;
    } else {
        F.setZero();
        Kf = mu * fn * gu * P / dt;
    }
}

void closest_segments(const Vec3& p1, const Vec3& q1, const Vec3& p2, const Vec3& q2, double& s, double& t, bool& sf,
                      bool& tf) {
    Vec3 d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
    double a = d1.dot(d1), e = d2.dot(d2), f = d2.dot(r);
    double c = d1.dot(r), b = d1.dot(d2);
    double den = a * e - b * b;
    bool s_fixed = false;
    if (den > 1e-10 * a * e)
        s = std::min(std::max((b * f - c * e) / den, 0.0), 1.0);
    else {
        s = 0.0;
        s_fixed = true;
    }
    t = (b * s + f) / e;
    if (t < 0.0) {
        t = 0.0;
        s = std::min(std::max(-c / a, 0.0), 1.0);
        s_fixed = false;
    } else if (t > 1.0) {
        t = 1.0;
        s = std::min(std::max((b - c) / a, 0.0), 1.0);
        s_fixed = false;
    }
    sf = (!s_fixed) && s > 0.0 && s < 1.0;
    tf = t > 0.0 && t < 1.0;
}

void segment_distance(const Vec3& xa0, const Vec3& xa1, const Vec3& xb0, const Vec3& xb1, double& D, Vec12& g,
                      Mat12& H, double cw[4], Vec3& nrm) {
    double s, t;
    bool sf, tf;
    closest_segments(xa0, xa1, xb0, xb1, s, t, sf, tf);
    Vec3 ea = xa1 - xa0, eb = xb1 - xb0;
    Vec3 dv = xa0 + s * ea - xb0 - t * eb;
    D = dv.norm();
    cw[0] = 1.0 - s;
    cw[1] = s;
    cw[2] = -(1.0 - t);
    cw[3] = -t;
    Vec12 fx;
    for (int k = 0; k < 4; ++k) fx.segment<3>(3 * k) = 2.0 * cw[k] * dv;
    Mat12 fxx = Mat12::Zero();
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) fxx.block<3, 3>(3 * i, 3 * j) = 2.0 * cw[i] * cw[j] * Mat3::Identity();
    Mat12 Vxx = fxx;
    int nf = (sf ? 1 : 0) + (tf ? 1 : 0);
    if (nf > 0) {
        Eigen::Matrix<double, 12, 2> C;
        int col = 0;
        if (sf) {
            C.block<3, 1>(0, col) = 2.0 * (cw[0] * ea - dv);
            C.block<3, 1>(3, col) = 2.0 * (cw[1] * ea + dv);
            C.block<3, 1>(6, col) = 2.0 * cw[2] * ea;
            C.block<3, 1>(9, col) = 2.0 * cw[3] * ea;
            ++col;
        }
        if (tf) {
            C.block<3, 1>(0, col) = -2.0 * cw[0] * eb;
            C.block<3, 1>(3, col) = -2.0 * cw[1] * eb;
            C.block<3, 1>(6, col) = 2.0 * (-cw[2] * eb + dv);
            C.block<3, 1>(9, col) = 2.0 * (-cw[3] * eb - dv);
            ++col;
        }
        double fyy[2][2] = {{2.0 * ea.dot(ea), -2.0 * ea.dot(eb)}, {-2.0 * ea.dot(eb), 2.0 * eb.dot(eb)}};
        if (nf == 2) {
            Eigen::Matrix2d Fy;
            Fy << fyy[0][0], fyy[0][1], fyy[1][0], fyy[1][1];
            Vxx = fxx - C * Fy.inverse() * C.transpose();
        } else {
            double fy = sf ? fyy[0][0] : fyy[1][1];
            Vxx = fxx - C.col(0) * C.col(0).transpose() / fy;
        }
    }
    g = fx / (2.0 * D);
    H = Vxx / (2.0 * D) - fx * fx.transpose() / (4.0 * D * D * D);
    nrm = dv / D;
}

}  // namespace

// --------------------------------------------------------------------------------------- band LU
bool BandMat::factor() {
    const int kv = kl + ku;
    int ju = 0;
    for (int j = 0; j < n; ++j) {
        int km = std::min(kl, n - 1 - j);
        int jp = 0;
        double amax = std::abs(at(j, j));
        for (int p = 1; p <= km; ++p) {
            double v = std::abs(at(j + p, j));
            if (v > amax) {
                amax = v;
                jp = p;
            }
        }
        ipiv[j] = j + jp;
        if (amax == 0.0) return false;
        ju = std::max(ju, std::min(j + ku + jp, n - 1));
        if (jp != 0)
            for (int c = j; c <= ju; ++c) std::swap(at(j, c), at(j + jp, c));
        double piv = at(j, j);
        for (int p = 1; p <= km; ++p) at(j + p, j) /= piv;
        for (int c = j + 1; c <= ju; ++c) {
            double ajc = at(j, c);
            if (ajc != 0.0)
                for (int p = 1; p <= km; ++p) at(j + p, c) -= at(j + p, j) * ajc;
        }
    }
    (void)kv;
    return true;
}

void BandMat::solve(double* b) const {
    const int kv = kl + ku;
    for (int j = 0; j < n; ++j) {
        int km = std::min(kl, n - 1 - j);
        int l = ipiv[j];
        if (l != j) std::swap(b[l], b[j]);
        for (int p = 1; p <= km; ++p) b[j + p] -= at(j + p, j) * b[j];
    }
    for (int j = n - 1; j >= 0; --j) {
        b[j] /= at(j, j);
        int i0 = std::max(0, j - kv);
        for (int i = i0; i < j; ++i) b[i] -= at(i, j) * b[j];
    }
}

void BandMat::matvec(const double* x, double* y) const {
    for (int j = 0; j < n; ++j) {
        int i0 = std::max(0, j - ku), i1 = std::min(n - 1, j + kl);
        for (int i = i0; i <= i1; ++i) y[i] += at(i, j) * x[j];
    }
}

// --------------------------------------------------------------------------------------- setup
int Engine::add_rod(const std::vector<Vec3>& x, const std::vector<Vec3>& d1, const std::vector<double>& l_bar,
                    const std::vector<double>& kbar, const std::vector<double>& mbar, double EA, double EI, double GJ,
                    double rhoA, double radius, double rot_inertia) {
    Rod r;
    r.n_e = (int)x.size() - 1;
    if (r.n_e < 1 || (int)d1.size() != r.n_e || (int)l_bar.size() != r.n_e || (int)kbar.size() != 2 * r.n_e ||
        (int)mbar.size() != r.n_e)
        throw std::invalid_argument("add_rod: inconsistent sizes");
    r.off = ndof;
    r.ndof = 4 * r.n_e + 3;
    r.l_bar = l_bar;
    r.kbar = kbar;
    r.mbar = mbar;
    r.l_vor.assign(r.n_e, 0.0);
    for (int i = 1; i < r.n_e; ++i) r.l_vor[i] = 0.5 * (l_bar[i - 1] + l_bar[i]);
    r.node_len.assign(r.n_e + 1, 0.0);
    for (int j = 0; j < r.n_e; ++j) {
        r.node_len[j] += 0.5 * l_bar[j];
        r.node_len[j + 1] += 0.5 * l_bar[j];
    }
    r.EA = EA;
    r.EI = EI;
    r.GJ = GJ;
    r.rhoA = rhoA;
    r.radius = radius;
    r.rot_inertia = rot_inertia;
    r.d1 = d1;
    r.tang.resize(r.n_e);
    for (int j = 0; j < r.n_e; ++j) r.tang[j] = (x[j + 1] - x[j]).normalized();
    // reference twist of the initial frames (from zero)
    r.ref.assign(r.n_e, 0.0);
    for (int i = 1; i < r.n_e; ++i) {
        Vec3 u = parallel_transport(r.d1[i - 1], r.tang[i - 1], r.tang[i]);
        r.ref[i] = signed_angle(u, r.d1[i], r.tang[i]);
    }
    int old = ndof;
    ndof += r.ndof;
    q.conservativeResize(ndof);
    v.conservativeResize(ndof);
    a.conservativeResize(ndof);
    mass.conservativeResize(ndof);
    fixed.resize(ndof, 0);
    for (int i = 0; i <= r.n_e; ++i) {
        q.segment<3>(old + 4 * i) = x[i];
        mass.segment<3>(old + 4 * i).setConstant(rhoA * r.node_len[i]);
    }
    for (int j = 0; j < r.n_e; ++j) {
        q(old + 4 * j + 3) = 0.0;
        mass(old + 4 * j + 3) = rot_inertia * l_bar[j];
    }
    v.segment(old, r.ndof).setZero();
    a.segment(old, r.ndof).setZero();
    rods.push_back(r);
    return (int)rods.size() - 1;
}

int Engine::add_box(const Vec3& c, const Mat3& R, const Vec3& half, double rounding, double k_line, double mu) {
    Box b;
    b.c = b.c0 = c;
    b.R = b.R0 = R;
    b.half = half;
    b.rounding = rounding;
    b.k_line = k_line;
    b.mu = mu;
    boxes.push_back(b);
    return (int)boxes.size() - 1;
}

int Engine::add_clamp(int rod, const Vec3& X0, const Vec3& X1, const Vec3& m1_local, const Mat3& R, const Vec3& p,
                      int end) {
    Clamp c;
    c.rod = rod;
    c.X0 = X0;
    c.X1 = X1;
    c.m1_local = m1_local;
    c.R = c.R0 = R;
    c.p = c.p0 = p;
    c.ref = p;
    c.end = end;
    c.base = rods[rod].off + (end == 0 ? 0 : 4 * (rods[rod].n_e - 1));
    clamps.push_back(c);
    for (int k = 0; k < 7; ++k) fixed[c.base + k] = 1;
    return (int)clamps.size() - 1;
}

Engine::State Engine::get_state() const {
    State s;
    s.q = q;
    s.a = a;
    s.v = v;
    s.t = t;
    for (auto& r : rods) {
        s.d1.push_back(r.d1);
        s.tang.push_back(r.tang);
        s.ref.push_back(r.ref);
    }
    for (auto& b : boxes) {
        s.bc.push_back({b.c0, b.c});
        s.bR.push_back({b.R0, b.R});
    }
    for (auto& c : clamps) {
        s.cp.push_back({c.p0, c.p});
        s.cR.push_back({c.R0, c.R});
    }
    return s;
}

void Engine::set_state(const State& s) {
    q = s.q;
    a = s.a;
    v = s.v;
    t = s.t;
    for (size_t k = 0; k < rods.size(); ++k) {
        rods[k].d1 = s.d1[k];
        rods[k].tang = s.tang[k];
        rods[k].ref = s.ref[k];
    }
    for (size_t b = 0; b < boxes.size(); ++b) {
        boxes[b].c0 = s.bc[b][0];
        boxes[b].c = s.bc[b][1];
        boxes[b].R0 = s.bR[b][0];
        boxes[b].R = s.bR[b][1];
    }
    for (size_t c = 0; c < clamps.size(); ++c) {
        clamps[c].p0 = s.cp[c][0];
        clamps[c].p = s.cp[c][1];
        clamps[c].R0 = s.cR[c][0];
        clamps[c].R = s.cR[c][1];
    }
}

// --------------------------------------------------------------------------------------- frames
void Engine::compute_frames(const Vec& qq) {
    fr_.resize(rods.size());
#pragma omp parallel for schedule(dynamic)
    for (int k = 0; k < (int)rods.size(); ++k) {
        const Rod& r = rods[k];
        Frames& F = fr_[k];
        int n_e = r.n_e, off = r.off;
        F.x.resize(n_e + 1);
        F.t.resize(n_e);
        F.d1.resize(n_e);
        F.m1.resize(n_e);
        F.m2.resize(n_e);
        F.ref.assign(n_e, 0.0);
        F.th.resize(n_e);
        for (int i = 0; i <= n_e; ++i) F.x[i] = qq.segment<3>(off + 4 * i);
        for (int j = 0; j < n_e; ++j) {
            F.th[j] = qq(off + 4 * j + 3);
            Vec3 e = F.x[j + 1] - F.x[j];
            F.t[j] = e / e.norm();
            Vec3 d = parallel_transport(r.d1[j], r.tang[j], F.t[j]);
            d = d - d.dot(F.t[j]) * F.t[j];
            F.d1[j] = d / d.norm();
        }
        for (int i = 1; i < n_e; ++i) {
            Vec3 u = parallel_transport(F.d1[i - 1], F.t[i - 1], F.t[i]);
            u = rotate_axis_angle(u, F.t[i], r.ref[i]);
            F.ref[i] = r.ref[i] + signed_angle(u, F.d1[i], F.t[i]);
        }
        for (int j = 0; j < n_e; ++j) {
            Vec3 d2 = F.t[j].cross(F.d1[j]);
            double c = std::cos(F.th[j]), s = std::sin(F.th[j]);
            F.m1[j] = c * F.d1[j] + s * d2;
            F.m2[j] = -s * F.d1[j] + c * d2;
        }
    }
}

// --------------------------------------------------------------------------------------- rod pairs (grid)
int Engine::find_pairs(const Vec& qa, const Vec& qb, double extra, bool merge) {
    // candidate edge pairs: swept AABBs of the segments between the configurations qa and qb, inflated by
    // r_a + r_b + reach + extra, overlapping (uniform grid on the AABB centres, cell >= largest box + margin);
    // merge: add the new pairs to the current list, return how many were new
    if (P.k_rod <= 0.0) {
        pairs_.clear();
        return 0;
    }
    const double K1 = 15.0 / P.delta_s;
    const double reach = P.reach + 20.0 / K1 + extra;
    struct Seg {
        int k, j;
        Vec3 lo, hi;
        double r;
    };
    std::vector<Seg> segs;
    double hmax = 0.0, rmax = 0.0;
    for (int k = 0; k < (int)rods.size(); ++k) {
        int off = rods[k].off;
        for (int j = 0; j < rods[k].n_e; ++j) {
            Vec3 a0 = qa.segment<3>(off + 4 * j), a1 = qa.segment<3>(off + 4 * j + 4);
            Vec3 b0 = qb.segment<3>(off + 4 * j), b1 = qb.segment<3>(off + 4 * j + 4);
            Seg sg{k, j, a0.cwiseMin(a1).cwiseMin(b0).cwiseMin(b1), a0.cwiseMax(a1).cwiseMax(b0).cwiseMax(b1), rods[k].radius};
            hmax = std::max(hmax, (sg.hi - sg.lo).maxCoeff());
            rmax = std::max(rmax, sg.r);
            segs.push_back(sg);
        }
    }
    const double h = hmax + 2.0 * rmax + reach + 1e-12;
    const int ns = (int)segs.size();
    std::vector<std::array<long long, 3>> cell(ns);
    std::vector<std::pair<std::array<long long, 3>, int>> keyed(ns);
    for (int a = 0; a < ns; ++a) {
        Vec3 m = 0.5 * (segs[a].lo + segs[a].hi);
        cell[a] = {(long long)std::floor(m(0) / h), (long long)std::floor(m(1) / h), (long long)std::floor(m(2) / h)};
        keyed[a] = {cell[a], a};
    }
    std::sort(keyed.begin(), keyed.end());
    std::vector<std::vector<std::array<int, 4>>> found(ns);
#pragma omp parallel for schedule(dynamic, 64)
    for (int a = 0; a < ns; ++a) {
        const Seg& A = segs[a];
        for (int di = -1; di <= 1; ++di)
            for (int dj = -1; dj <= 1; ++dj)
                for (int dk = -1; dk <= 1; ++dk) {
                    std::array<long long, 3> c = {cell[a][0] + di, cell[a][1] + dj, cell[a][2] + dk};
                    auto it = std::lower_bound(keyed.begin(), keyed.end(), std::make_pair(c, -1));
                    for (; it != keyed.end() && it->first == c; ++it) {
                        int b = it->second;
                        if (b <= a) continue;
                        const Seg& B = segs[b];
                        if (A.k == B.k && std::abs(A.j - B.j) <= P.self_skip) continue;
                        double m = A.r + B.r + reach;
                        bool sep = false;
                        for (int q = 0; q < 3; ++q)
                            if (A.lo(q) - m > B.hi(q) || B.lo(q) - m > A.hi(q)) sep = true;
                        if (!sep) found[a].push_back({A.k, A.j, B.k, B.j});
                    }
                }
        std::sort(found[a].begin(), found[a].end());
    }
    std::vector<std::array<int, 4>> fresh;
    for (auto& f : found) fresh.insert(fresh.end(), f.begin(), f.end());
    if (!merge) {
        pairs_ = fresh;
        return (int)pairs_.size();
    }
    std::vector<std::array<int, 4>> out;
    std::set_union(pairs_.begin(), pairs_.end(), fresh.begin(), fresh.end(), std::back_inserter(out));
    int added = (int)out.size() - (int)pairs_.size();
    pairs_.swap(out);
    return added;
}

// Verlet list of edge pairs (neighbour list with a skin, as in molecular dynamics): all pairs closer than
// r_a + r_b + reach + skin at the build. Exact while no node has moved more than skin / 2 relative to the rigid motion of
// the reference clamp since the build (distances are invariant under a rigid motion; a segment point moves at most as
// far as its nodes), checked on the converged state of every step and rebuilt when violated.
void Engine::rigid_ref(Mat3& R, Vec3& p) const {
    if (clamps.empty()) {
        R.setIdentity();
        p.setZero();
    } else {
        R = clamps[0].R;
        p = clamps[0].p;
    }
}

bool Engine::verlet_ok(const Vec& qq, const Mat3& R, const Vec3& p) const {
    if (!vl_valid_ || vl_x_.size() != qq.size()) return false;
    Mat3 Rr = R * vl_R_.transpose();
    double lim2 = 0.25 * P.pair_margin * P.pair_margin;
    for (const Rod& r : rods)
        for (int i = 0; i <= r.n_e; ++i) {
            int g = r.off + 4 * i;
            Vec3 ref = Rr * (vl_x_.segment<3>(g) - vl_p_) + p;
            if ((qq.segment<3>(g) - ref).squaredNorm() > lim2) return false;
        }
    return true;
}

void Engine::verlet_build(const Vec& qq, const Mat3& R, const Vec3& p) {
    find_pairs(qq, qq, P.pair_margin, false);
    const double K1 = 15.0 / P.delta_s;
    const double cut = P.reach + 20.0 / K1 + P.pair_margin;
    std::vector<char> keep(pairs_.size(), 0);
#pragma omp parallel for schedule(dynamic, 256)
    for (int ip = 0; ip < (int)pairs_.size(); ++ip) {
        const auto& pr = pairs_[ip];
        const Rod &ra = rods[pr[0]], &rb = rods[pr[2]];
        Vec3 a0 = qq.segment<3>(ra.off + 4 * pr[1]), a1 = qq.segment<3>(ra.off + 4 * pr[1] + 4);
        Vec3 b0 = qq.segment<3>(rb.off + 4 * pr[3]), b1 = qq.segment<3>(rb.off + 4 * pr[3] + 4);
        double s0, t0;
        bool sf, tf;
        closest_segments(a0, a1, b0, b1, s0, t0, sf, tf);
        double d = (a0 + s0 * (a1 - a0) - b0 - t0 * (b1 - b0)).norm();
        keep[ip] = d < ra.radius + rb.radius + cut;
    }
    std::vector<std::array<int, 4>> out;
    for (size_t ip = 0; ip < pairs_.size(); ++ip)
        if (keep[ip]) out.push_back(pairs_[ip]);
    pairs_.swap(out);
    vl_x_ = qq;
    vl_R_ = R;
    vl_p_ = p;
    vl_valid_ = true;
    ++n_builds_;
}

// after convergence: true when the list was still valid, or rebuilt and no new pair is within contact range
bool Engine::verlet_final_check(const Vec& qq) {
    if (P.k_rod <= 0.0) return true;
    Mat3 R;
    Vec3 p;
    rigid_ref(R, p);
    if (verlet_ok(qq, R, p)) return true;
    std::vector<std::array<int, 4>> old = pairs_;
    verlet_build(qq, R, p);
    const double K1 = 15.0 / P.delta_s;
    for (auto& pr : pairs_) {
        if (std::binary_search(old.begin(), old.end(), pr)) continue;
        const Rod &ra = rods[pr[0]], &rb = rods[pr[2]];
        Vec3 a0 = qq.segment<3>(ra.off + 4 * pr[1]), a1 = qq.segment<3>(ra.off + 4 * pr[1] + 4);
        Vec3 b0 = qq.segment<3>(rb.off + 4 * pr[3]), b1 = qq.segment<3>(rb.off + 4 * pr[3] + 4);
        double s0, t0;
        bool sf, tf;
        closest_segments(a0, a1, b0, b1, s0, t0, sf, tf);
        double d = (a0 + s0 * (a1 - a0) - b0 - t0 * (b1 - b0)).norm();
        if (K1 * (ra.radius + rb.radius - d) >= -20.0) return false;
    }
    return true;
}

// --------------------------------------------------------------------------------------- residual
void Engine::add_entry(int gi, int gj, double val) {
    // gi, gj in the same rod within the band (callers guarantee)
    int k = 0;
    while (k + 1 < (int)rods.size() && rods[k + 1].off <= gi) ++k;
    band_[k].at(gi - rods[k].off, gj - rods[k].off) += val;
}

double Engine::residual(const Vec& qq, const Vec& q0, const Vec& v0, double dt, bool jac, Vec& R,
                        const std::vector<Vec3>& cbs, const std::vector<Mat3>& Rbs, StepInfo* info) {
    const int nr = (int)rods.size();
    R = mass.cwiseProduct(qq - q0 - dt * v0) / (dt * dt);
    scale_ = R.cwiseAbs();
    compute_frames(qq);
    Vec vel = (qq - q0) / dt;
    const double K1 = 15.0 / P.delta_s, K2 = 15.0 / P.nu;
    if (jac) {
        band_.resize(nr);
        for (int k = 0; k < nr; ++k) {
            if (band_[k].n != rods[k].ndof) band_[k].resize(rods[k].ndof);
            band_[k].zero();
            for (int i = 0; i < rods[k].ndof; ++i) band_[k].at(i, i) = mass(rods[k].off + i) / (dt * dt);
        }
        blocks_.clear();
        body_pts_.assign(boxes.size(), {});
        factored_ = false;
    }
    const int nb = (int)boxes.size();
    std::vector<Vec3> vb(nb), wb(nb);
    for (int b = 0; b < nb; ++b) {
        vb[b] = (cbs[b] - boxes[b].c0) / dt;
        wb[b] = so3_log(Rbs[b] * boxes[b].R0.transpose()) / dt;
    }
    // per rod partial sums of body forces (deterministic reduction in rod order)
    std::vector<std::vector<Vec3>> bF(nr, std::vector<Vec3>(nb, Vec3::Zero())), bT(nr, std::vector<Vec3>(nb, Vec3::Zero()));
    std::vector<std::vector<std::vector<PointRec>>> bpts(nr, std::vector<std::vector<PointRec>>(nb));
    std::vector<double> penmax(nr, 0.0);
    std::vector<int> ncont(nr, 0);
    std::vector<double> wdr(nr, 0.0), wbn(nr, 0.0), wbf(nr, 0.0), wbnr(nr, 0.0), wbfr(nr, 0.0);
    const Vec dxs = qq - q0;
#pragma omp parallel for schedule(dynamic)
    for (int k = 0; k < nr; ++k) {
        const Rod& r = rods[k];
        const Frames& F = fr_[k];
        const int off = r.off, n_e = r.n_e;
        BandMat* B = jac ? &band_[k] : nullptr;
        auto upd = [&](int gi, double val) {
            scale_(gi) = std::max(scale_(gi), std::abs(val));
        };
        for (int i = 0; i <= n_e; ++i) {
            Vec3 fg = r.rhoA * r.node_len[i] * P.gravity;
            for (int c = 0; c < 3; ++c) {
                R(off + 4 * i + c) -= fg(c);
                upd(off + 4 * i + c, fg(c));
            }
        }
        for (int j = 0; j < n_e; ++j) {
            Eigen::Matrix<double, 6, 1> G;
            Mat6 H;
            stretch(F.x[j], F.x[j + 1], r.l_bar[j], r.EA, G, H);
            int idx[6] = {4 * j, 4 * j + 1, 4 * j + 2, 4 * j + 4, 4 * j + 5, 4 * j + 6};
            for (int a = 0; a < 6; ++a) {
                R(off + idx[a]) += G(a);
                upd(off + idx[a], G(a));
            }
            if (B)
                for (int a = 0; a < 6; ++a)
                    for (int c = 0; c < 6; ++c) B->at(idx[a], idx[c]) += H(a, c);
        }
        for (int i = 1; i < n_e; ++i) {
            Vec11 G, G2;
            Mat11 H, H2;
            bend(F.x[i - 1], F.x[i], F.x[i + 1], F.m1[i - 1], F.m2[i - 1], F.m1[i], F.m2[i], r.kbar[2 * i],
                 r.kbar[2 * i + 1], r.l_vor[i], r.EI, G, H, nullptr, B != nullptr);
            twist(F.x[i - 1], F.x[i], F.x[i + 1], F.th[i - 1], F.th[i], F.ref[i], r.mbar[i], r.l_vor[i], r.GJ, G2, H2,
                  nullptr, B != nullptr);
            int base = 4 * (i - 1);
            for (int a = 0; a < 11; ++a) {
                R(off + base + a) += G(a) + G2(a);
                upd(off + base + a, std::max(std::abs(G(a)), std::abs(G2(a))));
            }
            if (B) {
                Mat11 Hs = H + H2;
                for (int c = 0; c < 11; ++c) {
                    double* col = &B->at(base, base + c);    // column base + c, rows base.. are contiguous in band storage
                    for (int a = 0; a < 11; ++a) col[a] += Hs(a, c);
                }
            }
        }
        if (P.air) {
            for (int i = 0; i <= n_e; ++i) {
                Vec3 tn;
                if (i == 0)
                    tn = F.t[0];
                else if (i == n_e)
                    tn = F.t[n_e - 1];
                else {
                    tn = F.t[i - 1] + F.t[i];
                    tn /= tn.norm();
                }
                Vec3 f;
                Mat3 K;
                drag_node(vel.segment<3>(off + 4 * i), tn, r.node_len[i], 2.0 * r.radius, P.rho_air, P.mu_air, f, K);
                wdr[k] += f.dot(dxs.segment<3>(off + 4 * i));
                for (int c = 0; c < 3; ++c) {
                    R(off + 4 * i + c) -= f(c);
                    upd(off + 4 * i + c, f(c));
                }
                if (B)
                    for (int a = 0; a < 3; ++a)
                        for (int c = 0; c < 3; ++c) B->at(4 * i + a, 4 * i + c) += K(a, c) / dt;
            }
        }
        const int nq = P.n_quad;
        for (int b = 0; b < nb; ++b) {
            const Box& box = boxes[b];
            if (!box.active) continue;
            const Vec3& cb = cbs[b];
            const Mat3& Rb = Rbs[b];
            for (int j = 0; j < n_e; ++j) {
                Vec3 xm = 0.5 * (F.x[j] + F.x[j + 1]);
                double hl = 0.5 * (F.x[j + 1] - F.x[j]).norm();
                double dm;
                Vec3 nn;
                Mat3 HH;
                sdf_world(box, cb, Rb, xm, dm, nn, HH);
                if (dm - hl > r.radius + 20.0 / K1) continue;
                const double wl = r.l_bar[j] / nq;
                int idx[6] = {off + 4 * j, off + 4 * j + 1, off + 4 * j + 2, off + 4 * j + 4, off + 4 * j + 5, off + 4 * j + 6};
                for (int a = 0; a <= nq; ++a) {   // composite trapezoidal rule: the nodes are quadrature points (rod ends)
                    double s = double(a) / nq;
                    const double w = wl * ((a == 0 || a == nq) ? 0.5 : 1.0);
                    Vec3 xp = (1.0 - s) * F.x[j] + s * F.x[j + 1];
                    double d;
                    Vec3 nrm;
                    Mat3 Hd;
                    sdf_world(box, cb, Rb, xp, d, nrm, Hd);
                    double delta = r.radius - d;
                    if (K1 * delta < -20.0) continue;
                    double spv, sig;
                    softplus(K1, delta, spv, sig);
                    double fn = w * box.k_line * spv * sig;
                    Vec3 f = fn * nrm;
                    double dsig = K1 * sig * (1.0 - sig);
                    Mat3 Kn = w * box.k_line * ((sig * sig + spv * dsig) * nrm * nrm.transpose() - spv * sig * Hd);
                    Vec3 dfn = -w * box.k_line * (sig * sig + spv * dsig) * nrm;
                    Vec3 vp = (1.0 - s) * vel.segment<3>(idx[0]) + s * vel.segment<3>(idx[3]);
                    Vec3 vrel = vp - (vb[b] + wb[b].cross(xp - cb));
                    Vec3 Ff;
                    Mat3 Kf;
                    friction(vrel, nrm, fn, dfn, box.mu, box.nu > 0 ? 15.0 / box.nu : K2, dt, Ff, Kf);
                    Vec3 ftot = f + Ff;
                    {
                        Vec3 dxp = (1.0 - s) * dxs.segment<3>(idx[0]) + s * dxs.segment<3>(idx[3]);
                        wbn[k] += f.dot(dxp);
                        wbf[k] += Ff.dot(dxp);
                        Vec3 dxr = dxp - dt * (vb[b] + wb[b].cross(xp - cb));
                        wbnr[k] += f.dot(dxr);
                        wbfr[k] += Ff.dot(dxr);
                    }
                    Mat3 Kp = Kn + Kf;
                    double Nw[2] = {1.0 - s, s};
                    for (int c = 0; c < 3; ++c) {
                        R(idx[c]) -= Nw[0] * ftot(c);
                        R(idx[3 + c]) -= Nw[1] * ftot(c);
                        upd(idx[c], Nw[0] * ftot(c));
                        upd(idx[3 + c], Nw[1] * ftot(c));
                    }
                    if (B)
                        for (int u = 0; u < 2; ++u)
                            for (int w2 = 0; w2 < 2; ++w2)
                                for (int a1 = 0; a1 < 3; ++a1)
                                    for (int c1 = 0; c1 < 3; ++c1)
                                        B->at(idx[3 * u + a1] - off, idx[3 * w2 + c1] - off) += Nw[u] * Nw[w2] * Kp(a1, c1);
                    bF[k][b] -= ftot;
                    bT[k][b] -= (xp - cb).cross(ftot);
                    if (jac) {
                        PointRec pr;
                        for (int c = 0; c < 6; ++c) pr.idx[c] = idx[c];
                        pr.w0 = Nw[0];
                        pr.w1 = Nw[1];
                        pr.Kp = Kp;
                        bpts[k][b].push_back(pr);
                    }
                    penmax[k] = std::max(penmax[k], delta);
                    ncont[k] += 1;
                }
            }
        }
    }
    if (info) {
        info->body_F.assign(nb, Vec3::Zero());
        info->body_T.assign(nb, Vec3::Zero());
        info->pen_max = 0.0;
        info->n_contact = 0;
        info->W_drag = info->W_body_n = info->W_body_f = info->W_rr_n = info->W_rr_f = 0.0;
        info->W_body_n_rel = info->W_body_f_rel = 0.0;
        for (int k = 0; k < nr; ++k) {
            info->W_drag += wdr[k];
            info->W_body_n += wbn[k];
            info->W_body_f += wbf[k];
            info->W_body_n_rel += wbnr[k];
            info->W_body_f_rel += wbfr[k];
        }
    }
    for (int k = 0; k < nr; ++k) {
        for (int b = 0; b < nb; ++b) {
            if (info) {
                info->body_F[b] += bF[k][b];
                info->body_T[b] += bT[k][b];
            }
            if (jac)
                for (auto& pr : bpts[k][b]) body_pts_[b].push_back(pr);
        }
        if (info) {
            info->pen_max = std::max(info->pen_max, penmax[k]);
            info->n_contact += ncont[k];
        }
    }
    // rod-rod contact
    if (info) {
        info->pen_rr = 0.0;
        info->n_rr = 0;
    }
    if (P.k_rod > 0.0) {
        struct PairOut {
            bool on = false;
            int idx[12];
            Vec12 Fv, Fn;
            Mat12 Kt;
            double delta;
        };
        std::vector<PairOut> po(pairs_.size());
#pragma omp parallel for schedule(dynamic, 64)
        for (int ip = 0; ip < (int)pairs_.size(); ++ip) {
            const auto& pr = pairs_[ip];
            PairOut& o = po[ip];
            const Rod &ra = rods[pr[0]], &rb = rods[pr[2]];
            int ja = pr[1], jb = pr[3];
            const auto &xa = fr_[pr[0]].x, &xb = fr_[pr[2]].x;
            {   // cheap distance first: most candidate pairs of the broad phase are out of reach
                double s0, t0;
                bool sf0, tf0;
                closest_segments(xa[ja], xa[ja + 1], xb[jb], xb[jb + 1], s0, t0, sf0, tf0);
                Vec3 dv0 = xa[ja] + s0 * (xa[ja + 1] - xa[ja]) - xb[jb] - t0 * (xb[jb + 1] - xb[jb]);
                if (K1 * (ra.radius + rb.radius - dv0.norm()) < -20.0) continue;
            }
            o.on = true;
            double Dd, cw[4];
            Vec12 g;
            Mat12 Hd;
            Vec3 nrm;
            segment_distance(xa[ja], xa[ja + 1], xb[jb], xb[jb + 1], Dd, g, Hd, cw, nrm);
            double delta = ra.radius + rb.radius - Dd;
            if (K1 * delta < -20.0) {
                o.on = false;
                continue;
            }
            o.delta = delta;
            double spv, sig;
            softplus(K1, delta, spv, sig);
            double kc = P.k_rod;
            double fn = kc * spv * sig;
            double dsig = K1 * sig * (1.0 - sig);
            Vec12 Fv = fn * g;
            Mat12 Kt = kc * ((sig * sig + spv * dsig) * g * g.transpose() - spv * sig * Hd);
            int* idx = o.idx;
            {
                int tmp[12] = {ra.off + 4 * ja, ra.off + 4 * ja + 1, ra.off + 4 * ja + 2, ra.off + 4 * ja + 4,
                               ra.off + 4 * ja + 5, ra.off + 4 * ja + 6, rb.off + 4 * jb, rb.off + 4 * jb + 1,
                               rb.off + 4 * jb + 2, rb.off + 4 * jb + 4, rb.off + 4 * jb + 5, rb.off + 4 * jb + 6};
                for (int c = 0; c < 12; ++c) idx[c] = tmp[c];
            }
            if (P.mu_rod > 0.0) {
                Vec3 vr = Vec3::Zero();
                for (int m = 0; m < 4; ++m) vr += cw[m] * vel.segment<3>(idx[3 * m]);
                Vec12 dfn = -kc * (sig * sig + spv * dsig) * g;
                Vec3 Ff;
                Mat3 Kf3;
                friction(vr, nrm, fn, Vec3::Zero(), P.mu_rod, K2, dt, Ff, Kf3);
                for (int m = 0; m < 4; ++m) Fv.segment<3>(3 * m) += cw[m] * Ff;
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j) Kt.block<3, 3>(3 * i, 3 * j) += cw[i] * cw[j] * Kf3;
                Vec3 vT = vr - vr.dot(nrm) * nrm;
                double u = vT.norm();
                if (u > 0.0) {
                    Vec3 gvh = std::tanh(0.5 * K2 * u) * vT / u;
                    for (int m = 0; m < 4; ++m) Kt.block<3, 12>(3 * m, 0) -= cw[m] * (-P.mu_rod) * gvh * dfn.transpose();
                }
            }
            o.Fv = Fv;
            o.Fn = fn * g;
            o.Kt = Kt;
        }
        for (size_t ip = 0; ip < pairs_.size(); ++ip) {
            const PairOut& o = po[ip];
            if (!o.on) continue;
            const auto& pr = pairs_[ip];
            const Rod &ra = rods[pr[0]], &rb = rods[pr[2]];
            const int* idx = o.idx;
            const Vec12& Fv = o.Fv;
            const Mat12& Kt = o.Kt;
            double delta = o.delta;
            for (int a = 0; a < 12; ++a) {
                R(idx[a]) -= Fv(a);
                scale_(idx[a]) = std::max(scale_(idx[a]), std::abs(Fv(a)));
                if (info) {
                    info->W_rr_n += o.Fn(a) * dxs(idx[a]);
                    info->W_rr_f += (Fv(a) - o.Fn(a)) * dxs(idx[a]);
                }
            }
            if (jac) {
                // diagonal sub-blocks into the bands, off-diagonal ones into the coupling list
                for (int a = 0; a < 6; ++a)
                    for (int c = 0; c < 6; ++c) {
                        band_[pr[0]].at(idx[a] - ra.off, idx[c] - ra.off) += Kt(a, c);
                        band_[pr[2]].at(idx[6 + a] - rb.off, idx[6 + c] - rb.off) += Kt(6 + a, 6 + c);
                    }
                Block b1, b2;
                for (int a = 0; a < 6; ++a) {
                    b1.ri[a] = idx[a];
                    b1.ci[a] = idx[6 + a];
                    b2.ri[a] = idx[6 + a];
                    b2.ci[a] = idx[a];
                }
                b1.M = Kt.block<6, 6>(0, 6);
                b2.M = Kt.block<6, 6>(6, 0);
                blocks_.push_back(b1);
                blocks_.push_back(b2);
            }
            if (info) {
                info->pen_rr = std::max(info->pen_rr, delta);
                info->n_rr += 1;
            }
        }
    }
    // round-off floor of the tolerance (as RodSystem.roundoff_floor): 4 eps max(J_ii) max|x| over the free DOFs
    floor_ = 0.0;
    if (jac) {
        double dmax = 0.0, xmax = 0.0;
        for (int k = 0; k < nr; ++k)
            for (int i = 0; i < rods[k].ndof; ++i) {
                int g = rods[k].off + i;
                if (i % 4 != 3) xmax = std::max(xmax, std::abs(qq(g)));
                if (!fixed[g]) dmax = std::max(dmax, std::abs(band_[k].at(i, i)));
            }
        floor_ = 4.0 * 2.220446049250313e-16 * dmax * xmax;
    }
    // fixed DOFs: identity rows / columns
    if (jac) {
        for (int k = 0; k < nr; ++k) {
            BandMat& B = band_[k];
            for (int i = 0; i < rods[k].ndof; ++i) {
                if (!fixed[rods[k].off + i]) continue;
                for (int j = std::max(0, i - B.ku); j <= std::min(B.n - 1, i + B.kl); ++j) {
                    B.at(i, j) = 0.0;
                    B.at(j, i) = 0.0;
                }
                B.at(i, i) = 1.0;
            }
        }
        if (!blocks_.empty()) bandA_ = band_;
    }
    double mx = 0.0, ms = 0.0;
    for (int i = 0; i < ndof; ++i) {
        if (fixed[i]) continue;
        mx = std::max(mx, std::abs(R(i)));
        ms = std::max(ms, scale_(i));
    }
    if (info) info->residual = mx;
    return ms;
}

// --------------------------------------------------------------------------------------- linear solve
bool Engine::solve(const Vec& rhs, Vec& x, int& its) {
    // A = B + P E P^T: B the per-rod band matrices (factorised), E the off-band coupling blocks of the rod-rod contacts on
    // the coupled DOFs C. Exact solution by the capacitance (Schur) system on C:
    //   z = B^-1 b,  (I + G E) y = P^T z  with G = P^T B^-1 P (block diagonal by rod),  x = z - B^-1 P E y.
    const int nr = (int)rods.size();
    its = 0;
    if (!factored_) {
        bool ok = true;
#pragma omp parallel for schedule(dynamic) reduction(&& : ok)
        for (int k = 0; k < nr; ++k) ok = ok && band_[k].factor();
        if (!ok) return false;
        cap_ready_ = false;
        factored_ = true;
    }
    auto bsolve = [&](Vec& y) {
#pragma omp parallel for schedule(dynamic)
        for (int k = 0; k < nr; ++k) band_[k].solve(y.data() + rods[k].off);
    };
    x = rhs;
    bsolve(x);
    if (blocks_.empty()) return true;
    if (!cap_ready_) {
        // coupled DOFs
        std::vector<int> C;
        for (auto& b : blocks_)
            for (int a = 0; a < 6; ++a) {
                if (!fixed[b.ri[a]]) C.push_back(b.ri[a]);
                if (!fixed[b.ci[a]]) C.push_back(b.ci[a]);
            }
        std::sort(C.begin(), C.end());
        C.erase(std::unique(C.begin(), C.end()), C.end());
        capC_ = C;
        const int nc = (int)C.size();
        std::unordered_map<int, int> pos;
        for (int i = 0; i < nc; ++i) pos[C[i]] = i;
        Eigen::MatrixXd E = Eigen::MatrixXd::Zero(nc, nc);
        for (auto& b : blocks_)
            for (int a = 0; a < 6; ++a) {
                if (fixed[b.ri[a]]) continue;
                for (int c = 0; c < 6; ++c)
                    if (!fixed[b.ci[c]]) E(pos[b.ri[a]], pos[b.ci[c]]) += b.M(a, c);
            }
        capE_ = E;
        // G: columns of B^-1 on C, restricted to C (only the same rod's entries are non-zero)
        std::vector<int> rod_of(nc);
        for (int i = 0; i < nc; ++i) {
            int k = 0;
            while (k + 1 < nr && rods[k + 1].off <= C[i]) ++k;
            rod_of[i] = k;
        }
        Eigen::MatrixXd G = Eigen::MatrixXd::Zero(nc, nc);
#pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < nc; ++i) {
            const int k = rod_of[i];
            std::vector<double> e(rods[k].ndof, 0.0);
            e[C[i] - rods[k].off] = 1.0;
            band_[k].solve(e.data());
            for (int j = 0; j < nc; ++j)
                if (rod_of[j] == k) G(j, i) = e[C[j] - rods[k].off];
        }
        Eigen::MatrixXd Mc = Eigen::MatrixXd::Identity(nc, nc) + G * E;
        capLU_.compute(Mc);
        cap_ready_ = true;
    }
    const int nc = (int)capC_.size();
    Vec y(nc);
    for (int i = 0; i < nc; ++i) y(i) = x(capC_[i]);
    Vec ys = capLU_.solve(y);
    Vec w = capE_ * ys;
    Vec corr = Vec::Zero(ndof);
    for (int i = 0; i < nc; ++i) corr(capC_[i]) = w(i);
    bsolve(corr);
    x -= corr;
    its = nc;
    return std::isfinite(x.squaredNorm());
}

// --------------------------------------------------------------------------------------- clamps
void Engine::clamp_targets(Vec& qq) {
    for (auto& cl : clamps) {
        const Rod& r = rods[cl.rod];
        int off = cl.base;
        int je = cl.end == 0 ? 0 : r.n_e - 1;
        Vec3 x0 = cl.p + cl.R * cl.X0, x1 = cl.p + cl.R * cl.X1;
        Vec3 t0 = (x1 - x0) / (x1 - x0).norm();
        Vec3 d1 = parallel_transport(r.d1[je], r.tang[je], t0);
        d1 = d1 - d1.dot(t0) * t0;
        d1 /= d1.norm();
        Vec3 m1 = cl.R * cl.m1_local;
        m1 = m1 - m1.dot(t0) * t0;
        m1 /= m1.norm();
        double th_old = q(off + 3);
        double th = signed_angle(d1, m1, t0);
        th += 2.0 * M_PI * std::nearbyint((th_old - th) / (2.0 * M_PI));
        qq.segment<3>(off) = x0;
        qq.segment<3>(off + 4) = x1;
        qq(off + 3) = th;
    }
}

// --------------------------------------------------------------------------------------- step
bool Engine::substep(double dt, double fa, double fb, const State& s0, StepInfo& info) {
    const int nb = (int)boxes.size();
    std::vector<Vec3> cbs(nb);
    std::vector<Mat3> Rbs(nb);
    for (int b = 0; b < nb; ++b) {
        Mat3 Ra, Rb;
        Vec3 ca, cb;
        interp_pose(s0.bR[b][0], s0.bc[b][0], s0.bR[b][1], s0.bc[b][1], fb, Rb, cb);
        interp_pose(s0.bR[b][0], s0.bc[b][0], s0.bR[b][1], s0.bc[b][1], fa, Ra, ca);
        boxes[b].c0 = ca;
        boxes[b].R0 = Ra;
        cbs[b] = cb;
        Rbs[b] = Rb;
    }
    for (size_t c = 0; c < clamps.size(); ++c) {
        interp_pose(s0.cR[c][0], s0.cp[c][0], s0.cR[c][1], s0.cp[c][1], fa, clamps[c].R0, clamps[c].p0);
        interp_pose(s0.cR[c][0], s0.cp[c][0], s0.cR[c][1], s0.cp[c][1], fb, clamps[c].R, clamps[c].p);
    }
    Vec q0 = q, v0 = v;
    Vec qq = q0 + dt * v0 + dt * dt * a;   // constant-acceleration extrapolation (initial guess only)
    clamp_targets(qq);
    if (P.k_rod > 0.0) {
        Mat3 Rr;
        Vec3 pr0;
        if (clamps.empty()) {
            Rr.setIdentity();
            pr0.setZero();
        } else {
            Rr = clamps[0].R0;
            pr0 = clamps[0].p0;
        }
        if (!verlet_ok(q0, Rr, pr0)) verlet_build(q0, Rr, pr0);
    } else {
        pairs_.clear();
    }
    Vec R, Rt, dq(ndof), rhs(ndof);
    int it = 0;
    bool conv = false;
    info.res_hist.clear();
    info.gmres_its = 0;
    while (it < P.max_iter) {
        double sc = residual(qq, q0, v0, dt, true, R, cbs, Rbs, &info);
        double rn = info.residual;
        info.res_hist.push_back(rn);
        if (rn <= P.rtol * sc + floor_) {
            // exactness of the candidate list: a pair in contact range that was not a candidate joins and Newton goes on
            if (verlet_final_check(qq)) {
                conv = true;
                break;
            }
            continue;
        }
        for (int i = 0; i < ndof; ++i) rhs(i) = fixed[i] ? 0.0 : -R(i);
        int its = 0;
        if (!solve(rhs, dq, its)) {
            info.fail = "linear solve failed";
            break;
        }
        info.gmres_its += its;
        double r2 = 0.0;
        for (int i = 0; i < ndof; ++i)
            if (!fixed[i]) r2 += R(i) * R(i);
        r2 = std::sqrt(r2);
        double alpha = 1.0;
        for (int l = 0; l < P.ls_max; ++l) {
            residual(qq + alpha * dq, q0, v0, dt, false, Rt, cbs, Rbs, nullptr);
            double rt2 = 0.0;
            for (int i = 0; i < ndof; ++i)
                if (!fixed[i]) rt2 += Rt(i) * Rt(i);
            if (std::sqrt(rt2) <= (1.0 - 1e-4 * alpha) * r2) break;
            alpha *= 0.5;
        }
        qq += alpha * dq;
        ++it;
    }
    for (int b = 0; b < nb; ++b) {
        boxes[b].c = cbs[b];
        boxes[b].R = Rbs[b];
    }
    if (!conv) return false;
    v = (qq - q0) / dt;
    a = (v - v0) / dt;
    q = qq;
    for (size_t k = 0; k < rods.size(); ++k) {
        rods[k].d1 = fr_[k].d1;
        rods[k].tang = fr_[k].t;
        rods[k].ref = fr_[k].ref;
    }
    t += dt;
    for (int b = 0; b < nb; ++b) {
        boxes[b].c0 = cbs[b];
        boxes[b].R0 = Rbs[b];
    }
    for (auto& c : clamps) {
        c.R0 = c.R;
        c.p0 = c.p;
    }
    info.iters = it;
    info.W_clamp = 0.0;
    for (int i = 0; i < ndof; ++i)
        if (fixed[i]) info.W_clamp += R(i) * (qq(i) - q0(i));
    info.clamp_F.clear();
    info.clamp_T.clear();
    for (auto& cl : clamps) {
        int off = cl.base;
        Vec3 x0 = q.segment<3>(off), x1 = q.segment<3>(off + 4);
        Vec3 f0 = -R.segment<3>(off), f1 = -R.segment<3>(off + 4);
        double mth = -R(off + 3);
        Vec3 t0 = (x1 - x0) / (x1 - x0).norm();
        Vec3 ref = cl.has_ref ? cl.ref : cl.p;
        info.clamp_F.push_back(f0 + f1);
        info.clamp_T.push_back((x0 - ref).cross(f0) + (x1 - ref).cross(f1) + mth * t0);
    }
    return true;
}

void Engine::step(double dt) {
#ifdef _OPENMP
    if (P.threads > 0) omp_set_num_threads(P.threads);
#endif
    State s0 = get_state();
    for (int depth = P.min_cut; depth <= P.max_cut + P.min_cut; ++depth) {
        int nsub = 1 << depth;
        bool ok = true;
        int iters = 0;
        double W[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        set_state(s0);
        StepInfo info;
        for (int k = 0; k < nsub; ++k) {
            if (!substep(dt / nsub, double(k) / nsub, double(k + 1) / nsub, s0, info)) {
                fail_hist_ = info.res_hist;
                fail_reason_ = info.fail.empty() ? "max_iter reached" : info.fail;
                ok = false;
                break;
            }
            iters += info.iters;
            W[0] += info.W_drag;
            W[1] += info.W_body_n;
            W[2] += info.W_body_f;
            W[3] += info.W_rr_n;
            W[4] += info.W_rr_f;
            W[5] += info.W_clamp;
            W[6] += info.W_body_n_rel;
            W[7] += info.W_body_f_rel;
        }
        if (ok) {
            for (auto& b : boxes) {
                b.c0 = b.c;
                b.R0 = b.R;
            }
            for (auto& c : clamps) {
                c.R0 = c.R;
                c.p0 = c.p;
            }
            info.iters = iters;
            info.cuts = depth;
            info.W_drag = W[0];
            info.W_body_n = W[1];
            info.W_body_f = W[2];
            info.W_rr_n = W[3];
            info.W_rr_f = W[4];
            info.W_clamp = W[5];
            info.W_body_n_rel = W[6];
            info.W_body_f_rel = W[7];
            last = info;
            return;
        }
    }
    set_state(s0);
    std::string h;
    for (double r : fail_hist_) h += " " + std::to_string(r);
    throw std::runtime_error("rod engine: Newton did not converge at t = " + std::to_string(t) + " s (" + fail_reason_ +
                             "; residuals of the last attempt:" + h + ")");
}

// --------------------------------------------------------------------------------------- condensed stiffness
Eigen::MatrixXd Engine::condensed_stiffness(const std::vector<int>& bodies) {
    const int nb = (int)bodies.size();
    Eigen::MatrixXd S = Eigen::MatrixXd::Zero(3 * nb, 3 * nb);
    // band_ holds the assembled (unfactored) matrix of the converged state
    for (int bi = 0; bi < nb; ++bi) {
        int b = bodies[bi];
        for (int k = 0; k < 3; ++k) {
            Vec dR = Vec::Zero(ndof);
            for (auto& pr : body_pts_[b]) {
                Vec3 col = pr.Kp.col(k);
                for (int c = 0; c < 3; ++c) {
                    dR(pr.idx[c]) -= pr.w0 * col(c);
                    dR(pr.idx[3 + c]) -= pr.w1 * col(c);
                }
            }
            Vec rhs(ndof), dq;
            for (int i = 0; i < ndof; ++i) rhs(i) = fixed[i] ? 0.0 : -dR(i);
            int its;
            if (!solve(rhs, dq, its)) throw std::runtime_error("condensed_stiffness: singular matrix");
            for (int bj = 0; bj < nb; ++bj) {
                int b2 = bodies[bj];
                Vec3 dF = Vec3::Zero();
                for (auto& pr : body_pts_[b2]) {
                    Vec3 dxp = pr.w0 * Vec3(dq(pr.idx[0]), dq(pr.idx[1]), dq(pr.idx[2])) +
                               pr.w1 * Vec3(dq(pr.idx[3]), dq(pr.idx[4]), dq(pr.idx[5]));
                    if (b2 == b) dxp(k) -= 1.0;
                    dF += pr.Kp * dxp;
                }
                S.block<3, 1>(3 * bj, 3 * bi + k) = -dF;
            }
        }
    }
    return S;
}

// --------------------------------------------------------------------------------------- energies
std::array<double, 4> Engine::energies() const {
    double Ek = 0.5 * (mass.array() * v.array() * v.array()).sum(), Eg = 0.0, Ee = 0.0;
    for (const Rod& r : rods) {
        int off = r.off, n_e = r.n_e;
        std::vector<Vec3> x(n_e + 1), m1(n_e), m2(n_e);
        std::vector<double> th(n_e);
        for (int i = 0; i <= n_e; ++i) {
            x[i] = q.segment<3>(off + 4 * i);
            Eg -= r.rhoA * r.node_len[i] * x[i].dot(P.gravity);
        }
        for (int j = 0; j < n_e; ++j) {
            th[j] = q(off + 4 * j + 3);
            Vec3 d2 = r.tang[j].cross(r.d1[j]);
            m1[j] = std::cos(th[j]) * r.d1[j] + std::sin(th[j]) * d2;
            m2[j] = -std::sin(th[j]) * r.d1[j] + std::cos(th[j]) * d2;
            Ee += stretch_energy(x[j], x[j + 1], r.l_bar[j], r.EA);
        }
        for (int i = 1; i < n_e; ++i) {
            Vec11 G;
            Mat11 H;
            double e1, e2;
            bend(x[i - 1], x[i], x[i + 1], m1[i - 1], m2[i - 1], m1[i], m2[i], r.kbar[2 * i], r.kbar[2 * i + 1], r.l_vor[i],
                 r.EI, G, H, &e1);
            twist(x[i - 1], x[i], x[i + 1], th[i - 1], th[i], r.ref[i], r.mbar[i], r.l_vor[i], r.GJ, G, H, &e2);
            Ee += e1 + e2;
        }
    }
    return {Ek, Eg, Ee, Ek + Eg + Ee};
}

}  // namespace rodn
