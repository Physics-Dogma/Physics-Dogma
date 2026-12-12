// Port of src/nonlinear/solid.py (HyperelasticSolid.element_contributions, assemble) and
// src/nonlinear/hyperelastic.py (invariants_and_derivatives, energy_derivatives, stress_and_tangent).
#include "fem_native.hpp"

#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <numeric>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace femn {

namespace {
int read_threads() {
    const char* e = std::getenv("FEM_NATIVE_THREADS");
    const int t = e ? std::atoi(e) : 1;
    return t > 0 ? t : 1;
}
int g_threads = read_threads();
}  // namespace

int num_threads() { return g_threads; }
void set_num_threads(int t) { g_threads = t > 0 ? t : 1; }

namespace {

struct Kin {  // invariants and derivatives at one quadrature point
    double J, I1b;
    double dI[9], dJ[9];
    double d2I[81], d2J[81];
};

inline double det3(const double* F) {
    return F[0] * (F[4] * F[8] - F[5] * F[7]) - F[1] * (F[3] * F[8] - F[5] * F[6]) + F[2] * (F[3] * F[7] - F[4] * F[6]);
}

// hyperelastic.invariants_and_derivatives for one F (row-major 3x3)
void invariants(const double* F, bool second, Kin& k) {
    const double J = det3(F);
    k.J = J;
    // H = F^{-T} = cof(F) / J
    double H[9];
    H[0] = (F[4] * F[8] - F[5] * F[7]) / J;
    H[1] = -(F[3] * F[8] - F[5] * F[6]) / J;
    H[2] = (F[3] * F[7] - F[4] * F[6]) / J;
    H[3] = -(F[1] * F[8] - F[2] * F[7]) / J;
    H[4] = (F[0] * F[8] - F[2] * F[6]) / J;
    H[5] = -(F[0] * F[7] - F[1] * F[6]) / J;
    H[6] = (F[1] * F[5] - F[2] * F[4]) / J;
    H[7] = -(F[0] * F[5] - F[2] * F[3]) / J;
    H[8] = (F[0] * F[4] - F[1] * F[3]) / J;
    double I1 = 0.0;
    for (int i = 0; i < 9; ++i) I1 += F[i] * F[i];
    const double a = std::pow(std::abs(J), -2.0 / 3.0);
    k.I1b = a * I1;
    for (int i = 0; i < 9; ++i) {
        k.dJ[i] = J * H[i];
        k.dI[i] = a * (2.0 * F[i] - (2.0 / 3.0) * I1 * H[i]);
    }
    if (!second) return;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int kk = 0; kk < 3; ++kk)
                for (int l = 0; l < 3; ++l) {
                    const int idx = 27 * i + 9 * j + 3 * kk + l;
                    const double HH = H[3 * i + j] * H[3 * kk + l];
                    const double HHt = H[3 * i + l] * H[3 * kk + j];
                    k.d2J[idx] = J * (HH - HHt);
                    const double I4 = (i == kk && j == l) ? 1.0 : 0.0;
                    const double FH = F[3 * i + j] * H[3 * kk + l] + F[3 * kk + l] * H[3 * i + j];
                    k.d2I[idx] = a * (2.0 * I4 - (4.0 / 3.0) * FH + (4.0 / 9.0) * I1 * HH + (2.0 / 3.0) * I1 * HHt);
                }
}

struct WDer {
    double W, W1, WJ, W11, W1J, WJJ;
};

// NeoHookeanMaterial.energy_derivatives
inline WDer energy_derivatives(const Material& m, double I1b, double J) {
    const double mu = m.mu, lam = m.lam;
    const double lnJ = std::log(J);
    WDer d;
    if (m.coupled) {
        const double J23 = std::pow(J, 2.0 / 3.0);
        const double Jm13 = std::pow(J, -1.0 / 3.0);
        d.W = 0.5 * mu * (J23 * I1b - 3.0) - mu * lnJ + 0.5 * lam * (lnJ * lnJ);
        d.W1 = 0.5 * mu * J23;
        d.WJ = mu / 3.0 * Jm13 * I1b - mu / J + lam * lnJ / J;
        d.W11 = 0.0;
        d.W1J = mu / 3.0 * Jm13;
        d.WJJ = -mu / 9.0 * Jm13 / J * I1b + mu / (J * J) + lam * (1.0 - lnJ) / (J * J);
        return d;
    }
    const double k = m.kappa;
    d.W = 0.5 * mu * (I1b - 3.0) + 0.5 * k * (lnJ * lnJ);
    d.W1 = 0.5 * mu;
    d.WJ = k * lnJ / J;
    d.W11 = 0.0;
    d.W1J = 0.0;
    d.WJJ = k * (1.0 - lnJ) / (J * J);
    return d;
}

// K_(ai)(bk) += sum_jl g_aj A_ijkl g_bl   (A 81, g 10 x 3, K 30 x 30)
inline void add_gtag(const double* A, const double* g, double* K) {
    for (int i = 0; i < 3; ++i)
        for (int kk = 0; kk < 3; ++kk) {
            // T_al = sum_j g_aj A_ijkl
            double T[10][3];
            for (int a = 0; a < 10; ++a)
                for (int l = 0; l < 3; ++l) {
                    double s = 0.0;
                    for (int j = 0; j < 3; ++j) s += g[3 * a + j] * A[27 * i + 9 * j + 3 * kk + l];
                    T[a][l] = s;
                }
            for (int a = 0; a < 10; ++a) {
                double* Krow = K + 30 * (3 * a + i);
                for (int b = 0; b < 10; ++b)
                    Krow[3 * b + kk] += T[a][0] * g[3 * b] + T[a][1] * g[3 * b + 1] + T[a][2] * g[3 * b + 2];
            }
        }
}

// f_ai += sum_j P_ij g_aj
inline void gtp(const double* P, const double* g, double* out) {
    for (int a = 0; a < 10; ++a)
        for (int i = 0; i < 3; ++i)
            out[3 * a + i] = P[3 * i] * g[3 * a] + P[3 * i + 1] * g[3 * a + 1] + P[3 * i + 2] * g[3 * a + 2];
}

}  // namespace

Hyperelastic::Hyperelastic(int M_, int G_, const double* g_, const double* w_, const double* V_, Material mat_,
                           bool mean_dilatation)
    : M(M_), G(G_), g(g_, g_ + static_cast<size_t>(M_) * G_ * 30), w(w_, w_ + static_cast<size_t>(M_) * G_),
      V(V_, V_ + M_), mat(mat_), mean_dil(mean_dilatation) {}

double Hyperelastic::element(int e, const double* ue, bool tangent, double* fe, double* Ke) const {
    const double* ge = g.data() + static_cast<size_t>(e) * G * 30;
    const double* we = w.data() + static_cast<size_t>(e) * G;
    std::fill(fe, fe + 30, 0.0);
    if (tangent) std::fill(Ke, Ke + 900, 0.0);
    Kin kin[8];
    double F[9];
    for (int q = 0; q < G; ++q) {
        const double* gq = ge + 30 * q;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                double s = 0.0;
                for (int a = 0; a < 10; ++a) s += ue[3 * a + i] * gq[3 * a + j];
                F[3 * i + j] = (i == j ? 1.0 : 0.0) + s;
            }
        if (det3(F) <= 0.0) throw InvertedElement();
        invariants(F, tangent, kin[q]);
    }
    double We = 0.0;
    if (!mean_dil) {
        double P[9], A[81], tmp[30];
        for (int q = 0; q < G; ++q) {
            const Kin& k = kin[q];
            const WDer d = energy_derivatives(mat, k.I1b, k.J);
            We += we[q] * d.W;
            for (int i = 0; i < 9; ++i) P[i] = (d.W1 * k.dI[i] + d.WJ * k.dJ[i]) * we[q];
            gtp(P, ge + 30 * q, tmp);
            for (int i = 0; i < 30; ++i) fe[i] += tmp[i];
            if (tangent) {
                for (int ij = 0; ij < 9; ++ij)
                    for (int kl = 0; kl < 9; ++kl) {
                        const int idx = 9 * ij + kl;
                        const double v = d.W11 * k.dI[ij] * k.dI[kl] +
                                         d.W1J * (k.dI[ij] * k.dJ[kl] + k.dJ[ij] * k.dI[kl]) +
                                         d.WJJ * k.dJ[ij] * k.dJ[kl] + d.W1 * k.d2I[idx] + d.WJ * k.d2J[idx];
                        A[idx] = v * we[q];
                    }
                add_gtag(A, ge + 30 * q, Ke);
            }
        }
        return We;
    }
    // ---- mean dilatation
    const double Ve = V[e];
    double th = 0.0;
    for (int q = 0; q < G; ++q) th += we[q] * kin[q].J;
    const double theta = th / Ve;
    WDer d[8];
    double gI[8][30], gJ[8][30];
    double grad_theta[30] = {0}, SJ = 0.0;
    for (int q = 0; q < G; ++q) {
        d[q] = energy_derivatives(mat, kin[q].I1b, theta);
        We += we[q] * d[q].W;
        gtp(kin[q].dI, ge + 30 * q, gI[q]);
        gtp(kin[q].dJ, ge + 30 * q, gJ[q]);
        for (int a = 0; a < 30; ++a) grad_theta[a] += we[q] * gJ[q][a];
        SJ += we[q] * d[q].WJ;
    }
    for (int a = 0; a < 30; ++a) grad_theta[a] /= Ve;
    for (int q = 0; q < G; ++q) {
        const double c = we[q] * d[q].W1;
        for (int a = 0; a < 30; ++a) fe[a] += c * gI[q][a];
    }
    for (int a = 0; a < 30; ++a) fe[a] += SJ * grad_theta[a];
    if (!tangent) return We;
    double A[81];
    const double sv = SJ / Ve;
    double h[30] = {0}, SJJ = 0.0;
    for (int q = 0; q < G; ++q) {
        const Kin& k = kin[q];
        for (int idx = 0; idx < 81; ++idx) {
            double v = d[q].W1 * k.d2I[idx] + sv * k.d2J[idx];
            if (d[q].W11 != 0.0) v += d[q].W11 * k.dI[idx / 9] * k.dI[idx % 9];
            A[idx] = v * we[q];
        }
        add_gtag(A, ge + 30 * q, Ke);
        const double c = we[q] * d[q].W1J;
        for (int a = 0; a < 30; ++a) h[a] += c * gI[q][a];
        SJJ += we[q] * d[q].WJJ;
    }
    for (int a = 0; a < 30; ++a)
        for (int b = 0; b < 30; ++b)
            Ke[30 * a + b] += h[a] * grad_theta[b] + grad_theta[a] * h[b] + SJJ * grad_theta[a] * grad_theta[b];
    return We;
}

namespace {
// energy_derivatives with log(J), J^(2/3), J^(-1/3) given (the same expressions; for the mean-dilatation element
// they are the same at all quadrature points, J = theta)
inline WDer energy_derivatives_pre(const Material& m, double I1b, double J, double lnJ, double J23, double Jm13) {
    const double mu = m.mu, lam = m.lam;
    WDer d;
    if (m.coupled) {
        d.W = 0.5 * mu * (J23 * I1b - 3.0) - mu * lnJ + 0.5 * lam * (lnJ * lnJ);
        d.W1 = 0.5 * mu * J23;
        d.WJ = mu / 3.0 * Jm13 * I1b - mu / J + lam * lnJ / J;
        d.W11 = 0.0;
        d.W1J = mu / 3.0 * Jm13;
        d.WJJ = -mu / 9.0 * Jm13 / J * I1b + mu / (J * J) + lam * (1.0 - lnJ) / (J * J);
        return d;
    }
    const double k = m.kappa;
    d.W = 0.5 * mu * (I1b - 3.0) + 0.5 * k * (lnJ * lnJ);
    d.W1 = 0.5 * mu;
    d.WJ = k * lnJ / J;
    d.W11 = 0.0;
    d.W1J = 0.0;
    d.WJJ = k * (1.0 - lnJ) / (J * J);
    return d;
}

}  // namespace

namespace {
template <int NP>
double element_reduced_t(const Hyperelastic& hs, int e, const double* B, int r_rt, const double* q, bool tangent,
                         double wgt, double* fr, double* Kr) {
    const int r = NP > 0 ? NP : r_rt;  // (padded: B, q, fr, Kr have r = NP columns, the extra ones zero)
    const int G = hs.G;
    const Material& mat = hs.mat;
    const bool mean_dil = hs.mean_dil;
    const std::vector<double>& V = hs.V;
    // Per quadrature point, with f = vec F, h = vec H (H = F^-T), a = J^(-2/3), I1 = |F|^2 (hyperelastic.py):
    //   dI = a (2 f - 2/3 I1 h),  dJ = J h,
    //   d2I = a (2 I4 - 4/3 (f h^T + h f^T) + 4/9 I1 h h^T + 2/3 I1 T),  d2J = J (h h^T - T),
    // T_ijkl = H_il H_kj. A = W1 d2I + s d2J (+ rank terms in dI, dJ) projected on B (9 x r):
    //   B^T A B = B^T (2 a W1 B + c_T Z) + rank terms in b_f = B^T f, b_h = B^T h,
    // with the columns of Z the vec of H B_d^T H (B^T T B = B^T Z), c_T = 2/3 a W1 I1 - s J.
    const double* we = hs.w.data() + static_cast<size_t>(e) * G;
    struct Pt {
        double F[9], H[9], J, I1, a, I1b;
    };
    Pt pt[8];
    for (int qq = 0; qq < G; ++qq) {
        const double* Bq = B + static_cast<size_t>(qq) * 9 * r;
        Pt& p = pt[qq];
        if constexpr (NP > 0) {
            Eigen::Map<Eigen::Matrix<double, 9, 1>>(p.F).noalias() =
                Eigen::Map<const Eigen::Matrix<double, 9, NP, Eigen::RowMajor>>(Bq).lazyProduct(
                    Eigen::Map<const Eigen::Matrix<double, NP, 1>>(q));
            p.F[0] += 1.0;
            p.F[4] += 1.0;
            p.F[8] += 1.0;
        } else
        for (int i = 0; i < 9; ++i) {  // F = I + B q: dot products in 8 interleaved partial sums
            const double* Bi = Bq + i * r;
            double acc[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            int c = 0;
            for (; c + 8 <= r; c += 8)
                for (int l = 0; l < 8; ++l) acc[l] += Bi[c + l] * q[c + l];
            double sacc = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
            for (; c < r; ++c) sacc += Bi[c] * q[c];
            p.F[i] = (i % 4 == 0 ? 1.0 : 0.0) + sacc;
        }
        const double* F = p.F;
        const double J = det3(F);
        if (J <= 0.0) throw InvertedElement();
        p.J = J;
        const double iJ = 1.0 / J;
        p.H[0] = (F[4] * F[8] - F[5] * F[7]) * iJ;
        p.H[1] = -(F[3] * F[8] - F[5] * F[6]) * iJ;
        p.H[2] = (F[3] * F[7] - F[4] * F[6]) * iJ;
        p.H[3] = -(F[1] * F[8] - F[2] * F[7]) * iJ;
        p.H[4] = (F[0] * F[8] - F[2] * F[6]) * iJ;
        p.H[5] = -(F[0] * F[7] - F[1] * F[6]) * iJ;
        p.H[6] = (F[1] * F[5] - F[2] * F[4]) * iJ;
        p.H[7] = -(F[0] * F[5] - F[2] * F[3]) * iJ;
        p.H[8] = (F[0] * F[4] - F[1] * F[3]) * iJ;
        double I1 = 0.0;
        for (int i = 0; i < 9; ++i) I1 += F[i] * F[i];
        p.I1 = I1;
        p.a = std::pow(std::abs(J), -2.0 / 3.0);
        p.I1b = p.a * I1;
    }
    thread_local std::vector<double> Ke, W, bf, bh, gtr, hr;
    if (tangent) {
        Ke.assign(static_cast<size_t>(r) * r, 0.0);
        W.resize(9 * static_cast<size_t>(r));
    }
    bf.resize(r);
    bh.resize(r);
    // b = B^T v
    auto bt = [&](const double* Bq, const double* v, double* b) {
        if constexpr (NP > 0) {
            Eigen::Map<Eigen::Matrix<double, NP, 1>>(b).noalias() =
                Eigen::Map<const Eigen::Matrix<double, 9, NP, Eigen::RowMajor>>(Bq).transpose().lazyProduct(
                    Eigen::Map<const Eigen::Matrix<double, 9, 1>>(v));
            return;
        }
        for (int c = 0; c < r; ++c) b[c] = 0.0;
        for (int k = 0; k < 9; ++k) {
            const double x = v[k];
            const double* Bk = Bq + k * r;
            for (int c = 0; c < r; ++c) b[c] += x * Bk[c];
        }
    };
    // Ke += B^T M B with M = alpha I + beta T (T_(ij)(kl) = H_il H_kj), + c_hh b_h b_h^T + c_fh (b_f b_h^T + b_h b_f^T)
    auto tangent_q = [&](const double* Bq, const Pt& p, double alpha, double beta, double c_hh, double c_fh) {
        const double* H = p.H;
        double M[81];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                for (int k = 0; k < 3; ++k)
                    for (int l = 0; l < 3; ++l)
                        M[9 * (3 * i + j) + 3 * k + l] = beta * (H[3 * i + l] * H[3 * k + j]) + ((i == k && j == l) ? alpha : 0.0);
        if constexpr (NP > 0) {  // fixed sizes: Eigen's unrolled products
            using BM = Eigen::Map<const Eigen::Matrix<double, 9, NP, Eigen::RowMajor>>;
            using KM = Eigen::Map<Eigen::Matrix<double, NP, NP, Eigen::RowMajor>>;
            using VM = Eigen::Map<const Eigen::Matrix<double, NP, 1>>;
            BM Bm(Bq);
            Eigen::Map<const Eigen::Matrix<double, 9, 9, Eigen::RowMajor>> Mm(M);
            const Eigen::Matrix<double, 9, NP, Eigen::RowMajor> Wm = Mm.lazyProduct(Bm);
            KM Km(Ke.data());
            VM vh(bh.data()), vf(bf.data());
            Km.noalias() += Bm.transpose().lazyProduct(Wm);
            Km.noalias() += (c_hh * vh + c_fh * vf) * vh.transpose() + (c_fh * vh) * vf.transpose();
            return;
        }
        double* Wp = W.data();
        for (int i = 0; i < 9; ++i) {  // W = M B
            double* Wi = Wp + i * r;
            for (int c = 0; c < r; ++c) Wi[c] = 0.0;
            for (int k = 0; k < 9; ++k) {
                const double m = M[9 * i + k];
                const double* Bk = Bq + k * r;
                for (int c = 0; c < r; ++c) Wi[c] += m * Bk[c];
            }
        }
        double* K = Ke.data();
        for (int c = 0; c < r; ++c) {  // Ke += B^T W
            double* Kc = K + c * r;
            for (int k = 0; k < 9; ++k) {
                const double b = Bq[k * r + c];
                const double* Wk = Wp + k * r;
                for (int d = 0; d < r; ++d) Kc[d] += b * Wk[d];
            }
            const double hc = c_hh * bh[c] + c_fh * bf[c], fc = c_fh * bh[c];
            for (int d = 0; d < r; ++d) Kc[d] += hc * bh[d] + fc * bf[d];
        }
    };
    double We = 0.0;
    if (!mean_dil) {
        for (int qq = 0; qq < G; ++qq) {
            const double* Bq = B + static_cast<size_t>(qq) * 9 * r;
            const Pt& p = pt[qq];
            const WDer d = energy_derivatives(mat, p.I1b, p.J);
            We += we[qq] * d.W;
            bt(Bq, p.F, bf.data());
            bt(Bq, p.H, bh.data());
            // f_r = w (W1 dI + WJ dJ) projected: dI = a (2 b_f - 2/3 I1 b_h), dJ = J b_h
            const double cf = we[qq] * d.W1 * p.a * 2.0;
            const double ch = we[qq] * (d.W1 * p.a * (-2.0 / 3.0) * p.I1 + d.WJ * p.J);
            for (int c = 0; c < r; ++c) fr[c] += wgt * (cf * bf[c] + ch * bh[c]);
            if (tangent) {
                // rank terms W11 dI dI^T + W1J (dI dJ^T + dJ dI^T) + WJJ dJ dJ^T in b_f, b_h, and W1 d2I + WJ d2J
                const double ai = 2.0 * p.a, bi = -(2.0 / 3.0) * p.a * p.I1;  // dI = ai f + bi h
                const double c_ff = d.W11 * ai * ai;
                const double c_fh0 = d.W11 * ai * bi + d.W1J * ai * p.J;
                const double c_hh0 = d.W11 * bi * bi + 2.0 * d.W1J * bi * p.J + d.WJJ * p.J * p.J;
                const double alpha = we[qq] * 2.0 * p.a * d.W1;
                const double beta = we[qq] * ((2.0 / 3.0) * p.a * d.W1 * p.I1 - d.WJ * p.J);
                const double c_hh = we[qq] * (c_hh0 + (4.0 / 9.0) * p.a * d.W1 * p.I1 + d.WJ * p.J);
                const double c_fh = we[qq] * (c_fh0 - (4.0 / 3.0) * p.a * d.W1);
                tangent_q(Bq, p, alpha, beta, c_hh, c_fh);
                if (c_ff != 0.0)
                    for (int c = 0; c < r; ++c)
                        for (int dd = 0; dd < r; ++dd) Ke[c * r + dd] += we[qq] * c_ff * bf[c] * bf[dd];
            }
        }
    } else {
        // ---- mean dilatation (Hyperelastic::element, in reduced coordinates)
        const double Ve = V[e];
        double th = 0.0;
        for (int qq = 0; qq < G; ++qq) th += we[qq] * pt[qq].J;
        const double theta = th / Ve;
        const double lnT = std::log(theta);
        const double T23 = mat.coupled ? std::pow(theta, 2.0 / 3.0) : 0.0;
        const double Tm13 = mat.coupled ? std::pow(theta, -1.0 / 3.0) : 0.0;
        WDer d[8];
        thread_local std::vector<double> BF, BH;  // b_f, b_h per point
        BF.resize(static_cast<size_t>(G) * r);
        BH.resize(static_cast<size_t>(G) * r);
        gtr.assign(r, 0.0);
        if (tangent) hr.assign(r, 0.0);
        double SJ = 0.0;
        for (int qq = 0; qq < G; ++qq) {
            const double* Bq = B + static_cast<size_t>(qq) * 9 * r;
            const Pt& p = pt[qq];
            d[qq] = energy_derivatives_pre(mat, p.I1b, theta, lnT, T23, Tm13);
            We += we[qq] * d[qq].W;
            double* bfq = BF.data() + qq * r;
            double* bhq = BH.data() + qq * r;
            bt(Bq, p.F, bfq);
            bt(Bq, p.H, bhq);
            // reduced gI = a (2 b_f - 2/3 I1 b_h), gJ = J b_h
            const double cf = 2.0 * p.a, ch = -(2.0 / 3.0) * p.a * p.I1;
            const double c1 = wgt * we[qq] * d[qq].W1;
            for (int c = 0; c < r; ++c) {
                const double gI = cf * bfq[c] + ch * bhq[c];
                fr[c] += c1 * gI;
                if (tangent) hr[c] += (we[qq] * d[qq].W1J) * gI;
                gtr[c] += (we[qq] * p.J) * bhq[c];
            }
            SJ += we[qq] * d[qq].WJ;
        }
        for (int c = 0; c < r; ++c) gtr[c] /= Ve;
        for (int c = 0; c < r; ++c) fr[c] += (wgt * SJ) * gtr[c];
        if (!tangent) return We;
        const double sv = SJ / Ve;
        double SJJ = 0.0;
        for (int qq = 0; qq < G; ++qq) {
            const double* Bq = B + static_cast<size_t>(qq) * 9 * r;
            const Pt& p = pt[qq];
            std::copy(BF.data() + qq * r, BF.data() + (qq + 1) * r, bf.data());
            std::copy(BH.data() + qq * r, BH.data() + (qq + 1) * r, bh.data());
            // A = W1 d2I + sv d2J (+ W11 dI dI^T)
            const double W1 = d[qq].W1;
            const double alpha = we[qq] * 2.0 * p.a * W1;
            const double beta = we[qq] * ((2.0 / 3.0) * p.a * W1 * p.I1 - sv * p.J);
            double c_hh = we[qq] * ((4.0 / 9.0) * p.a * W1 * p.I1 + sv * p.J);
            double c_fh = we[qq] * (-(4.0 / 3.0) * p.a * W1);
            double c_ff = 0.0;
            if (d[qq].W11 != 0.0) {
                const double ai = 2.0 * p.a, bi = -(2.0 / 3.0) * p.a * p.I1;
                c_ff = we[qq] * d[qq].W11 * ai * ai;
                c_fh += we[qq] * d[qq].W11 * ai * bi;
                c_hh += we[qq] * d[qq].W11 * bi * bi;
            }
            tangent_q(Bq, p, alpha, beta, c_hh, c_fh);
            if (c_ff != 0.0)
                for (int c = 0; c < r; ++c)
                    for (int dd = 0; dd < r; ++dd) Ke[c * r + dd] += c_ff * bf[c] * bf[dd];
            SJJ += we[qq] * d[qq].WJJ;
        }
        for (int c = 0; c < r; ++c)
            for (int dd = 0; dd < r; ++dd)
                Ke[c * r + dd] += hr[c] * gtr[dd] + gtr[c] * hr[dd] + SJJ * gtr[c] * gtr[dd];
    }
    if (tangent)
        for (int c = 0; c < r * r; ++c) Kr[c] += wgt * Ke[c];
    return We;
}

}  // namespace

double Hyperelastic::element_reduced(int e, const double* B, int r, const double* q, bool tangent, double wgt,
                                     double* fr, double* Kr) const {
    switch (r) {  // r padded to a multiple of 8 by the caller for these sizes (compile-time loop lengths)
        case 8: return element_reduced_t<8>(*this, e, B, r, q, tangent, wgt, fr, Kr);
        case 16: return element_reduced_t<16>(*this, e, B, r, q, tangent, wgt, fr, Kr);
        case 24: return element_reduced_t<24>(*this, e, B, r, q, tangent, wgt, fr, Kr);
        case 32: return element_reduced_t<32>(*this, e, B, r, q, tangent, wgt, fr, Kr);
        case 40: return element_reduced_t<40>(*this, e, B, r, q, tangent, wgt, fr, Kr);
        case 48: return element_reduced_t<48>(*this, e, B, r, q, tangent, wgt, fr, Kr);
        case 56: return element_reduced_t<56>(*this, e, B, r, q, tangent, wgt, fr, Kr);
        case 64: return element_reduced_t<64>(*this, e, B, r, q, tangent, wgt, fr, Kr);
        default: return element_reduced_t<0>(*this, e, B, r, q, tangent, wgt, fr, Kr);
    }
}

// ------------------------------------------------------------------ assembly
Assembler::Assembler(const Hyperelastic& s, int n_nodes, const int64_t* tets) : solid(s), n_dof(3 * n_nodes) {
    const int M = s.M;
    dofs.resize(static_cast<size_t>(M) * 30);
    for (int e = 0; e < M; ++e)
        for (int a = 0; a < 10; ++a)
            for (int i = 0; i < 3; ++i) dofs[30 * e + 3 * a + i] = static_cast<int32_t>(3 * tets[10 * e + a] + i);
    // entries (row, col) of every element block, sorted (as np.unique of row * n + col)
    const size_t ne = static_cast<size_t>(M) * 900;
    std::vector<int64_t> key(ne);
    for (int e = 0; e < M; ++e)
        for (int a = 0; a < 30; ++a)
            for (int b = 0; b < 30; ++b)
                key[900 * static_cast<size_t>(e) + 30 * a + b] =
                    static_cast<int64_t>(dofs[30 * e + a]) * n_dof + dofs[30 * e + b];
    std::vector<int64_t> order(ne);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int64_t x, int64_t y) { return key[x] < key[y]; });
    indptr.assign(n_dof + 1, 0);
    gptr.clear();
    gsrc.resize(ne);
    int64_t last = -1;
    for (size_t p = 0; p < ne; ++p) {
        const int64_t kx = key[order[p]];
        if (kx != last) {
            gptr.push_back(static_cast<int64_t>(p));
            indices.push_back(static_cast<int32_t>(kx % n_dof));
            indptr[kx / n_dof + 1] += 1;
            last = kx;
        }
        gsrc[p] = order[p];  // stable sort: increasing flat index within an entry (bincount order)
    }
    gptr.push_back(static_cast<int64_t>(ne));
    for (int r = 0; r < n_dof; ++r) indptr[r + 1] += indptr[r];
    // force gather
    const size_t nf = static_cast<size_t>(M) * 30;
    std::vector<int64_t> ford(nf);
    std::iota(ford.begin(), ford.end(), 0);
    std::stable_sort(ford.begin(), ford.end(), [&](int64_t x, int64_t y) { return dofs[x] < dofs[y]; });
    fptr.assign(n_dof + 1, 0);
    for (size_t p = 0; p < nf; ++p) fptr[dofs[ford[p]] + 1] += 1;
    for (int r = 0; r < n_dof; ++r) fptr[r + 1] += fptr[r];
    fsrc = ford;
}

double Assembler::assemble(const double* u, bool tangent, double* f, double* data) const {
    const int M = solid.M;
    We_.resize(M);
    fe_.resize(static_cast<size_t>(M) * 30);
    if (tangent) Ke_.resize(static_cast<size_t>(M) * 900);
    bool inverted = false;
#pragma omp parallel for schedule(static) num_threads(num_threads()) if (num_threads() > 1)
    for (int e = 0; e < M; ++e) {
        double ue[30];
        for (int i = 0; i < 30; ++i) ue[i] = u[dofs[30 * e + i]];
        try {
            We_[e] = solid.element(e, ue, tangent, fe_.data() + 30 * static_cast<size_t>(e),
                                   tangent ? Ke_.data() + 900 * static_cast<size_t>(e) : nullptr);
        } catch (const InvertedElement&) {
#pragma omp atomic write
            inverted = true;
        }
    }
    if (inverted) throw InvertedElement();
    double E = 0.0;
    for (int e = 0; e < M; ++e) E += We_[e];
#pragma omp parallel for schedule(static) num_threads(num_threads()) if (num_threads() > 1)
    for (int r = 0; r < n_dof; ++r) {
        double s = 0.0;
        for (int64_t p = fptr[r]; p < fptr[r + 1]; ++p) s += fe_[fsrc[p]];
        f[r] = s;
    }
    if (tangent) {
        const int64_t nnz = static_cast<int64_t>(indices.size());
#pragma omp parallel for schedule(static) num_threads(num_threads()) if (num_threads() > 1)
        for (int64_t p = 0; p < nnz; ++p) {
            double s = 0.0;
            for (int64_t k = gptr[p]; k < gptr[p + 1]; ++k) s += Ke_[gsrc[k]];
            data[p] = s;
        }
    }
    return E;
}

}  // namespace femn
