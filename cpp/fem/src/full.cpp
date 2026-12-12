// Port of the full-model path of DynamicFEMObject (src/grasp/fem_dynamic.py): FactorizedLowRank,
// _op, _refactor, _solve_nonlinear (scipy's GMRES, restart 40, one cycle), _residual_dyn /
// _residual_nonlinear, _newton_dyn and step.
#include "full.hpp"


#include <algorithm>
#include <cstdio>
#include <limits>
#include <numeric>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace femn {

// ------------------------------------------------------------------ sparse helpers
void CSR::matvec_add(const double* x, double* y, double a) const {
#pragma omp parallel for schedule(static) num_threads(num_threads()) if (num_threads() > 1 && n > 20000)
    for (int r = 0; r < n; ++r) {
        double s = 0.0;
        for (int p = indptr[r]; p < indptr[r + 1]; ++p) s += data[p] * x[indices[p]];
        y[r] += a * s;
    }
}

SpMat CSR::to_sparse() const {
    Eigen::Map<const SpMat> m(n, n, static_cast<int>(data.size()), indptr.data(), indices.data(), data.data());
    return SpMat(m);
}

void ContactTangent::matvec_add(const double* x, double* y, double a) const {
    const size_t nf = fdofs.size() / 18;
    for (size_t f = 0; f < nf; ++f) {
        const int* d = fdofs.data() + 18 * f;
        const double* K = Ke.data() + 324 * f;
        for (int i = 0; i < 18; ++i) {
            double s = 0.0;
            for (int j = 0; j < 18; ++j) s += K[18 * i + j] * x[d[j]];
            y[d[i]] += a * s;
        }
    }
}

ContactTangent ContactTangent::scaled(double c) const {
    ContactTangent out = *this;
    if (c == 1.0) return out;
    for (double& x : out.Ke) x *= c;
    out.M *= c;
    for (double& x : out.mval) x *= c;
    return out;
}

void ContactTangent::set_sparse_from_dense() {
    const int s = static_cast<int>(S.size());
    mptr.assign(s + 1, 0);
    mrow.clear();
    mval.clear();
    for (int j = 0; j < s; ++j) {
        for (int i = 0; i < s; ++i)
            if (M(i, j) != 0.0) {
                mrow.push_back(i);
                mval.push_back(M(i, j));
            }
        mptr[j + 1] = static_cast<int>(mrow.size());
    }
}

// ------------------------------------------------------------------ factorised operator
LowRankOp::LowRankOp(const SpMat& A, const std::vector<int>& cand_dofs, const SupernodalLLT* proto)
    : n(static_cast<int>(A.rows())) {
    if (proto && proto->analyzed() && proto->same_pattern(A)) llt.share_analysis(*proto);
    if (!llt.factorize(A)) {  // not positive definite: LDL^T
        ldlt = std::make_unique<Eigen::SimplicialLDLT<SpMat, Eigen::Lower, Eigen::AMDOrdering<int>>>(A);
        if (ldlt->info() != Eigen::Success) throw std::runtime_error("factorisation of the step operator failed");
    }
    cand = cand_dofs;
    std::sort(cand.begin(), cand.end());
    cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
    row.assign(n, -1);
    for (size_t i = 0; i < cand.size(); ++i) row[cand[i]] = static_cast<int>(i);
    colidx.assign(n, -1);
    full_columns = true;  // whole columns up to 1 GB (ensure_columns), then the candidate rows
}

Vec LowRankOp::solveA(const Vec& b) const {
    if (ldlt) return ldlt->solve(b);
    Vec x = b;
    llt.solve_inplace(x.data(), 1);
    return x;
}

void LowRankOp::solveA_block(double* X, int nrhs) const {
    if (ldlt) {
        Eigen::Map<Eigen::MatrixXd> M(X, n, nrhs);
        M = ldlt->solve(Eigen::MatrixXd(M));
        return;
    }
    llt.solve_inplace(X, nrhs);
}

void LowRankOp::ensure_columns(const std::vector<int>& S) {
    std::vector<int> miss;
    for (int j : S)
        if (colidx[j] < 0) miss.push_back(j);
    if (miss.empty()) return;
    if (full_columns && static_cast<double>(ncols + miss.size()) * n * 8.0 > 1.0e9) {
        // memory cap of the whole columns: keep the candidate rows only from now on
        std::vector<double> rows_only(cand.size() * static_cast<size_t>(ncols));
        for (int c = 0; c < ncols; ++c)
            for (size_t i = 0; i < cand.size(); ++i)
                rows_only[i + cand.size() * c] = cols[static_cast<size_t>(cand[i]) + static_cast<size_t>(n) * c];
        cols.swap(rows_only);
        full_columns = false;
    }
    const size_t nc = col_rows();
    const int base = ncols;
    cols.resize(nc * static_cast<size_t>(ncols + miss.size()));
    const int m = static_cast<int>(miss.size());
    const int chunk = 64;
    std::vector<double> E;
    for (int k0 = 0; k0 < m; k0 += chunk) {
        const int mk = std::min(chunk, m - k0);
        E.assign(static_cast<size_t>(n) * mk, 0.0);
        for (int k = 0; k < mk; ++k) E[static_cast<size_t>(n) * k + miss[k0 + k]] = 1.0;
        solveA_block(E.data(), mk);
        for (int k = 0; k < mk; ++k) {
            double* c = cols.data() + nc * static_cast<size_t>(base + k0 + k);
            const double* z = E.data() + static_cast<size_t>(n) * k;
            if (full_columns)
                std::copy(z, z + n, c);
            else
                for (size_t i = 0; i < nc; ++i) c[i] = z[cand[i]];
        }
    }
    for (int k = 0; k < m; ++k) colidx[miss[k]] = base + k;
    ncols += m;
}

void LowRankOp::prepare(const ContactTangent& kc, Prepared& p) {
    p.kc = &kc;
    if (kc.empty()) return;
    const std::vector<int>& S = kc.S;
    for (int j : S)
        if (row[j] < 0) throw std::runtime_error("contact DOF outside the candidate DOFs");
    ensure_columns(S);
    const int s = static_cast<int>(S.size());
    if (static_cast<int>(kc.mptr.size()) != s + 1) const_cast<ContactTangent&>(kc).set_sparse_from_dense();
    // W = I - M G with G = (A^{-1})_SS, M sparse: column j of W from column j of G
    Eigen::MatrixXd W = Eigen::MatrixXd::Identity(s, s);
    std::vector<double> g(s);
    for (int j = 0; j < s; ++j) {
        const int cj = colidx[S[j]];
        for (int k = 0; k < s; ++k) g[k] = col(S[k], cj);
        double* Wj = W.data() + static_cast<size_t>(s) * j;
        for (int k = 0; k < s; ++k) {
            const double gk = g[k];
            if (gk == 0.0) continue;
            for (int q = kc.mptr[k]; q < kc.mptr[k + 1]; ++q) Wj[kc.mrow[q]] -= kc.mval[q] * gk;
        }
    }
    p.lu.compute(W);
    for (int i = 0; i < s; ++i)
        if (p.lu.matrixLU()(i, i) == 0.0) throw std::runtime_error("singular matrix");
}

Vec LowRankOp::solve(const Vec& b, const Prepared& p) const {
    Vec x0 = solveA(b);
    if (p.kc == nullptr || p.kc->empty()) return x0;
    const std::vector<int>& S = p.kc->S;
    const int s = static_cast<int>(S.size());
    Vec xs(s);
    for (int i = 0; i < s; ++i) xs[i] = x0[S[i]];
    const Vec y = p.lu.solve(p.kc->M * xs);
    if (full_columns && static_cast<double>(s) * n < 1.6 * static_cast<double>(llt_entries())) {
        // A^{-1} (b + E_S y) = x0 + Z_S y: one pass over the cached columns (row blocks, x0 in cache), cheaper
        // than a second solve for a small S
        std::vector<const double*> cp(s);
        for (int i = 0; i < s; ++i) cp[i] = cols.data() + static_cast<size_t>(n) * colidx[S[i]];
        const int B = 2048;
        for (int r0 = 0; r0 < n; r0 += B) {
            const int r1 = std::min(n, r0 + B);
            double* xb = x0.data();
            for (int i = 0; i < s; ++i) {
                const double yi = y[i];
                const double* c = cp[i];
                for (int q = r0; q < r1; ++q) xb[q] += yi * c[q];
            }
        }
        return x0;
    }
    Vec rhs = b;
    for (int i = 0; i < s; ++i) rhs[S[i]] += y[i];
    return solveA(rhs);
}

// ------------------------------------------------------------------ stepper
FullStepper::FullStepper(std::shared_ptr<Surface> s, std::vector<int> nid, Vec m3_, Vec fg_, CSR K_, bool linear_,
                         double alpha_, double beta_, std::shared_ptr<Hyperelastic> solid_,
                         std::shared_ptr<Assembler> asmb, std::vector<double> Kref_data)
    : n(static_cast<int>(m3_.size())), surf(std::move(s)), node_ids(std::move(nid)), m3(std::move(m3_)),
      fg(std::move(fg_)), K(std::move(K_)), linear(linear_), alpha(alpha_), beta(beta_), solid(std::move(solid_)),
      assembler(std::move(asmb)) {
    if (static_cast<int>(node_ids.size()) != surf->nl) throw std::invalid_argument("node_ids: one per local node");
    if (K.n != n) throw std::invalid_argument("K: (3N, 3N)");
    for (int j : node_ids)
        for (int i = 0; i < 3; ++i) cand.push_back(3 * j + i);
    if (!linear) {
        if (!assembler) throw std::invalid_argument("the nonlinear model needs the assembler");
        if (assembler->n_dof != n) throw std::invalid_argument("assembler size");
        Kref.n = n;
        Kref.indptr.assign(assembler->indptr.begin(), assembler->indptr.end());
        Kref.indices = assembler->indices;
        if (Kref_data.size() != Kref.indices.size()) throw std::invalid_argument("K_ref data: assembler pattern");
        Kref.data = std::move(Kref_data);
    }
}

LowRankOp& FullStepper::op(const Substep& sub) {
    const Scheme& sc = sub.sch;
    const double h = sc.h;
    const auto key = std::make_pair(static_cast<long long>(std::llround(h * 1e15)), sc.ga);  // (round(h, 15), ga)
    auto it = ops.find(key);
    if (it != ops.end()) return *it->second;
    const double t0 = now_s();
    const double c_m = sc.cI + alpha * sc.cV;
    SpMat Dm(n, n);
    {
        std::vector<Eigen::Triplet<double>> tr;
        tr.reserve(n);
        for (int i = 0; i < n; ++i) tr.emplace_back(i, i, c_m * m3[i]);
        Dm.setFromTriplets(tr.begin(), tr.end());
    }
    const SpMat Ks = K.to_sparse();
    SpMat A = Dm + (sub.beta * sc.cV) * Ks;
    if (linear) {
        A = A + sc.ce * Ks;
    } else {
        A = A + sc.ce * Kref.to_sparse();
    }
    A.makeCompressed();
    if (!proto || !proto->same_pattern(A)) {
        proto = std::make_unique<SupernodalLLT>();
        proto->analyze(A);
    }
    auto p = std::make_unique<LowRankOp>(A, cand, proto.get());
    LowRankOp& ref = *p;
    ops[key] = std::move(p);
    t_factor += now_s() - t0;
    n_factor += 1;
    if (prof_) prof_->t_factor += now_s() - t0;
    return ref;
}

void FullStepper::rigid_projection(const Vec& u, RigidP& out) const {
    const int N = n / 3;
    double msum = 0.0, xc[3] = {0.0, 0.0, 0.0};
    for (int j = 0; j < N; ++j) {
        const double m = m3[3 * j];
        msum += m;
        for (int i = 0; i < 3; ++i) xc[i] += m * (X[3 * j + i] + u[3 * j + i]);
    }
    for (int i = 0; i < 3; ++i) xc[i] /= msum;
    out.R6.setZero(n, 6);
    for (int j = 0; j < N; ++j) {
        const double r0 = X[3 * j] + u[3 * j] - xc[0], r1 = X[3 * j + 1] + u[3 * j + 1] - xc[1],
                     r2 = X[3 * j + 2] + u[3 * j + 2] - xc[2];
        for (int i = 0; i < 3; ++i) out.R6(3 * j + i, i) = 1.0;
        // e_k x r
        out.R6(3 * j + 1, 3) = -r2, out.R6(3 * j + 2, 3) = r1;
        out.R6(3 * j + 0, 4) = r2, out.R6(3 * j + 2, 4) = -r0;
        out.R6(3 * j + 0, 5) = -r1, out.R6(3 * j + 1, 5) = r0;
    }
    const Eigen::Matrix<double, Eigen::Dynamic, 6> MR = m3.asDiagonal() * out.R6;
    const Eigen::Matrix<double, 6, 6> A = out.R6.transpose() * MR;
    out.G = A.partialPivLu().solve(MR.transpose());
}

Vec FullStepper::beta_term(const Vec& y, const RigidP* P) const {
    Vec f = Vec::Zero(n);
    if (!P) {
        K.matvec_add(y.data(), f.data(), 1.0);
        return f;
    }
    const Eigen::Matrix<double, 6, 1> Gy = P->G * y;
    const Vec yp = y - P->R6 * Gy;  // P y
    K.matvec_add(yp.data(), f.data(), 1.0);
    const Eigen::Matrix<double, 6, 1> Rf = P->R6.transpose() * f;
    f -= P->G.transpose() * Rf;     // P^T f
    return f;
}

Vec FullStepper::rigid_predictor(const Vec& x0, const Vec& v0, double h) const {
    Vec D0 = h * v0;
    if (D_prev.size() != n || !(h_prev > 0.0)) return D0;
    RigidP Pp;
    rigid_projection(x0 - 0.5 * D_prev, Pp);
    const Eigen::Matrix<double, 6, 1> a = Pp.G * D_prev;
    const int N = n / 3;
    double msum = 0.0, xc[3] = {0.0, 0.0, 0.0};
    for (int j = 0; j < N; ++j) {
        const double m = m3[3 * j];
        msum += m;
        for (int i = 0; i < 3; ++i) xc[i] += m * (X[3 * j + i] + x0[3 * j + i]);
    }
    for (int i = 0; i < 3; ++i) xc[i] /= msum;
    const double s = h / h_prev;
    const double nr = std::sqrt(a[3] * a[3] + a[4] * a[4] + a[5] * a[5]);
    const double th = 2.0 * std::atan(0.5 * nr) * s;
    const double ct = std::cos(th), st = std::sin(th);
    double k[3] = {0.0, 0.0, 0.0};
    if (nr > 0.0)
        for (int i = 0; i < 3; ++i) k[i] = a[3 + i] / nr;
    const Vec Ra = Pp.R6 * a;
    for (int j = 0; j < N; ++j) {
        const double r0[3] = {X[3 * j] + x0[3 * j] - xc[0], X[3 * j + 1] + x0[3 * j + 1] - xc[1],
                              X[3 * j + 2] + x0[3 * j + 2] - xc[2]};
        double r[3] = {r0[0], r0[1], r0[2]};
        if (nr > 0.0) {  // Rodrigues
            const double kr[3] = {k[1] * r0[2] - k[2] * r0[1], k[2] * r0[0] - k[0] * r0[2], k[0] * r0[1] - k[1] * r0[0]};
            const double kd = r0[0] * k[0] + r0[1] * k[1] + r0[2] * k[2];
            for (int i = 0; i < 3; ++i) r[i] = r0[i] * ct + kr[i] * st + kd * k[i] * (1.0 - ct);
        }
        for (int i = 0; i < 3; ++i) D0[3 * j + i] = D0[3 * j + i] - s * Ra[3 * j + i] + (a[i] * s + r[i] - r0[i]);
    }
    return D0;
}

void FullStepper::refactor(const std::vector<double>& Kt_data) {
    Kref.data = Kt_data;
    ops.clear();
    n_refactor += 1;
}

void FullStepper::contact_tangent(const EvalResult& ev, ContactTangent& kc) const {
    const size_t nf = ev.act.size();
    kc.fdofs.resize(18 * nf);
    kc.Ke = ev.Ke;
    for (size_t f = 0; f < nf; ++f) {
        const int fi = ev.act[f];
        for (int a = 0; a < 6; ++a) {
            const int j = node_ids[surf->tris[6 * fi + a]];
            for (int i = 0; i < 3; ++i) kc.fdofs[18 * f + 3 * a + i] = 3 * j + i;
        }
    }
    // summed entries (col, row) -> value; S = columns with a nonzero entry
    struct E {
        int c, r;
        double v;
    };
    std::vector<E> ent;
    ent.reserve(324 * nf);
    for (size_t f = 0; f < nf; ++f)
        for (int a = 0; a < 18; ++a)
            for (int b = 0; b < 18; ++b)
                ent.push_back({kc.fdofs[18 * f + b], kc.fdofs[18 * f + a], kc.Ke[324 * f + 18 * a + b]});
    std::stable_sort(ent.begin(), ent.end(), [](const E& x, const E& y) { return x.c < y.c || (x.c == y.c && x.r < y.r); });
    std::vector<E> sum;
    for (const E& e : ent) {
        if (!sum.empty() && sum.back().c == e.c && sum.back().r == e.r)
            sum.back().v += e.v;
        else
            sum.push_back(e);
    }
    kc.S.clear();
    kc.mptr.clear();
    for (const E& e : sum)
        if (e.v != 0.0 && (kc.S.empty() || kc.S.back() != e.c)) kc.S.push_back(e.c);
    const int s = static_cast<int>(kc.S.size());
    kc.M.setZero(s, s);
    if (s == 0) return;
    auto find = [&](int d) {
        auto it = std::lower_bound(kc.S.begin(), kc.S.end(), d);
        return (it != kc.S.end() && *it == d) ? static_cast<int>(it - kc.S.begin()) : -1;
    };
    for (const E& e : sum) {
        if (e.v == 0.0) continue;
        const int ci = find(e.c), ri = find(e.r);
        if (ci >= 0 && ri >= 0) kc.M(ri, ci) = e.v;
    }
    kc.set_sparse_from_dense();
}

void FullStepper::residual(const Vec& D, const Vec& x0, const Vec& v0, const Substep& sub, double t,
                           ContactState& cs, Vec& R, bool tangent, std::vector<double>& Kt, ContactTangent& kc,
                           double& scale) const {
    const Scheme& sc = sub.sch;
    const double h = sc.h, ce = sc.ce;
    double t0 = now_s();
    Vec abar, vbar;
    const Vec zero = Vec::Zero(n);
    sc.kinematics(D, v0, sub.a0 ? *sub.a0 : zero, abar, vbar, nullptr, nullptr);
    const Vec xe = x0 + ce * D;
    Vec fint;
    if (!linear) {
        fint.resize(n);
        if (tangent) Kt.resize(assembler->indices.size());
        assembler->assemble(xe.data(), tangent, fint.data(), tangent ? Kt.data() : nullptr);
        if (prof_) {
            const double t1 = now_s();
            prof_->t_internal += t1 - t0;
            t0 = t1;
        }
    }
    const int nl = surf->nl;
    std::vector<double> ul(3 * nl);
    for (int j = 0; j < nl; ++j)
        for (int i = 0; i < 3; ++i) ul[3 * j + i] = xe[3 * node_ids[j] + i];
    surf->evaluate(ul.data(), ce * t, ce * h, tangent, cs.faces, cs.hist, cs.use_sel, cs.sel, ev_);
    Vec fc = Vec::Zero(n);
    for (int j = 0; j < nl; ++j)
        for (int i = 0; i < 3; ++i) fc[3 * node_ids[j] + i] = ev_.fl[3 * j + i];
    if (tangent) contact_tangent(ev_, kc);
    if (prof_) {
        const double t1 = now_s();
        prof_->t_contact += t1 - t0;
        prof_->n_residual += 1;
    }
    const Vec Kv = beta_term(vbar, linear ? nullptr : &rigidP_);  // nonlinear: the projection of the substep
    const double bh = sub.beta;
    R.resize(n);
    if (linear) {
        Vec Kx = Vec::Zero(n);
        K.matvec_add(xe.data(), Kx.data(), 1.0);
        for (int i = 0; i < n; ++i)
            R[i] = m3[i] * abar[i] + alpha * m3[i] * vbar[i] + bh * Kv[i] + Kx[i] - fc[i] - fg[i];
        if (fdrag_.size()) R -= fdrag_;
        scale = std::max(fc.norm(), fg.norm());
    } else {
        for (int i = 0; i < n; ++i)
            R[i] = m3[i] * abar[i] + alpha * m3[i] * vbar[i] + bh * Kv[i] + fint[i] - fc[i] - fg[i];
        if (fdrag_.size()) R -= fdrag_;
        scale = std::max({fint.norm(), fc.norm(), fg.norm()});
    }
}

namespace {

// LAPACK dlartg (3.10+): c, s, r with [c s; -s c] [f; g] = [r; 0], r carrying the sign of f
void lartg(double f, double g, double& c, double& s, double& r) {
    if (g == 0.0) {
        c = 1.0;
        s = 0.0;
        r = f;
    } else if (f == 0.0) {
        c = 0.0;
        s = g > 0.0 ? 1.0 : -1.0;
        r = std::abs(g);
    } else {
        const double safmin = std::numeric_limits<double>::min();
        const double safmax = 1.0 / safmin;
        const double rtmin = std::sqrt(safmin), rtmax = std::sqrt(safmax / 2.0);
        const double f1 = std::abs(f), g1 = std::abs(g);
        if (f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax) {
            const double d = std::sqrt(f * f + g * g);
            c = f1 / d;
            r = std::copysign(d, f);
            s = g / r;
        } else {
            const double u = std::min(safmax, std::max(safmin, std::max(f1, g1)));
            const double fs = f / u, gs = g / u;
            const double d = std::sqrt(fs * fs + gs * gs);
            c = std::abs(fs) / d;
            r = std::copysign(d, f);
            s = gs / r;
            r *= u;
        }
    }
}

}  // namespace

Vec FullStepper::solve_nonlinear(const Substep& sub, const Vec& R, const std::vector<double>& Kt,
                                 const ContactTangent& kc, int& gmres) {
    const double ts = now_s();
    const Scheme& sc = sub.sch;
    const double c_m = sc.cI + alpha * sc.cV, cb = sub.beta * sc.cV, ce = sc.ce;
    // J x = c_m M x + cb P^T K0 P x + ce (K_t x - K_c x) (P frozen for the substep)
    auto J = [&](const Vec& x) {
        Vec y = cb * beta_term(x, &rigidP_);
        Vec Ktx(n);
#pragma omp parallel for schedule(static) num_threads(num_threads()) if (num_threads() > 1)
        for (int r = 0; r < n; ++r) {
            double s = 0.0;
            for (int64_t p = assembler->indptr[r]; p < assembler->indptr[r + 1]; ++p) s += Kt[p] * x[assembler->indices[p]];
            Ktx[r] = s;
        }
        for (int i = 0; i < n; ++i) y[i] += c_m * m3[i] * x[i] + ce * Ktx[i];
        kc.matvec_add(x.data(), y.data(), -ce);
        return y;
    };
    const ContactTangent kcs = kc.scaled(ce);  // the contact part of the preconditioner: ce Kc
    LowRankOp* o = &op(sub);
    LowRankOp::Prepared prep;
    {
        const double tp = now_s();
        o->prepare(kcs, prep);
        if (prof_) prof_->t_project += now_s() - tp;
    }
    auto P = [&](const Vec& b) { return o->solve(b, prep); };
    int count = 0;
    auto run_gmres = [&]() -> Vec {

    // scipy.sparse.linalg.gmres(J, b, M=P, rtol, atol=0, restart=40, maxiter=1), left preconditioned
    const Vec b = -R;
    const double bnrm2 = b.norm();
    Vec x = Vec::Zero(n);
    count = 0;
    if (bnrm2 != 0.0) {
        const double atol = gmres_rtol * bnrm2;
        const int restart = std::min(gmres_max_iter, n);
        const double eps = std::numeric_limits<double>::epsilon();
        Vec Mb = P(b);
        const double Mb_nrm2 = Mb.norm();
        const double ptol = Mb_nrm2 * std::min(1.0, atol / bnrm2);
        std::vector<Vec> v(restart + 1);
        RowMat H = RowMat::Zero(restart, restart + 1);
        std::vector<double> gc(restart, 0.0), gs(restart, 0.0);
        if (!(b.norm() < atol)) {
            v[0] = Mb;
            double tmp = v[0].norm();
            v[0] *= (1.0 / tmp);
            Vec S = Vec::Zero(restart + 1);
            S[0] = tmp;
            bool breakdown = false;
            int col = 0;
            for (col = 0; col < restart; ++col) {
                Vec w = P(J(v[col]));
                const double h0 = w.norm();
                for (int k = 0; k <= col; ++k) {
                    tmp = v[k].dot(w);
                    H(col, k) = tmp;
                    w -= tmp * v[k];
                }
                const double h1 = w.norm();
                H(col, col + 1) = h1;
                v[col + 1] = w;
                if (h1 <= eps * h0) {
                    H(col, col + 1) = 0.0;
                    breakdown = true;
                } else {
                    v[col + 1] *= (1.0 / h1);
                }
                for (int k = 0; k < col; ++k) {
                    const double c = gc[k], s = gs[k];
                    const double n0 = H(col, k), n1 = H(col, k + 1);
                    H(col, k) = c * n0 + s * n1;
                    H(col, k + 1) = -s * n0 + c * n1;
                }
                double c, s, mag;
                lartg(H(col, col), H(col, col + 1), c, s, mag);
                gc[col] = c;
                gs[col] = s;
                H(col, col) = mag;
                H(col, col + 1) = 0.0;
                tmp = -s * S[col];
                S[col] = c * S[col];
                S[col + 1] = tmp;
                const double presid = std::abs(tmp);
                count += 1;
                if (presid <= ptol || breakdown) break;
            }
            if (col == restart) col = restart - 1;
            if (H(col, col) == 0.0) S[col] = 0.0;
            Vec y = S.head(col + 1);
            for (int k = col; k > 0; --k) {
                if (y[k] != 0.0) {
                    y[k] /= H(k, k);
                    const double t = y[k];
                    for (int i = 0; i < k; ++i) y[i] -= t * H(k, i);
                }
            }
            if (y[0] != 0.0) y[0] /= H(0, 0);
            for (int k = 0; k <= col; ++k) x += y[k] * v[k];
        }
    }
    gmres += count;
    return x;
    };
    Vec x = run_gmres();
    // inexact Newton: accept a step that reduces the linearised residual well (true residual checked)
    const double lin = (J(x) + R).norm() / std::max(R.norm(), 1e-300);
    if (prof_) prof_->t_solve += now_s() - ts;
    if (lin <= gmres_accept && count <= gmres_refactor_iter) return x;
    refactor(Kt);
    if (prof_) prof_->refactor += 1;
    const double t2 = now_s();
    o = &op(sub);
    {
        const double tp = now_s();
        prep = LowRankOp::Prepared();
        o->prepare(kcs, prep);
        if (prof_) prof_->t_project += now_s() - tp;
    }
    // the factorised operator lacks the rigid projection of beta K0: GMRES once more on the exact J
    Vec out = run_gmres();
    if (prof_) prof_->t_solve += now_s() - t2;
    return out;
}

bool FullStepper::newton(const Vec& x0, const Vec& v0, const Substep& sub, double t, Vec& D, ContactState& cs,
                         const StepOptions& o, double deadline, int& nit, double& res, StepResult& out) {
    Vec R, Rt, dD, Dt;
    std::vector<double> Kt, Ktt;
    ContactTangent kc, kct;
    double scale, st;
    try {
        residual(D, x0, v0, sub, t, cs, R, false, Kt, kc, scale);
    } catch (const InvertedElement&) {  // the predictor inverts an element: start from the last state
        D.setZero();
        residual(D, x0, v0, sub, t, cs, R, false, Kt, kc, scale);
    }
    res = R.norm();
    bool have_T = false;
    auto tol_of = [&](double s) { return std::max(o.atol, o.rtol * std::max(s, 1e-300)); };
    double rt = 0.0;
    for (int it = 1; it <= o.max_iter; ++it) {
        if (res <= tol_of(scale)) {
            nit = it - 1;
            return true;
        }
        if (now_s() > deadline) {
            nit = it - 1;
            return false;
        }
        if (!have_T) {
            residual(D, x0, v0, sub, t, cs, R, true, Kt, kc, scale);
            have_T = true;
        }
        try {
            if (linear) {
                const double ts = now_s();
                LowRankOp& op_h = op(sub);
                LowRankOp::Prepared prep;
                const ContactTangent kcs = kc.scaled(sub.sch.ce);  // the Newton step uses ce Kc
                {
                    const double tp = now_s();
                    op_h.prepare(kcs, prep);
                    if (prof_) prof_->t_project += now_s() - tp;
                }
                dD = op_h.solve(-R, prep);
                if (prof_) prof_->t_solve += now_s() - ts;
            } else {
                dD = solve_nonlinear(sub, R, Kt, kc, out.gmres);
            }
        } catch (const std::runtime_error&) {
            nit = it - 1;
            return false;
        }
        if (o.step_max > 0.0) {  // the contact nodes move at most step_max
            double m = 0.0;
            for (int j = 0; j < surf->nl; ++j) m = std::max(m, dD.segment<3>(3 * node_ids[j]).squaredNorm());
            m = std::sqrt(m);
            if (m > o.step_max) dD *= o.step_max / m;
        }
        double alpha_ls = 1.0;
        for (int k = 0; k < 8; ++k) {
            Dt = D + alpha_ls * dD;
            try {
                residual(Dt, x0, v0, sub, t, cs, Rt, false, Ktt, kct, st);
                rt = Rt.norm();
            } catch (const InvertedElement&) {
                rt = std::numeric_limits<double>::infinity();
                st = scale;
            }
            if (rt <= (1.0 - 1e-4 * alpha_ls) * res || (alpha_ls == 1.0 && rt <= 10.0 * res && it <= 3)) break;
            alpha_ls *= 0.5;
        }
        out.newton += 1;
        if (!std::isfinite(rt)) {
            nit = it;
            return false;
        }
        D = Dt;
        res = rt;
        scale = st;
        if (res <= tol_of(scale)) {
            nit = it;
            return true;
        }
        residual(D, x0, v0, sub, t, cs, R, true, Kt, kc, scale);
    }
    nit = o.max_iter;
    return res <= tol_of(scale);
}

StepResult FullStepper::step(Vec& z, Vec& v, Vec& acc, ImpactState& imp, ContactState& cs, double dt,
                             double h_mesh, const StepOptions& o, SubstepPlan* plan) {
    const double t_start = now_s();
    const double deadline = t_start + o.budget;
    StepResult out;
    prof_ = &out;
    struct Reset {
        StepResult*& p;
        Vec& fd;
        ~Reset() {
            p = nullptr;
            fd.resize(0);
        }
    } reset{prof_, fdrag_};
    const int nl = surf->nl;
    double speed = 0.0;
    std::vector<double> ul(3 * nl);
    for (int j = 0; j < nl; ++j) {
        const int g = 3 * node_ids[j];
        speed = std::max(speed, std::sqrt(v[g] * v[g] + v[g + 1] * v[g + 1] + v[g + 2] * v[g + 2]));
        for (int i = 0; i < 3; ++i) ul[3 * j + i] = z[g + i];
    }
    cs.sel = surf->select(ul.data(), 2.0 * h_mesh + 2.0 * speed * dt, cs.faces);
    cs.use_sel = true;
    out.t_select = now_s() - t_start;
    StepOptions on = o;
    on.step_max = NEWTON_STEP_MAX * h_mesh;
    auto set_gravity = [&]() {  // lumped gravity in the body coordinates, m (x) Q^T g
        double gb[3];
        frame.gravity_body(gb);
        for (int j = 0; j < n; ++j) fg[j] = m3[j] * gb[j % 3];
    };
    if (frame.on) set_gravity();
    // mass-weighted mean velocity sum m v / M (DynamicFEMObject.mean_velocity)
    auto mean_velocity = [&](const Vec& w, double vc[3]) {
        vc[0] = vc[1] = vc[2] = 0.0;
        for (int j = 0; j < n; ++j) vc[j % 3] += m3[j] * w[j];
        for (int i = 0; i < 3; ++i) vc[i] /= dyn.mass;
    };
    double remaining = 1.0, h_frac = 1.0;
    int depth = 0, its = 0, sub = 0, rejects = 0;
    // after a rejected (impact under-resolved) substep the substeps grow by at most 2x per accepted substep until an
    // accepted substep is in the impact (DynamicFEMObject.step: no cycles of reject / short substep)
    bool limited = false;
    const bool frozen = plan != nullptr && plan->frozen;  // substep plan (SubstepPlan, see ReducedStepper::step)
    if (plan) plan->begin();
    mon.clear();
    while (remaining > 1e-12) {
        double lim = std::numeric_limits<double>::infinity();  // the impact / approach cap and the rotation limit
        if (imp.h_cap >= 0.0) lim = imp.h_cap / dt;
        if (frame.on) {  // the body turns at most theta_max in a substep
            const Eigen::Matrix<double, 6, 1> tv = P6f * v;
            const double w = std::sqrt(tv[3] * tv[3] + tv[4] * tv[4] + tv[5] * tv[5]);
            if (w > 0.0) lim = std::min(lim, dyadic_floor(frame.theta_max / w, dt) / dt);
        }
        const double hf = frozen ? plan->next(remaining, lim) : std::min(std::min(h_frac, remaining), lim);
        const bool ga_ss = plan ? plan->integrator(imp.in_impact && dyn.ga) : imp.in_impact && dyn.ga;
        const double tl = hf / remaining;
        const double h = dt * hf;
        const Vec x0 = z, v0 = v, a0 = acc;
        const Substep ss = substep(h, ga_ss, &a0);
        Vec D = h * v0;
        if (!linear) {  // rigid projection of beta K0 frozen for the Newton solve, at the predicted midpoint
            D = rigid_predictor(x0, v0, h);
            rigid_projection(x0 + 0.5 * D, rigidP_);
        }
        fdrag_.resize(0);
        if (drag.on()) {  // explicit drag of the substep, from v0: f_j = m_j F / M
            double vc[3], F[3];
            mean_velocity(v0, vc);
            if (drag.force(vc, F)) {
                fdrag_.resize(n);
                for (int j = 0; j < n; ++j) fdrag_[j] = m3[j] * F[j % 3] / drag.mass;
            }
        }
        int nit = 0;
        double res = 0.0;
        bool ok;
        try {
            ok = newton(x0, v0, ss, tl, D, cs, on, deadline, nit, res, out);
        } catch (const InvertedElement&) {
            out.status = 2;
            out.message = "J <= 0 at a quadrature point";
            out.iterations = its;
            out.substeps = sub;
            out.wall = now_s() - t_start;
            return out;
        }
        its += nit;
        if (ok) {
            Vec abar, vbar, v1, a1;
            ss.sch.kinematics(D, v0, a0, abar, vbar, &v1, &a1);
            double vc[3], vc0[3], h_imp;
            mean_velocity(v1, vc);
            mean_velocity(v0, vc0);
            const bool reject = impact_control(ev_.info, cs.faces, vc, vc0, h, tl, dt, dyn, imp, h_imp);
            if (reject && rejects >= IMPACT_MAX_REJECTS) {  // never accept an under-resolved impact substep
                char buf[200];
                std::snprintf(buf, sizeof buf,
                              "dynamic step: impact not resolved after %d rejected substeps (substep %.3g of the step, "
                              "impact substep %.3g s)", rejects, hf, h_imp);
                out.status = 1;
                out.message = buf;
                out.iterations = its;
                out.substeps = sub;
                out.wall = now_s() - t_start;
                if (plan) out.plan_splits = plan->splits;
                return out;
            }
            if (reject) {  // impact under-resolved: repeat with the impact substep
                limited = true;
                rejects += 1;
                out.impact_cuts += 1;
                if (frozen) plan->split(h_imp / dt);
                else h_frac = h_imp / dt;
                continue;
            }
            if (h_imp >= 0.0) out.impact_substeps += 1, limited = false;
            if (plan) plan->taken(hf, ga_ss);
            const double tc = now_s();
            const Vec x1 = x0 + D;
            D_prev = D;
            h_prev = h;
            for (int j = 0; j < nl; ++j)
                for (int i = 0; i < 3; ++i) ul[3 * j + i] = x1[3 * node_ids[j] + i];
            out.missed += surf->commit(ul.data(), tl, h, cs.faces, cs.hist, cs.use_sel, cs.sel);
            out.t_commit += now_s() - tc;
            v = v1;
            acc = a1;
            z = x1;
            if (frame.on) {  // DynamicFEMObject._rebase (full linear)
                const Eigen::Matrix<double, 6, 1> ta = P6f * z;
                double Ra[9];
                rotation_matrix(ta.data() + 3, Ra);
                rebase_frame(frame, ta.data(), Ra, cs.faces);
                z -= R6f * ta;
                Eigen::Matrix<double, 6, 1> wr[2];  // rigid coordinates of v and acc, turned by Ra^T
                Vec* va[2] = {&v, &acc};
                for (int b = 0; b < 2; ++b) {
                    const Eigen::Matrix<double, 6, 1> r = P6f * (*va[b]);
                    *va[b] -= R6f * r;
                    for (int k = 0; k < 2; ++k)
                        for (int i = 0; i < 3; ++i)
                            wr[b][3 * k + i] = Ra[i] * r[3 * k] + Ra[3 + i] * r[3 * k + 1] + Ra[6 + i] * r[3 * k + 2];
                }
                for (Vec* w : {&z, &v, &acc})
                    for (int j = 0; j < n / 3; ++j) {
                        double* x = w->data() + 3 * j;
                        const double y0 = Ra[0] * x[0] + Ra[3] * x[1] + Ra[6] * x[2];
                        const double y1 = Ra[1] * x[0] + Ra[4] * x[1] + Ra[7] * x[2];
                        const double y2 = Ra[2] * x[0] + Ra[5] * x[1] + Ra[8] * x[2];
                        x[0] = y0, x[1] = y1, x[2] = y2;
                    }
                for (int b = 0; b < 2; ++b) *va[b] += R6f * wr[b];
                set_gravity();
            }
            remaining -= hf;
            sub += 1;
            if (mon.on) mon.add(1.0 - remaining, h, ss.sch.ga, mon.dmax_full(z), ev_.info);
            h_frac = (depth || limited) ? std::min(remaining, 2.0 * hf) : remaining;
            depth = std::max(0, depth - 1);
        } else {
            depth += 1;
            if (now_s() > deadline || depth > o.max_depth) {
                char buf[160];
                std::snprintf(buf, sizeof buf, "dynamic step: no convergence (substep %.3g of the step, |R| = %.2e)", hf,
                              res);
                out.status = 1;
                out.message = buf;
                out.iterations = its;
                out.substeps = sub;
                out.wall = now_s() - t_start;
                if (plan) out.plan_splits = plan->splits;
                return out;
            }
            if (frozen) plan->split(0.5 * hf);
            else h_frac = hf / 2.0;
        }
    }
    out.iterations = its;
    out.substeps = sub;
    out.wall = now_s() - t_start;
    if (plan) out.plan_splits = plan->splits;
    return out;
}

}  // namespace femn
