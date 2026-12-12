// Port of the reduced path of DynamicFEMObject (src/grasp/fem_dynamic.py): _residual_dyn,
// _residual_nonlinear, _reduced_contact_tangent, _newton_dyn and step, with
// ReducedObjectModel.internal (src/nonlinear/rom.py) for the ECSW internal force.
#include "reduced.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <limits>

namespace femn {

ReducedStepper::ReducedStepper(std::shared_ptr<Surface> s, RowMat Mr_, RowMat K_, RowMat Bc_, Vec Bg_, bool linear_,
                               double alpha_, double beta_, std::shared_ptr<Hyperelastic> ecsw_,
                               std::vector<double> Phi_e_, std::vector<double> weights_)
    : nz(static_cast<int>(Mr_.rows())), r(static_cast<int>(Mr_.rows()) - 6), surf(std::move(s)), Mr(std::move(Mr_)),
      K(std::move(K_)), Bc(std::move(Bc_)), Bg(std::move(Bg_)), linear(linear_), alpha(alpha_), beta(beta_),
      ecsw(std::move(ecsw_)), Phi_e(std::move(Phi_e_)), weights(std::move(weights_)) {
    if (Bc.rows() != 3 * surf->nl || Bc.cols() != nz) throw std::invalid_argument("Bc must be (3 n_local, nz)");
    if (K.rows() != nz || K.cols() != nz) throw std::invalid_argument("K must be (nz, nz)");
    if (!linear && !ecsw) throw std::invalid_argument("the nonlinear reduced model needs the ECSW elements");
    init_bounds();
    const char* er = std::getenv("FEM_ECSW_REDUCED");
    if (er && std::string(er) == "0") ecsw_reduced = false;
    if (ecsw && ecsw_reduced) {  // B_q[3i+j][c] = sum_a g_qaj P_e[3a+i][c], columns padded with zeros to rpad
        const int E = ecsw->M, G = ecsw->G;
        rpad = r <= 64 ? 8 * ((r + 7) / 8) : r;
        const int rp = rpad;
        Bq.assign(static_cast<size_t>(E) * G * 9 * rp, 0.0);
        for (int e = 0; e < E; ++e)
            for (int qq = 0; qq < G; ++qq) {
                const double* g = ecsw->g.data() + (static_cast<size_t>(e) * G + qq) * 30;
                double* B = Bq.data() + (static_cast<size_t>(e) * G + qq) * 9 * rp;
                const double* P = Phi_e.data() + static_cast<size_t>(e) * 30 * r;
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j)
                        for (int c = 0; c < r; ++c) {
                            double sacc = 0.0;
                            for (int a = 0; a < 10; ++a) sacc += g[3 * a + j] * P[(3 * a + i) * r + c];
                            B[(3 * i + j) * rp + c] = sacc;
                        }
            }
    }
}

void ReducedStepper::init_bounds() {
    Acol.assign(nz, 0.0);
    for (int j = 0; j < surf->nl; ++j)
        for (int c = 0; c < nz; ++c) {
            const double a = Bc(3 * j, c), b = Bc(3 * j + 1, c), d = Bc(3 * j + 2, c);
            Acol[c] = std::max(Acol[c], std::sqrt(a * a + b * b + d * d));
        }
    Nsum = 0.0;
    for (int q = 0; q < NQ; ++q) {
        double s = 0.0;
        for (int a = 0; a < 6; ++a) s += std::abs(surf->N[6 * q + a]);
        Nsum = std::max(Nsum, s);
    }
    const char* e = std::getenv("FEM_SCREEN");
    if (e && std::string(e) == "0") screen_on = false;
    const char* em = std::getenv("FEM_SCREEN_M");
    if (em) screen_M = std::atof(em);
    const char* ep = std::getenv("FEM_POINT_TANGENT");
    if (ep && std::string(ep) == "0") point_tangent = false;
    if (point_tangent) {
        const int F = surf->F;
        Phq.setZero(3 * NQ * static_cast<Eigen::Index>(F), nz);
        for (int fi = 0; fi < F; ++fi)
            for (int q = 0; q < NQ; ++q)
                for (int a = 0; a < 6; ++a) {
                    const int j = surf->tris[6 * fi + a];
                    const double Nqa = surf->N[6 * q + a];
                    Phq.middleRows(3 * (NQ * fi + q), 3) += Nqa * Bc.middleRows(3 * j, 3);
                }
    }
    const char* ev = std::getenv("FEM_SCREEN_VERIFY");
    screen_verify = ev && std::string(ev) == "1";
    const char* fv = std::getenv("FEM_FINISH_VERIFY");
    finish_verify = fv && std::string(fv) == "1";
}

void ReducedStepper::screen_build(const Vec& xe, double t, double h, const ContactState& cs) const {
    const double t0 = now_s();
    Screen& S = scr_;
    S.on = false;
    const int nsel = cs.use_sel ? static_cast<int>(cs.sel.size()) : surf->F;
    const int32_t* rows = cs.use_sel ? cs.sel.data() : nullptr;
    const int K = static_cast<int>(cs.faces.size());
    const int F = surf->F;
    // margins of every face of the surface (the selected ones for the evaluations, all for the commit); the
    // positions at xe from the step start's products when given (u_z + s B_c v, the reference only)
    const bool hint = uref_hint_.size() == 3 * surf->nl && xref_hint_.size() == xe.size() &&
                      (xref_hint_.array() == xe.array()).all();
    Vec ul;
    if (hint)
        ul.swap(uref_hint_);  // (the hint is used once)
    else
        ul = Bc * xe;
    uref_hint_.resize(0);
    xq_c_.resize(3 * NQ * static_cast<size_t>(F));
    surf->quadrature_points(ul.data(), nullptr, F, xq_c_.data());
    S.n_sel = F;
    S.m.resize(static_cast<size_t>(K) * F);
    for (int k = 0; k < K; ++k) {
        double c[3], R[9];
        interpolate_pose(cs.faces[k], t, c, R);
        surf->margins(xq_c_.data(), nullptr, F, c, R, cs.faces[k], cs.hist[k], h, need_hit_,
                      S.m.data() + static_cast<size_t>(k) * F);
    }
    if (std::getenv("FEM_SCREEN_DEBUG")) {
        for (int k = 0; k < K; ++k) {
            int nsmall = 0;
            double mn = 1e300, mx = -1e300;
            for (int r = 0; r < nsel; ++r) {
                const double v = S.m[static_cast<size_t>(k) * F + (rows ? rows[r] : r)];
                nsmall += v <= screen_M;
                mn = std::min(mn, v);
                mx = std::max(mx, v);
            }
            const Face& f = cs.faces[k];
            std::fprintf(stderr, "screen k %d: rows <= M %d of %d, min %.3e max %.3e  depth %.3e half %.3e %.3e band %.3e finite %d\n",
                         k, nsmall, nsel, mn, mx, f.depth, f.half0, f.half1, f.band, (int)f.finite);
        }
    }
    S.cand.clear();
    S.cand_faces.clear();
    for (int r = 0; r < nsel; ++r) {
        double mr = std::numeric_limits<double>::infinity();
        const int fr = rows ? rows[r] : r;
        for (int k = 0; k < K; ++k) mr = std::min(mr, S.m[static_cast<size_t>(k) * F + fr]);
        if (mr <= screen_M) {
            S.cand.push_back(r);
            S.cand_faces.push_back(rows ? rows[r] : r);
        }
    }
    std::vector<int32_t> map(surf->nl, -1);
    for (int32_t fi : S.cand_faces)
        for (int a = 0; a < 6; ++a) map[surf->tris[6 * fi + a]] = 0;
    S.nodes.clear();
    for (int j = 0; j < surf->nl; ++j)
        if (map[j] == 0) {
            map[j] = static_cast<int32_t>(S.nodes.size());
            S.nodes.push_back(j);
        }
    S.pos.resize(6 * S.cand_faces.size());
    for (size_t r = 0; r < S.cand_faces.size(); ++r)
        for (int a = 0; a < 6; ++a) S.pos[6 * r + a] = map[surf->tris[6 * S.cand_faces[r] + a]];
    const int nn = static_cast<int>(S.nodes.size());
    S.Bn.resize(3 * nn, nz);
    S.dofs.resize(3 * nn);
    for (int p = 0; p < nn; ++p)
        for (int i = 0; i < 3; ++i) {
            S.Bn.row(3 * p + i) = Bc.row(3 * S.nodes[p] + i);
            S.dofs[3 * p + i] = 3 * S.nodes[p] + i;
        }
    S.xe_ref = xe;
    S.t = t;
    S.h = h;
    S.on = true;
    if (prof_) {
        prof_->n_screens += 1;
        prof_->t_screen += now_s() - t0;
    }
}

void ReducedStepper::project_force(const std::vector<int32_t>& dofs, Vec& fc) const {
    fc.setZero(nz);
    Vec acc = Vec::Zero(nz);
    const double* fl = ev_.fl.data();
    int blk = -1;
    bool any = false;
    for (int32_t d : dofs) {
        const double v = fl[d];
        if (v == 0.0) continue;  // a zero entry adds nothing to the fused multiply-add chain
        const int b = d >> 4;
        if (b != blk) {
            if (any) fc += acc;
            acc.setZero();
            blk = b;
            any = true;
        }
        const double* row = Bc.data() + static_cast<size_t>(d) * nz;
        for (int c = 0; c < nz; ++c) acc[c] = std::fma(row[c], v, acc[c]);
    }
    if (any) fc += acc;
}

bool ReducedStepper::commit_skip(const Vec& x1, double t, double h, const ContactState& cs) const {
    const Screen& S = scr_;
    if (!S.on || t != S.t || h != S.h) return false;
    double delta = 0.0;
    for (int c = 0; c < nz; ++c) delta += Acol[c] * std::abs(x1[c] - S.xe_ref[c]);
    delta = Nsum * delta * (1.0 + 1e-9) + 1e-12;
    const int K = static_cast<int>(cs.faces.size());
    skip_delta_ = delta;
    skip_.resize(K);
    for (int k = 0; k < K; ++k) {  // every face of the surface (those outside the selection too)
        skip_[k].resize(surf->F);
        const double* mk = S.m.data() + static_cast<size_t>(k) * S.n_sel;
        for (int r = 0; r < S.n_sel; ++r) skip_[k][r] = mk[r] > delta;
    }
    return true;
}

bool ReducedStepper::screened_eval(const Vec& xe, double t, double h, bool tangent, const ContactState& cs, Vec& fc) const {
    const Screen& S = scr_;
    if (!S.on || t != S.t || h != S.h) return false;
    double delta = 0.0;
    for (int c = 0; c < nz; ++c) delta += Acol[c] * std::abs(xe[c] - S.xe_ref[c]);
    delta = Nsum * delta * (1.0 + 1e-9) + 1e-12;
    if (!(delta <= screen_M)) return false;
    const Vec un = S.Bn * xe;
    const int nc = static_cast<int>(S.cand_faces.size());
    xq_c_.assign(3 * NQ * static_cast<size_t>(nc), 0.0);
    const std::vector<double>& X = surf->X;
    const std::vector<double>& N = surf->N;
    for (int r = 0; r < nc; ++r) {  // Surface::quadrature_points, operation by operation
        const int fi = S.cand_faces[r];
        double* xr = xq_c_.data() + 3 * NQ * r;
        for (int a = 0; a < 6; ++a) {
            const int j = surf->tris[6 * fi + a];
            const int p = S.pos[6 * r + a];
            const double x0 = X[3 * j] + un[3 * p], x1 = X[3 * j + 1] + un[3 * p + 1], x2 = X[3 * j + 2] + un[3 * p + 2];
            for (int q = 0; q < NQ; ++q) {
                const double Nqa = N[6 * q + a];
                xr[3 * q] += Nqa * x0;
                xr[3 * q + 1] += Nqa * x1;
                xr[3 * q + 2] += Nqa * x2;
            }
        }
    }
    const int K = static_cast<int>(cs.faces.size());
    krows_.resize(K);
    long ev_rows = 0;
    for (int k = 0; k < K; ++k) {
        std::vector<int32_t>& L = krows_[k];
        L.clear();
        const double* mk = S.m.data() + static_cast<size_t>(k) * S.n_sel;
        for (int r = 0; r < nc; ++r)
            if (!(mk[S.cand_faces[r]] > delta)) L.push_back(r);
        ev_rows += static_cast<long>(L.size());
    }
    surf->evaluate_rows(xq_c_.data(), S.cand_faces.data(), nc, krows_, t, h, tangent, cs.faces, cs.hist, ev_, ptp());
    project_force(S.dofs, fc);
    if (prof_) {
        prof_->n_screened += 1;
        prof_->cand_rows += nc;
        prof_->eval_rows += ev_rows;
    }
    return true;
}

double ReducedStepper::internal(const double* q, bool tangent, Vec& fr, RowMat* Kr) const {
    using MapPhi = Eigen::Map<const Eigen::Matrix<double, 30, Eigen::Dynamic, Eigen::RowMajor>>;
    const int E = ecsw->M;
    if (ecsw_reduced) {
        const int G = ecsw->G, rp = rpad;
        thread_local std::vector<double> qp, fp, Kp;
        qp.assign(rp, 0.0);
        std::copy(q, q + r, qp.begin());
        fp.assign(rp, 0.0);
        if (tangent) Kp.assign(static_cast<size_t>(rp) * rp, 0.0);
        double W = 0.0;
        for (int e = 0; e < E; ++e) {
            const double we = weights[e];
            const double We = ecsw->element_reduced(e, Bq.data() + static_cast<size_t>(e) * G * 9 * rp, rp, qp.data(),
                                                    tangent, we, fp.data(), tangent ? Kp.data() : nullptr);
            W += we * We;
        }
        fr = Eigen::Map<const Vec>(fp.data(), r);
        if (tangent) {
            Kr->resize(r, r);
            for (int i = 0; i < r; ++i)
                for (int j = 0; j < r; ++j) (*Kr)(i, j) = 0.5 * (Kp[i * rp + j] + Kp[j * rp + i]);
        }
        return W;
    }
    fr.setZero(r);
    if (tangent) Kr->setZero(r, r);
    Eigen::Map<const Vec> qv(q, r);
    Eigen::Matrix<double, 30, 1> ue, fe;
    Eigen::Matrix<double, 30, 30, Eigen::RowMajor> Ke;
    Eigen::Matrix<double, 30, Eigen::Dynamic> KP(30, r);
    double W = 0.0;
    for (int e = 0; e < E; ++e) {
        MapPhi P(Phi_e.data() + static_cast<size_t>(e) * 30 * r, 30, r);
        ue.noalias() = P * qv;
        const double We = ecsw->element(e, ue.data(), tangent, fe.data(), Ke.data());
        const double we = weights[e];
        W += we * We;
        fr.noalias() += P.transpose() * (we * fe);
        if (tangent) {
            KP.noalias() = Ke * P;
            Kr->noalias() += (we * P.transpose()) * KP;
        }
    }
    if (tangent) {
        RowMat S = 0.5 * (*Kr + Kr->transpose());
        *Kr = S;
    }
    return W;
}

void Frame::gravity_body(double gb[3]) const {
    for (int i = 0; i < 3; ++i) gb[i] = Q[i] * g[0] + Q[3 + i] * g[1] + Q[6 + i] * g[2];
}

void rotation_matrix(const double a[3], double R[9]) {
    const double th = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    for (int i = 0; i < 9; ++i) R[i] = (i % 4 == 0) ? 1.0 : 0.0;
    if (th == 0.0) return;
    const double K[9] = {0.0, -a[2], a[1], a[2], 0.0, -a[0], -a[1], a[0], 0.0};
    const double s = std::sin(0.5 * th);
    const double c1 = std::sin(th) / th, c2 = 2.0 * s * s / (th * th);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            double kk = 0.0;
            for (int k = 0; k < 3; ++k) kk += K[3 * i + k] * K[3 * k + j];
            R[3 * i + j] += c1 * K[3 * i + j] + c2 * kk;
        }
}

void rebase_frame(Frame& fr, const double t[3], const double Ra[9], std::vector<Face>& faces) {
    auto move = [&](double* c, double* R) {
        double d[3], cn[3], Rn[9];
        for (int i = 0; i < 3; ++i) d[i] = c[i] - fr.Xc[i] - t[i];
        for (int i = 0; i < 3; ++i) cn[i] = fr.Xc[i] + Ra[i] * d[0] + Ra[3 + i] * d[1] + Ra[6 + i] * d[2];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) Rn[3 * i + j] = Ra[i] * R[j] + Ra[3 + i] * R[3 + j] + Ra[6 + i] * R[6 + j];
        std::copy(cn, cn + 3, c);
        std::copy(Rn, Rn + 9, R);
    };
    for (Face& f : faces) {
        move(f.c0, f.R0);
        move(f.c1, f.R1);
    }
    double Qn[9];
    for (int i = 0; i < 3; ++i) {
        fr.p[i] += fr.Q[3 * i] * t[0] + fr.Q[3 * i + 1] * t[1] + fr.Q[3 * i + 2] * t[2];
        for (int j = 0; j < 3; ++j)
            Qn[3 * i + j] = fr.Q[3 * i] * Ra[j] + fr.Q[3 * i + 1] * Ra[3 + j] + fr.Q[3 * i + 2] * Ra[6 + j];
    }
    std::copy(Qn, Qn + 9, fr.Q);
}

double dyadic_floor(double h, double dt) {
    if (h >= dt) return dt;
    const int k = std::min(IMPACT_MAX_LEVEL, static_cast<int>(std::ceil(std::log2(dt / std::max(h, 1e-300)) - 1e-12)));
    return dt * std::pow(2.0, -k);
}

bool impact_control(const std::vector<FaceInfo>& info, const std::vector<Face>& faces, const double vc[3],
                    const double vc0[3], double h, double t, double dt, const Dynamics& dyn, ImpactState& st,
                    double& h_imp) {
    h_imp = -1.0;
    int n_impact = 0;
    for (const FaceInfo& fi : info) n_impact += fi.n_impact;
    bool impact = n_impact > 0;
    if (!impact) {  // the mean velocity relative to a touched face, or changing fast
        const double dvc[3] = {(vc[0] - vc0[0]) * (dt / h), (vc[1] - vc0[1]) * (dt / h), (vc[2] - vc0[2]) * (dt / h)};
        for (size_t k = 0; k < info.size() && !impact; ++k) {
            if (info[k].n_active <= 0) continue;
            const double* n = info[k].normal;
            double c[3], R[9];
            interpolate_pose(faces[k], t, c, R);
            double rel = 0.0, chg = 0.0;
            for (int i = 0; i < 3; ++i) {
                const double vf = (c[i] - faces[k].c0[i]) / h;
                rel += n[i] * (vc[i] - vf);
                chg += n[i] * dvc[i];
            }
            if (std::abs(rel) > V_IMPACT || std::abs(chg) > V_IMPACT) impact = true;
        }
    }
    double k_n = 0.0, t_hit = std::numeric_limits<double>::infinity();
    for (const FaceInfo& fi : info) {
        k_n += fi.k_n;
        t_hit = std::min(t_hit, fi.t_hit);
    }
    st.in_impact = impact && k_n > 0.0;
    if (st.in_impact) {
        const double pi = 3.141592653589793;
        h_imp = dyadic_floor(pi * std::sqrt(dyn.mass / k_n) / std::max(dyn.impact_substeps, 1), dt);
        st.h_ref = h_imp;
        if (h > h_imp * (1.0 + 1e-9)) return true;
        st.h_cap = h_imp;
        return false;
    }
    if (std::isfinite(t_hit) && st.h_ref >= 0.0) {
        st.h_cap = std::max(st.h_ref, dyadic_floor(t_hit, dt));
    } else {
        st.h_cap = -1.0;
        if (!std::isfinite(t_hit)) st.h_ref = -1.0;
    }
    return false;
}

void ReducedStepper::residual(const Vec& D, const Vec& x0, const Vec& v0, const Substep& sub, double t,
                              ContactState& cs, Vec& R, RowMat* T, double& scale, bool keep) const {
    const bool tangent = T != nullptr || keep;   // the contact tangent (cheap next to its force) is cached
    cache_ok_ = false;
    kq_ok_ = false;
    const Scheme& sc = sub.sch;
    const double h = sc.h, ce = sc.ce;
    double t0 = now_s();
    Vec abar, vbar;
    const Vec zero = Vec::Zero(nz);
    sc.kinematics(D, v0, sub.a0 ? *sub.a0 : zero, abar, vbar, nullptr, nullptr);
    const Vec xe = x0 + ce * D;
    Vec fc;
    if (!screened_eval(xe, ce * t, ce * h, tangent, cs, fc)) {
        const Vec ul = Bc * xe;
        surf->evaluate(ul.data(), ce * t, ce * h, tangent, cs.faces, cs.hist, cs.use_sel, cs.sel, ev_, ptp());
        Eigen::Map<const Vec> fl(ev_.fl.data(), 3 * surf->nl);
        fc = Bc.transpose() * fl;
        if (prof_) prof_->n_full += 1;
    } else if (screen_verify) {  // the full evaluation as well, compared bit for bit
        EvalResult sv = ev_;
        PointTangents spt = pt_;
        const Vec ul = Bc * xe;
        surf->evaluate(ul.data(), ce * t, ce * h, tangent, cs.faces, cs.hist, cs.use_sel, cs.sel, ev_, ptp());
        same_pt_ = spt.p == pt_.p && spt.D == pt_.D;
        Eigen::Map<const Vec> fl(ev_.fl.data(), 3 * surf->nl);
        const Vec fcf = Bc.transpose() * fl;
        bool same = sv.fl == ev_.fl && sv.act == ev_.act && sv.Ke == ev_.Ke && sv.energy == ev_.energy && same_pt_;
        for (int i = 0; i < nz; ++i) same = same && fc[i] == fcf[i];
        for (size_t k = 0; k < sv.info.size(); ++k) {
            const FaceInfo &a = sv.info[k], &b = ev_.info[k];
            same = same && a.n_active == b.n_active && a.n_slip == b.n_slip && a.max_pen == b.max_pen &&
                   a.k_n == b.k_n && a.n_impact == b.n_impact && (!need_hit_ || a.t_hit == b.t_hit);
            for (int i = 0; i < 3; ++i) same = same && a.force[i] == b.force[i];
        }
        if (!same && prof_) prof_->verify_fail += 1;
        if (prof_) prof_->verify_n += 1;
        ev_ = sv;
    }
    if (prof_) {
        const double t1 = now_s();
        prof_->t_contact += t1 - t0;
        prof_->n_residual += 1;
        t0 = t1;
    }
    const double bh = sub.beta;
    if (linear) {
        R = Mr * abar + alpha * (Mr * vbar) + bh * (K * vbar) + K * xe - fc - Bg;
        if (fdrag_.size()) R -= fdrag_;
        scale = std::max(fc.norm(), Bg.norm());
    } else {
        Vec fq;
        // the internal tangent (ECSW) costs more than its force: only when the Newton matrix is asked for here,
        // else later by tangent_cached at the same point
        internal(xe.data() + 6, T != nullptr, fq, T != nullptr ? &Kq_c_ : nullptr);
        kq_ok_ = T != nullptr;
        R = Mr * abar + alpha * (Mr * vbar) + bh * (K * vbar) - fc - Bg;
        if (fdrag_.size()) R -= fdrag_;
        R.tail(r) += fq;
        scale = std::max({fq.norm(), fc.norm(), Bg.norm()});
        if (prof_) {
            const double t1 = now_s();
            prof_->t_internal += t1 - t0;
            t0 = t1;
        }
    }
    xe_c_ = xe;
    cache_ok_ = tangent;
    if (T != nullptr) tangent_cached(sub, *T);
}

void ReducedStepper::tangent_cached(const Substep& sub, RowMat& T) const {
    const Scheme& sc = sub.sch;
    const double ce = sc.ce;
    const double bh = sub.beta;
    double t0 = now_s();
    if (linear) {
        T = (sc.cI + alpha * sc.cV) * Mr + (bh * sc.cV + ce) * K;
    } else {
        if (!kq_ok_) {   // the internal tangent at the cached point (its force is recomputed and discarded)
            Vec fq;
            internal(xe_c_.data() + 6, true, fq, &Kq_c_);
            kq_ok_ = true;
            if (prof_) {
                const double t1 = now_s();
                prof_->t_internal += t1 - t0;
                t0 = t1;
            }
        }
        T = (sc.cI + alpha * sc.cV) * Mr + (bh * sc.cV) * K;
        T.bottomRightCorner(r, r) += ce * Kq_c_;
    }
    if (point_tangent) {  // sum_p Phi_p^T (w D)_p Phi_p, as one product P^T (D P)
        const int n = static_cast<int>(pt_.p.size());
        if (n == 0) {
            if (prof_) prof_->t_project += now_s() - t0;
            return;
        }
        P_.resize(3 * n, nz);
        DP_.resize(3 * n, nz);
        for (int e = 0; e < n; ++e) {
            const auto Pr = Phq.middleRows(3 * static_cast<Eigen::Index>(pt_.p[e]), 3);
            P_.middleRows(3 * e, 3) = Pr;
            Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> De(pt_.D.data() + 9 * static_cast<size_t>(e));
            DP_.middleRows(3 * e, 3).noalias() = De * Pr;
        }
        if (ce == 1.0)
            T.noalias() -= P_.transpose() * DP_;
        else
            T.noalias() -= ce * (P_.transpose() * DP_);
        if (prof_) prof_->t_project += now_s() - t0;
        return;
    }
    // _reduced_contact_tangent: sum_e B_e^T K_e B_e over the active faces, times c_e
    const size_t nfa = ev_.act.size();
    if (nfa == 0) return;
    Eigen::Matrix<double, 18, Eigen::Dynamic> Be(18, nz), KB(18, nz);
    RowMat Kc = RowMat::Zero(nz, nz);
    for (size_t a = 0; a < nfa; ++a) {
        const int fi = ev_.act[a];
        for (int k = 0; k < 6; ++k) {
            const int j = surf->tris[6 * fi + k];
            for (int i = 0; i < 3; ++i) Be.row(3 * k + i) = Bc.row(3 * j + i);
        }
        Eigen::Map<const Eigen::Matrix<double, 18, 18, Eigen::RowMajor>> Ke(ev_.Ke.data() + 324 * a);
        KB.noalias() = Ke * Be;
        Kc.noalias() += Be.transpose() * KB;
    }
    if (ce == 1.0)
        T -= Kc;
    else
        T -= ce * Kc;
    if (prof_) prof_->t_project += now_s() - t0;
}

bool ReducedStepper::newton(const Vec& x0, const Vec& v0, const Substep& sub, double t, Vec& D, ContactState& cs,
                            const StepOptions& o, double deadline, int& nit, double& res, int& n_newton) const {
    Vec R, Rt, dD, Dt;
    RowMat T;
    double scale, st;
    scr_.on = false;  // (kept after the solve for the commit, see step)
    if (screen_on) screen_build(x0 + sub.sch.ce * D, sub.sch.ce * t, sub.sch.ce * sub.sch.h, cs);
    try {
        residual(D, x0, v0, sub, t, cs, R, nullptr, scale, true);
    } catch (const InvertedElement&) {  // the predictor inverts an element: start from the last state
        D.setZero();
        residual(D, x0, v0, sub, t, cs, R, nullptr, scale, true);  // may throw: as the Python reference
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
        if (!have_T) {   // the Newton matrix at D, from the evaluation of the residual at D (same values)
            tangent_cached(sub, T);
            have_T = true;
        }
        const double ts = now_s();
        Eigen::PartialPivLU<RowMat> lu(T);
        // np.linalg.solve raises on an exactly singular matrix
        bool singular = false;
        for (int i = 0; i < nz; ++i) singular = singular || lu.matrixLU()(i, i) == 0.0;
        if (singular) {
            nit = it - 1;
            return false;
        }
        dD = lu.solve(-R);
        if (prof_) prof_->t_solve += now_s() - ts;
        double bnd = 0.0;  // a bound of the largest contact node move (exact: no scaling below it)
        for (int c = 0; c < nz; ++c) bnd += Acol[c] * std::abs(dD[c]);
        if (o.step_max > 0.0 && !(bnd * (1.0 + 1e-9) <= o.step_max)) {  // the contact nodes move at most step_max
            const Vec dl = Bc * dD;
            double m = 0.0;
            for (int j = 0; j < surf->nl; ++j)
                m = std::max(m, dl.segment<3>(3 * j).squaredNorm());
            m = std::sqrt(m);
            if (m > o.step_max) dD *= o.step_max / m;
        }
        double alpha_ls = 1.0;
        for (int k = 0; k < 8; ++k) {  // backtracking on the residual norm (tangent only at the accepted point)
            Dt = D + alpha_ls * dD;
            try {
                residual(Dt, x0, v0, sub, t, cs, Rt, nullptr, st, true);
                rt = Rt.norm();
            } catch (const InvertedElement&) {  // the trial inverts an element: shorter step
                rt = std::numeric_limits<double>::infinity();
                st = scale;
            }
            if (rt <= (1.0 - 1e-4 * alpha_ls) * res || (alpha_ls == 1.0 && rt <= 10.0 * res && it <= 3)) break;
            alpha_ls *= 0.5;
        }
        n_newton += 1;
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
        // R and T at the accepted point: the line search's last evaluation is at D (kept)
        R = Rt;
        tangent_cached(sub, T);
    }
    nit = o.max_iter;
    return res <= tol_of(scale);
}

void ReducedStepper::set_gravity_frame() const {
    double gb[3];
    frame.gravity_body(gb);
    Bg = G3 * Eigen::Map<const Eigen::Vector3d>(gb);
}

void ReducedStepper::rebase(Vec& z, Vec& vr, Vec& ar, std::vector<Face>& faces) const {
    double Ra[9];
    rotation_matrix(z.data() + 3, Ra);
    rebase_frame(frame, z.data(), Ra, faces);
    z.head<6>().setZero();
    for (Vec* w : {&vr, &ar})
        for (int b = 0; b < 2; ++b) {
            double* x = w->data() + 3 * b;
            const double y0 = Ra[0] * x[0] + Ra[3] * x[1] + Ra[6] * x[2];
            const double y1 = Ra[1] * x[0] + Ra[4] * x[1] + Ra[7] * x[2];
            const double y2 = Ra[2] * x[0] + Ra[5] * x[1] + Ra[8] * x[2];
            x[0] = y0, x[1] = y1, x[2] = y2;
        }
    set_gravity_frame();
}

void ReducedStepper::save_history(const ContactState& cs) const {
    Pending& P = pend_;
    const size_t K = cs.hist.size(), np = static_cast<size_t>(NQ) * surf->F;
    P.sv.assign(K, {});
    P.sv_state.assign(K, {});
    for (size_t k = 0; k < K; ++k) {
        const FaceHistory& H = cs.hist[k];
        std::vector<double>& v = P.sv[k];
        v.resize(9 * np);
        std::copy(H.anchor, H.anchor + 3 * np, v.begin());
        std::copy(H.gap0, H.gap0 + np, v.begin() + 3 * np);
        std::copy(H.vimp, H.vimp + np, v.begin() + 4 * np);
        std::copy(H.sprev, H.sprev + 3 * np, v.begin() + 5 * np);
        if (H.state) P.sv_state[k].assign(H.state, H.state + np);
    }
    P.saved = true;
}

void ReducedStepper::start_history(const ContactState& cs, std::vector<FaceHistory>& out) const {
    // the history at the start of the pending step (copied into `out`, the same layout)
    const size_t K = cs.hist.size(), np = static_cast<size_t>(NQ) * surf->F;
    for (size_t k = 0; k < K; ++k) {
        const FaceHistory& H = cs.hist[k];
        FaceHistory& O = out[k];
        if (pend_.saved) {
            const std::vector<double>& v = pend_.sv[k];
            std::copy(v.begin(), v.begin() + 3 * np, O.anchor);
            std::copy(v.begin() + 3 * np, v.begin() + 4 * np, O.gap0);
            std::copy(v.begin() + 4 * np, v.begin() + 5 * np, O.vimp);
            std::copy(v.begin() + 5 * np, v.begin() + 8 * np, O.sprev);
            if (O.state && !pend_.sv_state[k].empty()) std::copy(pend_.sv_state[k].begin(), pend_.sv_state[k].end(), O.state);
        } else {
            std::copy(H.anchor, H.anchor + 3 * np, O.anchor);
            std::copy(H.gap0, H.gap0 + np, O.gap0);
            std::copy(H.vimp, H.vimp + np, O.vimp);
            std::copy(H.sprev, H.sprev + 3 * np, O.sprev);
            if (O.state && H.state) std::copy(H.state, H.state + np, O.state);
        }
    }
}

void ReducedStepper::discard(ContactState& cs) const {
    if (pend_.saved) {  // back to the history of the step start
        std::vector<FaceHistory> h = cs.hist;
        start_history(cs, h);
    }
    pend_.on = false;
    pend_.saved = false;
    scr_.on = false;
}

StepResult ReducedStepper::accept(Vec& z, Vec& vr, Vec& ar, ContactState& cs) const {
    StepResult out;
    if (!pend_.on) throw std::runtime_error("accept: no pending step");
    const double tc = now_s();
    Pending& P = pend_;
    cs.faces = P.faces;
    cs.sel = P.sel;
    cs.use_sel = P.use_sel;
    const Vec ul = Bc * P.x1;
    const bool sk = commit_skip(P.x1, P.tl, P.h, cs);
    out.missed += surf->commit(ul.data(), P.tl, P.h, cs.faces, cs.hist, cs.use_sel, cs.sel, sk ? &skip_ : nullptr);
    scr_.on = false;
    z = P.x1;
    vr = P.v1;
    ar = P.a1;
    if (frame.on) rebase(z, vr, ar, cs.faces);
    finish_mark(sk, z);
    out.t_commit = now_s() - tc;
    P.on = false;
    P.saved = false;
    return out;
}

void ReducedStepper::finish_mark(bool committed_with_skip, const Vec& z) const {
    fin_ok_ = false;
    if (!committed_with_skip) return;
    const Screen& S = scr_;
    const size_t K = skip_.size();
    fin_skip_.resize(K);
    const double lim = skip_delta_ + 1e-9;
    for (size_t k = 0; k < K; ++k) {
        fin_skip_[k].resize(surf->F);
        const double* mk = S.m.data() + k * static_cast<size_t>(S.n_sel);
        for (int r = 0; r < surf->F; ++r) fin_skip_[k][r] = mk[r] > lim;
    }
    fin_z_ = z;
    fin_ok_ = true;
}

double ReducedStepper::finish(const Vec& z, const std::vector<Face>& faces, const std::vector<FaceHistory>& hist,
                              bool use_sel, const std::vector<int32_t>& sel, bool dmax, EvalResult& ev) const {
    const int K = static_cast<int>(faces.size());
    bool screened = false;
    if (fin_ok_ && use_sel && !pend_.on && static_cast<int>(fin_skip_.size()) == K && fin_z_.size() == z.size() &&
        (fin_z_.array() == z.array()).all()) {
        // the rows of the selection that may touch some rigid face, their nodes, the positions of those nodes
        // (rows of B_c times z: the entries of the full product), their quadrature points and the evaluation of
        // the rows each face may touch: the same per-face results as Surface::evaluate on the whole selection
        std::vector<int32_t> cand;
        for (int32_t fi : sel) {
            bool any = false;
            for (int k = 0; k < K && !any; ++k) any = !fin_skip_[k][fi];
            if (any) cand.push_back(fi);
        }
        std::vector<uint8_t> need(surf->nl, 0);
        for (int32_t fi : cand)
            for (int a = 0; a < 6; ++a) need[surf->tris[6 * fi + a]] = 1;
        std::vector<int32_t> nodes;
        for (int j = 0; j < surf->nl; ++j)
            if (need[j]) nodes.push_back(j);
        RowMat Bn(3 * nodes.size(), nz);
        for (size_t p = 0; p < nodes.size(); ++p) Bn.middleRows(3 * p, 3) = Bc.middleRows(3 * nodes[p], 3);
        const Vec un = Bn * z;
        std::vector<double> ul(3 * static_cast<size_t>(surf->nl), 0.0);
        for (size_t p = 0; p < nodes.size(); ++p)
            for (int i = 0; i < 3; ++i) ul[3 * nodes[p] + i] = un[3 * p + i];
        const int nc = static_cast<int>(cand.size());
        std::vector<double> xq(3 * NQ * static_cast<size_t>(nc));
        surf->quadrature_points(ul.data(), cand.data(), nc, xq.data());
        std::vector<std::vector<int32_t>> kr(K);
        for (int k = 0; k < K; ++k)
            for (int r = 0; r < nc; ++r)
                if (!fin_skip_[k][cand[r]]) kr[k].push_back(r);
        surf->evaluate_rows(xq.data(), cand.data(), nc, kr, 0.0, 0.0, false, faces, hist, ev);
        screened = true;
        ++finish_screened;
        if (finish_verify) {
            EvalResult full;
            const Vec uf = Bc * z;
            surf->evaluate(uf.data(), 0.0, 0.0, false, faces, hist, use_sel, sel, full);
            bool same = full.energy == ev.energy && full.info.size() == ev.info.size();
            for (size_t k = 0; same && k < full.info.size(); ++k) {
                const FaceInfo &a = full.info[k], &b = ev.info[k];
                same = a.n_active == b.n_active && a.n_slip == b.n_slip && a.max_pen == b.max_pen;
                for (int i = 0; i < 3; ++i) same = same && a.force[i] == b.force[i] && a.normal[i] == b.normal[i];
            }
            if (!same) ++finish_verify_fail;
            ev = full;
        }
    }
    if (!screened) {
        const Vec ul = Bc * z;
        surf->evaluate(ul.data(), 0.0, 0.0, false, faces, hist, use_sel, sel, ev);
        ++finish_full;
    }
    if (!dmax) return std::numeric_limits<double>::quiet_NaN();
    if (mon.Phi.cols() != nz - 6) throw std::runtime_error("finish: the deformation basis Phi is not set (set_monitor)");
    return mon.dmax_reduced(z);
}

bool ReducedStepper::pad_wrench(int n_pads, double* W, double* M, double* n_active) const {
    if (!pend_.on || !pend_.single) return false;
    const double* Q = pend_.Q;
    for (int k = 0; k < n_pads; ++k) {
        const FaceInfo& fi = ev_.info[k];
        for (int i = 0; i < 3; ++i) {
            W[3 * k + i] = Q[3 * i] * fi.force[0] + Q[3 * i + 1] * fi.force[1] + Q[3 * i + 2] * fi.force[2];
            M[3 * k + i] = Q[3 * i] * fi.moment[0] + Q[3 * i + 1] * fi.moment[1] + Q[3 * i + 2] * fi.moment[2];
        }
    }
    for (size_t k = 0; k < ev_.info.size(); ++k) n_active[k] = ev_.info[k].n_active;
    return true;
}

bool ReducedStepper::interface_tangent(int n_pads, RowMat& S) const {
    if (!pend_.on || !pend_.single || !point_tangent || !cache_ok_) return false;
    const double t0 = now_s();
    RowMat T;
    tangent_cached(pend_.sub, T);
    const int n = static_cast<int>(pt_.p.size());
    // per pad k (body frame): H_k = E^T K_k B_c = sum (w D)_p Phi_p, b_k = B_c^T K_k E = sum Phi_p^T (w D)_p,
    // d_k = E^T K_k E = sum (w D)_p over the points of pad k (sum_a N_pa = 1)
    RowMat Hk = RowMat::Zero(3 * n_pads, nz), rhs = RowMat::Zero(nz, 3 * n_pads), dk = RowMat::Zero(3 * n_pads, 3);
    for (int e = 0; e < n; ++e) {
        const int k = pt_.k[e];
        if (k >= n_pads) continue;
        const auto Pr = Phq.middleRows(3 * static_cast<Eigen::Index>(pt_.p[e]), 3);
        Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> De(pt_.D.data() + 9 * static_cast<size_t>(e));
        Hk.middleRows(3 * k, 3).noalias() += De * Pr;
        rhs.middleCols(3 * k, 3).noalias() += Pr.transpose() * De;
        dk.middleRows(3 * k, 3) += De;
    }
    Eigen::PartialPivLU<RowMat> lu(T);
    const RowMat dD = -lu.solve(rhs);  // dD/d delta_j = -T^-1 B_c^T K_j E
    RowMat Sb(3 * n_pads, 3 * n_pads);
    for (int k = 0; k < n_pads; ++k) {
        Sb.middleRows(3 * k, 3).noalias() = Hk.middleRows(3 * k, 3) * dD;
        Sb.block(3 * k, 3 * k, 3, 3) -= dk.middleRows(3 * k, 3);
    }
    // world: S = Q_b S_b Q_b^T
    Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> Q(pend_.Q);
    S.resize(3 * n_pads, 3 * n_pads);
    for (int a = 0; a < n_pads; ++a)
        for (int b = 0; b < n_pads; ++b) S.block(3 * a, 3 * b, 3, 3) = Q * Sb.block(3 * a, 3 * b, 3, 3) * Q.transpose();
    pend_.t_tangent += now_s() - t0;
    return true;
}

StepResult ReducedStepper::step(Vec& z, Vec& vr, Vec& ar, ImpactState& imp, ContactState& cs, double dt,
                                double h_mesh, const StepOptions& o, bool defer, SubstepPlan* plan) const {
    if (pend_.on) throw std::runtime_error("step: a pending step must be accepted or discarded first");
    fin_ok_ = false;
    pend_.saved = false;
    pend_.t_tangent = 0.0;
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
    // contact evaluated on the faces near the pads and the support only (FaceContact.prepare)
    const Vec vloc = Bc * vr;
    double speed = 0.0;
    for (int j = 0; j < surf->nl; ++j)
        speed = std::max(speed, std::sqrt(vloc[3 * j] * vloc[3 * j] + vloc[3 * j + 1] * vloc[3 * j + 1] +
                                          vloc[3 * j + 2] * vloc[3 * j + 2]));
    Vec ulz = Bc * z;
    cs.sel = surf->select(ulz.data(), 2.0 * h_mesh + 2.0 * speed * dt, cs.faces);
    cs.use_sel = true;
    out.t_select = now_s() - t_start;
    StepOptions on = o;
    on.step_max = NEWTON_STEP_MAX * h_mesh;
    if (frame.on) set_gravity_frame();
    double remaining = 1.0, h_frac = 1.0;
    int depth = 0, its = 0, sub = 0, rejects = 0;
    // after a rejected (impact under-resolved) substep the substeps grow by at most 2x per accepted substep until an
    // accepted substep is in the impact (DynamicFEMObject.step: no cycles of reject / short substep)
    bool limited = false;
    const bool frozen = plan != nullptr && plan->frozen;
    if (plan) plan->begin();
    mon.clear();
    while (remaining > 1e-12) {
        double lim = std::numeric_limits<double>::infinity();  // the impact / approach cap and the rotation limit
        if (imp.h_cap >= 0.0) lim = imp.h_cap / dt;
        if (frame.on) {  // the body turns at most theta_max in a substep
            const double w = std::sqrt(vr[3] * vr[3] + vr[4] * vr[4] + vr[5] * vr[5]);
            if (w > 0.0) lim = std::min(lim, dyadic_floor(frame.theta_max / w, dt) / dt);
        }
        const double hf = frozen ? plan->next(remaining, lim) : std::min(std::min(h_frac, remaining), lim);
        const bool ga_ss = plan ? plan->integrator(imp.in_impact && dyn.ga) : imp.in_impact && dyn.ga;
        const double tl = hf / remaining;
        const double h = dt * hf;
        const Vec x0 = z, v0 = vr, a0 = ar;
        const Substep ss = substep(h, ga_ss, &a0);
        Vec D = h * v0;
        fdrag_.resize(0);
        if (drag.on()) {  // explicit drag of the substep, from v0
            const Eigen::Vector3d vc = Tm * v0;
            double F[3];
            if (drag.force(vc.data(), F)) fdrag_ = Tm.transpose() * Eigen::Map<const Eigen::Vector3d>(F);
        }
        int nit = 0;
        double res = 0.0;
        bool ok;
        need_hit_ = imp.h_ref >= 0.0;
        if (sub == 0 && rejects == 0 && depth == 0 && ulz.size()) {  // the screen reference x0 + c_e h v0 from the
            const double sc = ss.sch.ce * h;                         // select products (u_z + c_e h B_c v0)
            xref_hint_ = x0 + ss.sch.ce * D;
            uref_hint_ = ulz + sc * vloc;
            ulz.resize(0);
        }
        try {
            ok = newton(x0, v0, ss, tl, D, cs, on, deadline, nit, res, out.newton);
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
            const Eigen::Vector3d vc = Tm * v1, vc0 = Tm * v0;
            double h_imp;
            const bool reject = impact_control(ev_.info, cs.faces, vc.data(), vc0.data(), h, tl, dt, dyn, imp, h_imp);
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
                scr_.on = false;
                rejects += 1;
                out.impact_cuts += 1;
                if (frozen) plan->split(h_imp / dt);
                else h_frac = h_imp / dt;
                continue;
            }
            if (h_imp >= 0.0) out.impact_substeps += 1, limited = false;
            if (plan) plan->taken(hf, ga_ss);
            const Vec x1 = x0 + D;
            if (defer && !(remaining - hf > 1e-12)) {  // the last substep: its commit waits for accept()
                Pending& P = pend_;
                P.on = true;
                P.single = sub == 0 && tl == 1.0 && !ss.sch.ga && ss.sch.ce == 1.0;
                P.x1 = x1;
                P.v1 = v1;
                P.a1 = a1;
                P.tl = tl;
                P.h = h;
                P.a0 = a0;
                P.sub = ss;
                P.sub.a0 = &P.a0;
                P.faces = cs.faces;
                P.sel = cs.sel;
                P.use_sel = cs.use_sel;
                std::copy(frame.Q, frame.Q + 9, P.Q);
                remaining -= hf;
                sub += 1;
                if (mon.on) mon.add(1.0 - remaining, h, ss.sch.ga, mon.dmax_reduced(x1), ev_.info);
                break;
            }
            if (defer && !pend_.saved) save_history(cs);  // a commit inside a deferred step: keep the start history
            const double tc = now_s();
            const Vec ul = Bc * x1;
            const bool sk = commit_skip(x1, tl, h, cs);
            out.missed += surf->commit(ul.data(), tl, h, cs.faces, cs.hist, cs.use_sel, cs.sel, sk ? &skip_ : nullptr);
            scr_.on = false;
            out.t_commit += now_s() - tc;
            vr = v1;
            ar = a1;
            z = x1;
            if (frame.on) rebase(z, vr, ar, cs.faces);  // DynamicFEMObject._rebase (reduced)
            finish_mark(sk, z);
            remaining -= hf;
            sub += 1;
            if (mon.on) mon.add(1.0 - remaining, h, ss.sch.ga, mon.dmax_reduced(z), ev_.info);
            h_frac = (depth || limited) ? std::min(remaining, 2.0 * hf) : remaining;
            depth = std::max(0, depth - 1);
        } else {
            scr_.on = false;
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
