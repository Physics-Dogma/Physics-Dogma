    // Only the free membrane/bending pattern is factored. Self-contact couplings
    // enter exclusively through J and J^T, including two moving cloth patches.
    if (dirty_) { rebuild_pattern(); ++info.n_analyze; }
    const double t_collided = now();
    info.t_collide = t_collided - t0;
    std::vector<double> base;
    VecX cloth_rhs;
    smooth(h, base, cloth_rhs);
    info.t_smooth = now() - t_collided;
    const double t_rows = now();
    const auto R = rows(contacts, arm, h);
    const int nr = static_cast<int>(R.size());
    const int nd = nc + na;
    info.n_rows = nr;
    std::vector<int> groups;
    VecX target(nr);
    using SparseJacobian = Eigen::SparseMatrix<double, Eigen::RowMajor, int>;
    using Triplet = Eigen::Triplet<double>;
    std::vector<Triplet> entries;
    entries.reserve(12 * nr);
    for (int r = 0; r < nr; ++r) {
        const Row& row = R[r];
        if (row.ell) groups.push_back(r);
        target[r] = row.aref;
        for (int k = 0; k < row.nvtx; ++k)
            for (int j = 0; j < 3; ++j)
                if (row.dir[j] != 0)
                    entries.emplace_back(r, 3 * row.vtx[k] + j, row.c[k] * row.dir[j]);
        if (row.arm_body >= 0)
            for (int j = 0; j < na; ++j)
                if (row.ja[j] != 0) entries.emplace_back(r, nc + j, row.ja[j]);
    }
    SparseJacobian J(nr, nd);
    J.setFromTriplets(entries.begin(), entries.end());
    info.t_rows = now() - t_rows;

    const double t_factor = now();
    std::copy(base.begin(), base.end(), H_.valuePtr());
    llt_.set_threads(threads);
    if (!llt_.factorize(H_)) throw std::runtime_error("impulse: free cloth factorization failed");
    Eigen::LDLT<MatX> arm_factor;
    if (na) {
        arm_factor.compute(arm->Mhat);
        if (arm_factor.info() != Eigen::Success || !arm_factor.isPositive())
            throw std::runtime_error("impulse: free robot factorization failed");
    }
    info.n_factor = 1;    // One large cloth factorization, plus the tiny free robot block.
    info.t_factor = now() - t_factor;
    auto solve_free = [&](const VecX& rhs) {
        VecX sol = rhs;
        llt_.solve_inplace(sol.data(), 1);
        if (na) sol.tail(na) = arm_factor.solve(rhs.tail(na));
        return sol;
    };
    auto multiply_free = [&](const VecX& a) {
        VecX result(nd);
        result.head(nc).noalias() = H_ * a.head(nc);
        if (na) result.tail(na).noalias() = arm->Mhat * a.tail(na);
        return result;
    };
    VecX rhs(nd);
    rhs.head(nc) = cloth_rhs;
    if (na) rhs.tail(na) = arm->rhs;

    // The initial acceleration need not already satisfy momentum balance: the
    // residual in every Newton correction includes A*a - rhs - J^T*f.
    const double t_begin = now();
    const VecX free_acc = solve_free(rhs);
    VecX acceleration = free_acc;
    VecX force, weights, gap;
    std::vector<Cone> cones;
    auto potential = [&](const VecX& a) {
        VecX f, w;
        std::vector<Cone> cone;
        const VecX diff = a - free_acc;
        return 0.5 * diff.dot(multiply_free(diff))
             + constraint_update(R, groups, J * a - target, f, w, cone);
    };
    if (nr && opt.warmstart && qacc_warm.size() == nd && qacc_warm.allFinite()
            && potential(qacc_warm) < potential(free_acc)) {
        acceleration = qacc_warm;
        info.warm_used = 1;
    }

    const double scale = 1.0 / (meaninertia * std::max(1, nd - 3 *
            static_cast<int>(std::count(free_.begin(), free_.end(), 0))));
    const VecX inverse_diagonal = H_.diagonal().cwiseInverse();
    VecX inverse_diag(nd);
    inverse_diag.head(nc) = inverse_diagonal;
    if (na) inverse_diag.tail(na) = arm->Mhat.diagonal().cwiseInverse();
    info.converged = false;
    last_trace_dofs = 0;
    last_krylov_iterations = 0;
    last_decrement = 0;
    last_inner_residual = 0;
    double previous_cost=std::numeric_limits<double>::infinity();
    for (int iteration = 0; iteration <= opt.iterations; ++iteration) {
        gap = J * acceleration - target;
        double contact_energy = constraint_update(R, groups, gap, force, weights, cones);
        VecX smooth_gradient = multiply_free(acceleration) - rhs;
        const VecX gradient = smooth_gradient - J.transpose() * force;
        info.gradient = scale * gradient.norm();
        last_stationarity = gradient.lpNorm<Eigen::Infinity>();
        info.cost = 0.5 * (acceleration - free_acc).dot(smooth_gradient) + contact_energy;
        info.newton = iteration;
#ifdef IMPULSE_TRACE
        // Same accepted-update objective-decrease test as the native Newton solver.
        const double improvement=scale*(previous_cost-info.cost);
        if(iteration && improvement>0 && improvement<opt.tolerance) { info.converged=true; break; }
#endif
        previous_cost=info.cost;
        if (info.gradient < opt.tolerance || !nr) { info.converged = true; break; }
        if (iteration == opt.iterations) break;

        // Let dF/d(gap) = -S^T S for the current cone regime and B=S*J.
        // Solve (I+B*A^-1*B^T) z = B*d_free in active contact coordinates,
        // then d = d_free - A^-1 B^T z. The generalized-impulse increment
        // from this cone linearization is -h B^T z. Separation contributes
        // no row, stick has three and sliding has rank <= 2.
        entries.clear();
        int m = 0;
        for (int r = 0; r < nr; ++r) {
            if (weights[r] <= 0) continue;
            const double s = std::sqrt(weights[r]);
            for (SparseJacobian::InnerIterator p(J, r); p; ++p)
                entries.emplace_back(m, p.col(), s * p.value());
            ++m;
        }
        for (const auto& cone : cones) {
            Eigen::SelfAdjointEigenSolver<Mat3> eig(cone.H);
            const double largest = eig.eigenvalues().maxCoeff();
            for (int k = 0; k < 3; ++k) {
                const double value = eig.eigenvalues()[k];
                if (value <= 1e-14 * largest) continue;
                const Vec3 coeff = std::sqrt(value) * eig.eigenvectors().col(k);
                for (int j = 0; j < 3; ++j) {
                    if (coeff[j] == 0) continue;
                    for (SparseJacobian::InnerIterator p(J, cone.r0 + j); p; ++p)
                        entries.emplace_back(m, p.col(), coeff[j] * p.value());
                }
                ++m;
            }
        }
        SparseJacobian B(m, nd);
        B.setFromTriplets(entries.begin(), entries.end());
        VecX direction = solve_free(-gradient);
        if (m) {
            const VecX contact_rhs = B * direction;
            const double initial_norm = contact_rhs.norm();
            if (initial_norm > 0) {
#ifdef IMPULSE_TRACE
                TracePreconditioner trace(B,H_,na ? &arm->Mhat : nullptr);
                last_trace_dofs = std::max(last_trace_dofs,trace.dofs());
                auto apply_precond = [&](const VecX& r) { return trace.apply(r); };
#else
                VecX precond = VecX::Ones(m);
                for (int i = 0; i < m; ++i)
                    for (SparseJacobian::InnerIterator p(B, i); p; ++p)
                        precond[i] += p.value() * p.value() * inverse_diag[p.col()];
                precond = precond.cwiseInverse();
                auto apply_precond = [&](const VecX& r) -> VecX { return precond.cwiseProduct(r); };
#endif
                VecX z = VecX::Zero(m), residual = contact_rhs;
                VecX search = apply_precond(residual);
                double rho = residual.dot(search);
                int count = 0;
                for (; count < max_krylov_iterations; ) {
                    const VecX response = search + B * solve_free(B.transpose() * search);
                    const double denominator = search.dot(response);
                    if (!(denominator > 0) || !std::isfinite(denominator))
                        throw std::runtime_error("impulse: contact mobility lost positive definiteness");
                    const double alpha = rho / denominator;
                    z += alpha * search;
                    residual -= alpha * response;
                    ++count;
                    if (residual.norm() <= krylov_rtol * initial_norm) break;
                    VecX preconditioned = apply_precond(residual);
                    const double next_rho = residual.dot(preconditioned);
                    search = preconditioned + (next_rho / rho) * search;
                    rho = next_rho;
                }
                last_krylov_iterations += count;
                direction -= solve_free(B.transpose() * z);
                // This residual is recomputed independently of the CG recurrence.
                last_inner_residual = (contact_rhs - z - B * solve_free(B.transpose() * z)).norm()/initial_norm;
            }
        }
        double descent = gradient.dot(direction);
        last_decrement = -0.5 * scale * descent;
        if (descent < 0 && last_decrement < opt.tolerance && last_inner_residual <= 4*krylov_rtol) {
            info.converged = true;
            break;
        }
        // An inexact contact Krylov direction can lose descent near ill-conditioned
        // pinch constraints. Fall back to a free-metric steepest descent direction
        // in that case; all cone forces still enter its objective and gradient.
        if (descent >= 0) {
            direction = solve_free(-gradient);
            descent = gradient.dot(direction);
        }
        if (!(descent < 0) || !direction.allFinite()) break;
        const VecX projected = J * direction;
        const double linear = smooth_gradient.dot(direction);
        const double curvature = direction.dot(multiply_free(direction));
        auto line_derivative = [&](double a, double& second) {
            VecX f,w;
            std::vector<Cone> c;
            constraint_update(R, groups, gap + a * projected, f, w, c);
            second = curvature + w.dot(projected.cwiseProduct(projected));
            for (const auto& cn : c) {
                const Vec3 p = projected.segment<3>(cn.r0);
                second += p.dot(cn.H * p);
            }
            return linear + a * curvature - f.dot(projected);
        };
        double second, step = 1.0;
        if (line_derivative(1.0, second) > 0) {
            double low=0, high=1;
            for (int j=0; j<64; ++j) {
                const double first = line_derivative(step,second);
                if (std::abs(first) <= 1e-10 * std::abs(descent)) break;
                if (first > 0) high = step; else low = step;
                const double candidate = step - first / second;
                step = (candidate > low && candidate < high) ? candidate : (low + high)/2;
                if (high-low < 1e-14) break;
            }
        }
        acceleration += step * direction;
    }
    info.t_solve = now() - t_begin;
    VecX ac = acceleration.head(nc), aa = acceleration.tail(na);
    if (!info.converged) {
        // The library's scene wrapper would commit a rejected interval. Throw
        // before updating x/v/time, so a failed solve has no physical side effects.
        throw std::runtime_error("impulse: outer solve did not converge; scaled gradient="
                + std::to_string(info.gradient) + ", decrement=" + std::to_string(last_decrement)
                + ", Krylov residual=" + std::to_string(last_inner_residual));
    }
    qacc_warm = acceleration;
