    // Test the return mapping at the solved normal load, not at the lagged
    // capacity used inside this convex inner problem. Commit the spring only
    // when the outer loop accepts the step.
    penalty_residual=0.;
    penalty_limits.assign(contacts.size(),0.);
    penalty_candidate.clear();
    for(int r:groups) {
        int i=R[r].cid;
        const auto& c=contacts[i];
        const auto& p=penalty_points[i];
        const double load=force[r];
        Eigen::Vector2d trial=-R[r+1].D*jar.segment<2>(r+1);
        const double cap=c.friction*load;
        const double magnitude=trial.norm();
        if(magnitude>cap) trial*=cap/magnitude;
        penalty_residual=std::max(penalty_residual,(trial-force.segment<2>(r+1)).norm());
        penalty_limits[i]=cap;
        if(load>0.) {
            Vec3 extension=-(c.frame.bottomRows<2>().transpose()*force.segment<2>(r+1))/p.kt;
            penalty_candidate.emplace(p.id,PenaltyHistory{p.frame,c.frame.row(0).transpose(),extension,load});
        }
    }
