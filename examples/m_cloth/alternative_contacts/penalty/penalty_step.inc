// The contact geometry and the elastic FEM tangent are linearized at the
// beginning of the physical step. Inner iterations solve backward Euler for
// unilateral linear springs and elastic-perfectly-plastic tangential springs.
void Engine::prepare_penalty_points() {
    const double reference_area = 0.0175 * 0.0176;
    const double modulus_per_depth = 30. / (reference_area * 0.0001);
    // Local contact quadrature shares each triangle's area over all of its
    // contact points with this obstacle. For self-contact, share both sides.
    std::map<std::pair<int,int>,int> multiplicity;
    for(const Contact& c: contacts) {
        if(c.e1 >= 0) ++multiplicity[{c.geom,c.e1}];
        if(c.e0 >= 0) ++multiplicity[{c.geom,c.e0}];
    }
    penalty_points.resize(contacts.size());
    for(size_t i=0;i<contacts.size();++i) {
        const Contact& c=contacts[i];
        auto& p=penalty_points[i];
        p.id = {c.geom,c.e0,c.e1,c.vert >= 0 ? c.vert : c.feature};
        if(c.geom >= 0) p.frame=geoms_[c.geom].R;
        else {
            const auto& tri=tris_[c.e1];
            Vec3 e=(x[tri[1]]-x[tri[0]]).normalized();
            Vec3 z=e.cross(x[tri[2]]-x[tri[0]]).normalized();
            p.frame.col(0)=e;p.frame.col(1)=z.cross(e);p.frame.col(2)=z;
        }
        const auto area=[&](int e){return rest_area[e]/multiplicity.at({c.geom,e});};
        double w;
        if(c.vert>=0) w=vertex_area[c.vert];
        else if(c.e0<0) w=area(c.e1);
        else w=std::min(area(c.e0),area(c.e1));
        p.kn=modulus_per_depth*w;
        p.kt=0.5*p.kn;  // tangential yield at 0.1 mm at the pad's reference pressure and mu=0.5
        const auto old=penalty_history.find(p.id);
        if(old==penalty_history.end()) {
            p.extension.setZero();
            p.limit=c.friction*p.kn*std::max(0.,c.incl-c.dist);
        } else {
            p.extension=transport_extension(old->second,p.frame,c.frame.row(0).transpose());
            p.limit=c.friction*old->second.load;
        }
        if(!penalty_limits.empty()) p.limit=penalty_limits.at(i);
    }
}

// Anderson mixing of the fixed-point map G(limit)=mu*Fn(limit).
// Each column is a difference of two successive residuals or images.
// Candidates stay in the nonnegative orthant. If extrapolation is large
// or worsens the actual Coulomb law, restart at the unmixed image.
class PenaltyMixing {
    std::vector<VecX> differences, image_differences;
    VecX previous_residual, previous_image;
    double previous_error=0.;
    bool mixed=false;
public:
    void update(const std::vector<PenaltyPoint>& points,
                std::vector<double>& limits,double error) {
        const Eigen::Index count=static_cast<Eigen::Index>(limits.size());
        Eigen::Map<VecX> destination(limits.data(),count);
        const VecX image=destination;
        VecX residual(count);
        for(Eigen::Index i=0;i<count;++i) residual[i]=image[i]-points[i].limit;
        if(mixed && error>1.5*previous_error) {
            destination=previous_image;
            differences.clear();image_differences.clear();
            previous_residual.resize(0);mixed=false;
            return;
        }
        mixed=false;
        if(previous_residual.size()==count && count>0) {
            if(differences.size()==4) {
                differences.erase(differences.begin());
                image_differences.erase(image_differences.begin());
            }
            differences.push_back(residual-previous_residual);
            image_differences.push_back(image-previous_image);
            const int depth=static_cast<int>(differences.size());
            MatX jac(count,depth);
            for(int j=0;j<depth;++j) jac.col(j)=differences[j];
            auto qr=jac.colPivHouseholderQr();
            qr.setThreshold(1e-8);
            const VecX weights=qr.solve(residual);
            VecX correction=VecX::Zero(count);
            for(int j=0;j<depth;++j) correction+=weights[j]*image_differences[j];
            if(correction.allFinite() && correction.norm()<=6.*residual.norm()) {
                destination=(image-correction).cwiseMax(0.);
                mixed=true;
            }
        }
        previous_image=image;previous_residual=residual;previous_error=error;
    }
};

StepInfo Engine::step(double h, const ArmInput* arm) {
    auto initial_x=x, initial_v=v;
    const VecX initial_warm=qacc_warm;
    const double initial_t=t;
    penalty_limits.clear();
    StepInfo info;
    int factors=0, corrections=0;
    PenaltyMixing mixer;
    for(int outer=0;outer<80;++outer) {
        if(outer) { x=initial_x;v=initial_v;t=initial_t; }
        info=penalty_inner(h,arm);
        factors+=info.n_factor;
        corrections+=info.newton;
        if(std::getenv("RSIM_PENALTY_TRACE"))
            std::fprintf(stderr,"outer %d: inner %d converged %d grad %.9g return %.9g\n",outer,info.newton,int(info.converged),info.gradient,penalty_residual);
        if(!info.converged) break;
        if(penalty_residual<=1e-5) {
            info.n_factor=factors;info.newton=corrections;
            info.force_error=penalty_residual;
            penalty_history.swap(penalty_candidate);
            return info;
        }
        mixer.update(penalty_points,penalty_limits,penalty_residual);
    }
    x=initial_x;v=initial_v;t=initial_t;qacc_warm=initial_warm;
    throw std::runtime_error("penalty BE did not converge at t="+std::to_string(t)+
                             ", Coulomb return residual [N]="+std::to_string(penalty_residual));
}
