#include "mj.hpp"
#include <Eigen/Sparse>
#include <chrono>
#include <stdexcept>

namespace mjc {
namespace {
using Timer = std::chrono::steady_clock;
double elapsed(Timer::time_point t) {
    return std::chrono::duration<double>(Timer::now() - t).count();
}
Vec3 unit_or(const Vec3& a,const Vec3& fallback) {
    double length=a.norm();
    return length>1e-12 ? Vec3(a/length) : fallback;
}

// Euclidean projection onto {(n,t): n>=0, |t|<=k*n}.
Vec3 project_cone(const Vec3& a,double k) {
    const double t=a.tail<2>().norm();
    if (a[0]>=0 && t<=k*a[0]) return a;
    if (a[0]+k*t<=0) return Vec3::Zero();
    Vec3 p;
    p[0]=(a[0]+k*t)/(1+k*k);
    p.tail<2>()=(k*p[0]/std::max(t,1e-30))*a.tail<2>();
    return p;
}
}

void Engine::configure_pd(const std::vector<double>& basis,double h,double warp,double weft,double shear) {
    if(basis.size()!=tris_.size()*7 || !(h>0 && warp>0 && weft>0 && shear>0))
        throw std::invalid_argument("invalid PD geometry or material");
    if(std::find(free_.begin(),free_.end(),0)!=free_.end())
        throw std::invalid_argument("fold PD expects a freely moving cloth");
    pd.h=h;pd.warp=warp;pd.weft=weft;pd.shear=shear;
    pd.elements.clear();pd.old_impulses.clear();
    std::vector<Eigen::Triplet<double>> entries;
    entries.reserve(n+tris_.size()*9);
    for(int i=0;i<n;i++) entries.emplace_back(i,i,m_[i]);
    for(size_t k=0;k<tris_.size();k++){
        PDState::Element e;
        e.area=basis[7*k];e.du=Eigen::Map<const Vec3>(&basis[7*k+1]);
        e.dv=Eigen::Map<const Vec3>(&basis[7*k+4]);
        pd.elements.push_back(e);
        for(int i=0;i<3;i++)for(int j=0;j<3;j++){
            const double a=e.area*((warp+2*shear)*e.du[i]*e.du[j]+(weft+2*shear)*e.dv[i]*e.dv[j]);
            entries.emplace_back(tris_[k][i],tris_[k][j],h*h*a);
        }
    }
    SpMat metric(n,n);metric.setFromTriplets(entries.begin(),entries.end());
    metric+=h*h*Q_;
    pd.factor.compute(metric);
    if(pd.factor.info()!=Eigen::Success)throw std::runtime_error("PD global metric factor failed");
}

StepInfo Engine::pd_step(double h,const ArmInput* arm){
    if(std::abs(h-pd.h)>1e-13 || pd.elements.size()!=tris_.size())throw std::invalid_argument("configure PD at this timestep first");
    StepInfo info;
    const int na=arm?int(arm->rhs.size()):0;
    const int ncloth=3*n, ndof=ncloth+na;
    MatX pos(n,3),vel(n,3);
    for(int i=0;i<n;i++){pos.row(i)=x[i];vel.row(i)=v[i];}
    VecX old(ndof);old.head(ncloth)=Eigen::Map<VecX>(vel.data(),ncloth);
    Eigen::LDLT<MatX> arm_factor;
    VecX free_arm(na);
    if(na){arm_factor.compute(arm->Mhat);old.tail(na)=arm->qvel;free_arm=arm->qvel+h*arm_factor.solve(arm->rhs);}
    auto start=Timer::now();
    contacts=collide(x);
    info.n_contacts=int(contacts.size());
    info.n_self=std::count_if(contacts.begin(),contacts.end(),[](const Contact& c){return c.geom<0;});
    for(const auto& c:contacts)info.min_dist=std::min(info.min_dist,c.dist);
    info.t_collide=elapsed(start);
    start=Timer::now();
    const auto contact_rows=rows(contacts,arm,h);
    const int nr=int(contact_rows.size()),nc=nr/3;
    if(nr!=3*int(contacts.size()))throw std::invalid_argument("PD expects 3 elliptic friction rows per contact");
    info.n_rows=nr;
    std::vector<Eigen::Triplet<double>> jacobian_entries;
    jacobian_entries.reserve(nr*16);
    VecX scale(nr),cone(nc),target(nr);
    std::vector<PDState::Key> keys(nc);
    std::map<std::array<int,4>,int> occurrences;
    for(int i=0;i<nr;i++){
        const auto& row=contact_rows[i];
        scale[i]=std::sqrt(row.D);
        for(int j=0;j<row.nvtx;j++)for(int axis=0;axis<3;axis++){
            double val=row.dir[axis]*row.c[j]*scale[i];
            if(val!=0)jacobian_entries.emplace_back(i,row.vtx[j]+n*axis,val);
        }
        if(row.arm_body>=0)for(int j=0;j<na;j++){
            double val=row.ja[j]*scale[i];
            if(val!=0)jacobian_entries.emplace_back(i,ncloth+j,val);
        }
        target[i]=h*row.aref*scale[i];
        if(i%3==0){
            if(!row.ell)throw std::invalid_argument("expected elliptic 3D contact");
            cone[i/3]=row.mu;
            const auto& c=contacts[row.cid];
            const std::array<int,4> id={c.geom,c.e0,c.e1,c.vert};
            keys[i/3]={id[0],id[1],id[2],id[3],occurrences[id]++};
        }
    }
    using RowSparse=Eigen::SparseMatrix<double,Eigen::RowMajor>;
    RowSparse J(nr,ndof);J.setFromTriplets(jacobian_entries.begin(),jacobian_entries.end());
    RowSparse JT=J.transpose();
    target+=J*old;
    info.t_rows=elapsed(start);

    // b = M v_n + h f_ext - h Q x_n; scalar Q is the measured reference bending energy.
    MatX constant=-h*(Q_*pos);
    for(int i=0;i<n;i++)constant.row(i)+=m_[i]*(v[i]+h*opt.gravity).transpose();
    if(opt.drag){
        for(const auto& tr:tris_){
            Vec3 normal=(x[tr[1]]-x[tr[0]]).cross(x[tr[2]]-x[tr[0]]);
            const double da=normal.norm();if(da<1e-20)continue;
            normal/=da;
            const double speed=(v[tr[0]]+v[tr[1]]+v[tr[2]]).dot(normal)/3;
            const Vec3 impulse=(-h*opt.rho_air*opt.Cd*da*speed*std::abs(speed)/12)*normal;
            for(int node:tr)constant.row(node)+=impulse.transpose();
        }
    }

    // Triangle material derivatives and the unchanged offsets used in the velocity formulation.
    std::vector<Vec3> u0(tris_.size()),v0(tris_.size());
    for(size_t i=0;i<tris_.size();i++){
        const auto& tr=tris_[i];const auto& e=pd.elements[i];
        u0[i]=e.du[0]*x[tr[0]]+e.du[1]*x[tr[1]]+e.du[2]*x[tr[2]];
        v0[i]=e.dv[0]*x[tr[0]]+e.dv[1]*x[tr[1]]+e.dv[2]*x[tr[2]];
    }
    auto response=[&](const VecX& z){
        VecX f=JT*z;VecX w(ndof);
        Eigen::Map<MatX> values(w.data(),n,3);
        values=pd.factor.solve(Eigen::Map<const MatX>(f.data(),n,3));
        if(na)w.tail(na)=arm_factor.solve(f.tail(na));
        return w;
    };
    auto project=[&](const VecX& trial){
        VecX ret(nr);
        for(int c=0;c<nc;c++)ret.segment<3>(3*c)=project_cone(trial.segment<3>(3*c),cone[c]);
        return ret;
    };
    VecX z=VecX::Zero(nr);
    for(int c=0;c<nc;c++){
        auto it=pd.old_impulses.find(keys[c]);if(it==pd.old_impulses.end())continue;
        const auto& con=contacts[c];
        Vec3 guess=(con.frame*it->second).cwiseQuotient(scale.segment<3>(3*c));
        z.segment<3>(3*c)=project_cone(guess,cone[c]);
    }
    VecX current=old, delta_v=VecX::Zero(ndof);
    double change=0, residual=0;
    int impulse_iters=0;
    double next_lipschitz=pd.lipschitz;
    std::vector<Vec3> local_u(tris_.size()),local_v(tris_.size());
    start=Timer::now();
    info.converged=false;
    std::vector<VecX> fixed_residuals, mapped_history;
    bool checking_extrapolation=false;
    VecX fallback;
    double fallback_change=0;
    auto max_displacement=[&](const VecX& velocity_difference){
        return h*Eigen::Map<const MatX>(velocity_difference.data(),n,3).rowwise().norm().maxCoeff();
    };
    #include "pd_correction.inc"
    for(int outer=0;outer<pd.outer_limit;outer++){
        if(outer==48){
            // Correct the same projection fixed point when its first-order contraction is slow.
            info.converged=corrected_fixed_point();
            break;
        }
        const double inner_goal = pd.impulse_force_tol;
        const int depth_limit = 4;
        const Eigen::Map<const MatX> trial_vel(current.data(),n,3);
        // For two material columns a,b, a.b=0 iff |a+b|=|a-b|. Equalize those lengths
        // while preserving both directions: the closest orthogonal-column projection.
        #pragma omp parallel for num_threads(threads) schedule(static)
        for(int i=0;i<int(tris_.size());i++){
            const auto& tr=tris_[i];const auto& e=pd.elements[i];
            Vec3 u=u0[i],w=v0[i];
            for(int j=0;j<3;j++){
                const Vec3 step=h*trial_vel.row(tr[j]).transpose();
                u+=e.du[j]*step;w+=e.dv[j]*step;
            }
            const Vec3 up=u+w, um=u-w;
            const double radius=.5*(up.norm()+um.norm());
            const Vec3 ps=radius*unit_or(up,Vec3::UnitX());
            const Vec3 ms=radius*unit_or(um,Vec3::UnitY());
            const Vec3 projected_u=.5*(ps+ms),projected_v=.5*(ps-ms);
            local_u[i]=h*e.area*(pd.warp*(unit_or(u,Vec3::UnitX())-u0[i])+2*pd.shear*(projected_u-u0[i]));
            local_v[i]=h*e.area*(pd.weft*(unit_or(w,Vec3::UnitY())-v0[i])+2*pd.shear*(projected_v-v0[i]));
        }
        MatX rhs=constant;
        for(size_t i=0;i<tris_.size();i++){
            const auto& tr=tris_[i];const auto& e=pd.elements[i];
            for(int j=0;j<3;j++)rhs.row(tr[j])+=(e.du[j]*local_u[i]+e.dv[j]*local_v[i]).transpose();
        }
        VecX free_v(ndof);
        Eigen::Map<MatX>(free_v.data(),n,3)=pd.factor.solve(rhs);
        if(na)free_v.tail(na)=free_arm;
        // At a fixed local projection, the regularized dual QP has gradient
        // z + J (v_free + H^-1 J^T z) - target. Its cone slope is scaled by
        // sqrt(R_t/R_n). Projection then enforces |p_t| <= mu p_n in physical units.
        if(nr){
            delta_v=response(z);
            const VecX constant_grad=J*free_v-target;
            VecX g=z+J*delta_v+constant_grad;
            VecX extrapolated=z, extrapolated_g=g;
            double momentum=1.;
            double L=std::max(1.,next_lipschitz*.8);
            for(int inner=0;inner<pd.inner_limit;inner++){
                ++impulse_iters;
                VecX projected=project(extrapolated-extrapolated_g/L);
                VecX induced=response(projected);
                VecX gp=projected+J*induced+constant_grad;
                VecX diff=projected-extrapolated;
                const double d2=diff.squaredNorm();
                const double curvature=diff.dot(gp-extrapolated_g);
                if(curvature>L*d2*(1.+1e-9)+1e-25){
                    L=std::max(1.15*curvature/std::max(d2,1e-40),1.4*L);
                    continue;
                }
                const VecX fixed=project(projected-gp);
                residual=(scale.array()*(fixed-projected).array()).abs().maxCoeff()/h;
                const double next=.5*(1.+std::sqrt(1.+4.*momentum*momentum));
                const double weight=(momentum-1.)/next;
                extrapolated=projected+weight*(projected-z);
                extrapolated_g=gp+weight*(gp-g);
                momentum=next;z=std::move(projected);g=std::move(gp);delta_v=std::move(induced);
                if(residual<=inner_goal)break;
            }
            // Recheck the actual accepted impulse even if all backtracking trials were rejected.
            const VecX fixed=project(z-g);
            residual=(scale.array()*(fixed-z).array()).abs().maxCoeff()/h;
            info.cost=.5*z.dot(g+constant_grad);
            next_lipschitz=L;
        }
        VecX next=free_v+delta_v;
        const VecX fixed_residual=next-current;
        change=max_displacement(fixed_residual);
        info.newton=outer+1;
        if(!next.allFinite() || !std::isfinite(residual))throw std::runtime_error("nonfinite PD iterate");
        if(change<=pd.position_tol && residual<=pd.impulse_force_tol){
            current=std::move(next);
            info.converged=true;
            break;
        }
        if(checking_extrapolation && change>1.1*fallback_change){
            current=std::move(fallback);
            fixed_residuals.clear();
            mapped_history.clear();
            checking_extrapolation=false;
            continue;
        }
        checking_extrapolation=false;
        fixed_residuals.push_back(fixed_residual);
        mapped_history.push_back(next);
        if(int(fixed_residuals.size())>depth_limit+1){
            fixed_residuals.erase(fixed_residuals.begin());
            mapped_history.erase(mapped_history.begin());
        }
        const int depth=int(fixed_residuals.size())-1;
        current=next;
        if(depth<1)continue;
        // Anderson Type II on the material local/global fixed point. The coefficients
        // depend on cloth velocities, the sole inputs to the local material projections.
        MatX differences(ncloth,depth);
        for(int j=0;j<depth;j++)
            differences.col(j)=fixed_residuals[j+1].head(ncloth)-fixed_residuals[j].head(ncloth);
        MatX gram=differences.transpose()*differences;
        gram.diagonal().array()+=std::max(1e-24,1e-8*gram.diagonal().maxCoeff());
        VecX alpha=gram.ldlt().solve(differences.transpose()*fixed_residual.head(ncloth));
        if(!alpha.allFinite())continue;
        VecX correction=VecX::Zero(ndof);
        for(int j=0;j<depth;j++)
            correction-=alpha[j]*(mapped_history[j+1]-mapped_history[j]);
        const double correction_size=max_displacement(correction);
        if(!std::isfinite(correction_size) || correction_size<1e-14)continue;
        current=next+std::min(1.,8.*change/correction_size)*correction;
        fallback=std::move(next);
        fallback_change=change;
        checking_extrapolation=true;
    }
    info.t_solve=elapsed(start);
    info.gradient=change/h;
    pd.last_position_change=change;pd.last_force_residual=residual;pd.last_contact_iterations=impulse_iters;
    if(!info.converged){
        throw std::runtime_error("PD iteration cap: position fixed-point residual " +
            std::to_string(change*1e6)+" micrometers, contact projected residual "+
            std::to_string(residual)+" N in "+std::to_string(impulse_iters)+" dual iterations");
    }
    pd.lipschitz=next_lipschitz;
    pd.old_impulses.clear();
    info.gforce.assign(geoms_.size(),Vec3::Zero());info.gmoment.assign(geoms_.size(),Vec3::Zero());
    for(int c=0;c<nc;c++){
        const auto& con=contacts[c];
        const Vec3 p=scale.segment<3>(3*c).cwiseProduct(z.segment<3>(3*c));
        const Vec3 world=con.frame.transpose()*p;
        pd.old_impulses[keys[c]]=world;
        if(p[0]>0)info.n_active++;
        if(con.geom>=0){
            const Vec3 force=-world/h;
            info.gforce[con.geom]+=force;info.gmoment[con.geom]+=(con.pos-geoms_[con.geom].pos).cross(force);
        }
    }
    // Both convergence tests passed before any impulse history or state is committed.
    if(na)info.a_arm=(current.tail(na)-old.tail(na))/h;
    if(info.converged){
        Eigen::Map<const MatX> next(current.data(),n,3);
        for(int i=0;i<n;i++){v[i]=next.row(i);x[i]+=h*v[i];}
        t+=h;qacc_warm.resize(ndof);
        for(int i=0;i<n;i++)qacc_warm.segment<3>(3*i)=(v[i]-vel.row(i).transpose())/h;
        if(na)qacc_warm.tail(na)=info.a_arm;
    }
    return info;
}
}  // namespace mjc
