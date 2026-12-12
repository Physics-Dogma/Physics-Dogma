// Second-order fixed-point correction for slow local/global iterations.
// Variables, projected material energy and the regularized friction cone are
// those of pd_step. PCG uses only the prefactored scalar PD metric and arm block.
auto inv_metric = [&](const VecX& g){
    VecX value(ndof);
    Eigen::Map<MatX>(value.data(),n,3)=pd.factor.solve(Eigen::Map<const MatX>(g.data(),n,3));
    if(na)value.tail(na)=arm_factor.solve(g.tail(na));
    return value;
};
using Triplet=Eigen::Triplet<double>;
const Mat3 identity=Mat3::Identity();
auto primal=[&](const VecX& vel_all,VecX* grad,SpMat* tangent,VecX* impulse){
    const Eigen::Map<const MatX> V(vel_all.data(),n,3);
    MatX mass_velocity=V;
    for(int j=0;j<n;j++)mass_velocity.row(j)*=m_[j];
    mass_velocity.noalias()+=h*h*(Q_*V);
    double energy=(V.array()*(.5*mass_velocity.array()-constant.array())).sum();
    MatX gc;
    if(grad)gc=mass_velocity-constant;
    std::vector<Triplet> entries;
    if(tangent){
        entries.reserve(85*tris_.size());
        for(int j=0;j<n;j++)for(int d=0;d<3;d++)entries.emplace_back(j+d*n,j+d*n,m_[j]);
        for(int col=0;col<Q_.outerSize();col++)
            for(SpMat::InnerIterator it(Q_,col);it;++it)
                for(int d=0;d<3;d++)entries.emplace_back(it.row()+d*n,it.col()+d*n,h*h*it.value());
    }
    for(size_t i=0;i<tris_.size();i++){
        const auto& tr=tris_[i];const auto& el=pd.elements[i];
        Vec3 u=u0[i],w=v0[i];
        for(int j=0;j<3;j++){Vec3 d=h*V.row(tr[j]).transpose();u+=el.du[j]*d;w+=el.dv[j]*d;}
        const double lu=u.norm(),lw=w.norm(),lp=(u+w).norm(),lm=(u-w).norm();
        const double diff=lp-lm;
        energy+=el.area*(.5*pd.warp*(lu-1)*(lu-1)+.5*pd.weft*(lw-1)*(lw-1)+.25*pd.shear*diff*diff);
        if(!grad)continue;
        const Vec3 nu=unit_or(u,Vec3::UnitX()),nv=unit_or(w,Vec3::UnitY());
        const Vec3 np=unit_or(u+w,Vec3::UnitX()),nm=unit_or(u-w,Vec3::UnitY());
        const Vec3 gu=pd.warp*(lu-1)*nu+.5*pd.shear*diff*(np-nm);
        const Vec3 gv=pd.weft*(lw-1)*nv+.5*pd.shear*diff*(np+nm);
        for(int a=0;a<3;a++)gc.row(tr[a])+=h*el.area*(el.du[a]*gu+el.dv[a]*gv).transpose();
        if(!tangent)continue;
        // Positive part of axial geometric stiffness; Gauss-Newton for shear.
        // The exact gradient above and exact energy line search retain the original energy.
        const Mat3 ku=pd.warp*(nu*nu.transpose()+std::max(0.,1.-1./std::max(lu,1e-12))*(identity-nu*nu.transpose()));
        const Mat3 kv=pd.weft*(nv*nv.transpose()+std::max(0.,1.-1./std::max(lw,1e-12))*(identity-nv*nv.transpose()));
        Vec3 gs[3];
        for(int a=0;a<3;a++)gs[a]=el.du[a]*(np-nm)+el.dv[a]*(np+nm);
        for(int a=0;a<3;a++)for(int b=0;b<3;b++){
            const Mat3 H=h*h*el.area*(el.du[a]*el.du[b]*ku+el.dv[a]*el.dv[b]*kv+.5*pd.shear*gs[a]*gs[b].transpose());
            for(int row=0;row<3;row++)for(int col=0;col<3;col++)
                entries.emplace_back(tr[a]+row*n,tr[b]+col*n,H(row,col));
        }
    }
    if(grad){
        grad->resize(ndof);
        grad->head(ncloth)=Eigen::Map<const VecX>(gc.data(),ncloth);
    }
    if(na){
        const VecX da=vel_all.tail(na)-free_arm;
        const VecX ga=arm->Mhat*da;
        energy+=.5*da.dot(ga);
        if(grad)grad->tail(na)=ga;
        if(tangent)for(int r=0;r<na;r++)for(int c=0;c<na;c++)entries.emplace_back(ncloth+r,ncloth+c,arm->Mhat(r,c));
    }
    const VecX arg=target-J*vel_all;
    const VecX p_imp=project(arg);
    energy+=.5*p_imp.squaredNorm();
    if(grad)*grad-=JT*p_imp;
    if(impulse)*impulse=p_imp;
    if(tangent){
        tangent->resize(ndof,ndof);tangent->setFromTriplets(entries.begin(),entries.end());
        std::vector<Triplet> contact_entries;
        contact_entries.reserve(nc*9);
        for(int c=0;c<nc;c++){
            const int i=3*c;const Vec3 a=arg.segment<3>(i);
            const double k=cone[c],tlen=a.tail<2>().norm();
            Mat3 d=Mat3::Zero();
            if(a[0]>=0 && tlen<=k*a[0])d=identity;
            else if(a[0]+k*tlen>0 && tlen>0){
                const Eigen::Vector2d b=a.tail<2>()/tlen;
                Vec3 dir;dir<<1.,k*b;
                d=dir*dir.transpose()/(1.+k*k);
                d.bottomRightCorner<2,2>()+=k*p_imp[i]/tlen*(Eigen::Matrix2d::Identity()-b*b.transpose());
            }
            for(int r=0;r<3;r++)for(int col=0;col<3;col++)if(d(r,col)!=0)
                contact_entries.emplace_back(i+r,i+col,d(r,col));
        }
        SpMat G(nr,nr);G.setFromTriplets(contact_entries.begin(),contact_entries.end());
        *tangent+=SpMat(JT*(G*J));
        tangent->makeCompressed();
    }
    return energy;
};

auto corrected_fixed_point=[&](){
    for(int iter=0;iter<100;iter++){
        VecX g,p_imp;SpMat H;
        double cost=primal(current,&g,&H,&p_imp);
        VecX lag=inv_metric(g);
        const VecX mapped=current-lag;
        change=max_displacement(lag);
        const VecX at_map=project(target-J*mapped);
        residual=nr ? (scale.array()*(p_imp-at_map).array()).abs().maxCoeff()/h : 0.;
        info.newton++;info.n_hess++;
        if(change<=pd.position_tol && residual<=pd.impulse_force_tol){
            current=mapped;z=p_imp;info.cost=cost;
            return true;
        }
        VecX b=-g, direction=VecX::Zero(ndof), r=b;
        VecX pre=-lag, p=pre;
        double rz=r.dot(pre), initial=rz;
        if(!(rz>0))return false;
        // Inexact Newton search. A PCG iterate from zero is a descent direction.
        // Avoid oversolving far from stationarity.
        for(int j=0;j<320;j++){
            VecX hp=H*p;const double den=p.dot(hp);
            if(!(den>0))break;
            const double alpha=rz/den;direction+=alpha*p;r-=alpha*hp;
            pre=inv_metric(r);
            const double next_rz=r.dot(pre);info.n_update++;
            if(next_rz<1e-4*initial || !(next_rz>0))break;
            p=pre+(next_rz/rz)*p;rz=next_rz;
        }
        double slope=g.dot(direction);
        if(!(slope<0)){
            direction=-lag;slope=-g.dot(lag);
        }
        bool accepted=false;
        for(int ls=0;ls<26;ls++){
            const double step=std::ldexp(1.,-ls);
            const VecX candidate=current+step*direction;
            const double candidate_cost=primal(candidate,nullptr,nullptr,nullptr);
            if(std::isfinite(candidate_cost) && candidate_cost<=cost+1e-4*step*slope+1e-15*std::max(std::abs(cost),1e-16)){
                current=candidate;accepted=true;break;
            }
        }
        if(!accepted)return false;
    }
    return false;
};
