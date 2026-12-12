    force=VecX::Zero(R.size());
    w=VecX::Zero(R.size());
    cones.clear();
    double cost=0;
    for(int r:groups) {
        const PenaltyPoint& p=penalty_points[R[r].cid];
        if(jar[r]<0.) {
            force[r]=-R[r].D*jar[r];
            w[r]=R[r].D;
            cost+=0.5*R[r].D*jar[r]*jar[r];
        }
        const double d=R[r+1].D;
        const Eigen::Vector2d trial=-d*jar.segment<2>(r+1);
        const double magnitude=trial.norm();
        if(magnitude<=p.limit) {
            force.segment<2>(r+1)=trial;
            w.segment<2>(r+1).setConstant(d);
            cost+=0.5*d*jar.segment<2>(r+1).squaredNorm();
        } else if(p.limit>0.) {
            const Eigen::Vector2d unit=trial/magnitude;
            force.segment<2>(r+1)=p.limit*unit;
            Mat3 hessian=Mat3::Zero();
            hessian.bottomRightCorner<2,2>()=d*(p.limit/magnitude)*(Eigen::Matrix2d::Identity()-unit*unit.transpose());
            cones.push_back({r,hessian});
            cost+=(p.limit*magnitude-0.5*p.limit*p.limit)/d;
        }
    }
    return cost;
