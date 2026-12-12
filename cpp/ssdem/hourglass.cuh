// Axisymmetric inner surface. Lengths in metres, meridian coordinates (radius,z).
#pragma once
namespace ssdem::hourglass {
constexpr double neck=.0065, waist=.067, height=.136, radius=.033;
SSDEM_HD inline void forces(const Sphere& a,const Material& m,Contact* c,double dt,Vec& f,Vec& tau,double& peak){
    auto apply=[&](int i,Vec n,double gap){
        double ov=a.r-gap;
        if(ov<=0){c[i]={};return;}
        Vec arm=n*(-a.r+.5*ov);
        Material glass=m; glass.mu=.22;
        Vec F=contact_force(glass,c[i],n,ov,a.v+a.w.cross(arm),a.m,dt);
        f=f+F;tau=tau+arm.cross(F);peak=fmax(peak,ov);
    };
    apply(0,{0,0,1},a.x.z); apply(1,{0,0,-1},height-a.x.z);
    const double r=sqrt(a.x.x*a.x.x+a.x.y*a.x.y), z=a.x.z;
    if(r<neck-a.r){c[2]={};return;}
    // Find the nearest point on the meridian segment(s) within contact range.
    const double rs[]={radius,radius,neck,neck,radius,radius};
    const double zs[]={0.,.022,.065,.069,.112,height};
    double best=1e10,dr=0,dz=0,nr=0,nz=0;
    for(int k=0;k<5;k++){
        if(z<zs[k]-a.r||z>zs[k+1]+a.r)continue;
        double u=rs[k+1]-rs[k],v=zs[k+1]-zs[k];
        double t=fmin(1.,fmax(0.,((r-rs[k])*u+(z-zs[k])*v)/(u*u+v*v)));
        double x=r-(rs[k]+t*u),y=z-(zs[k]+t*v),d=x*x+y*y;
        if(d<best){best=d;dr=x;dz=y;nr=-v;nz=u;}
    }
    if(best>=a.r*a.r){c[2]={};return;}
    double dist=sqrt(best);if(dist<1e-14)return;
    double s=(dr*nr+dz*nz>=0)?1.:-1.;
    apply(2,{s*dr*a.x.x/(dist*r),s*dr*a.x.y/(dist*r),s*dz/dist},s*dist);
}
}
