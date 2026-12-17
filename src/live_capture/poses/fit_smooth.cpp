#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include <fstream>
#include <iostream>
struct Pixel {
  double x,y;
  template<class T> bool operator()(const T* point,const T* cam,T* r) const {
    T d[3],q[3];
    for(int j=0;j<3;++j)d[j]=point[j]-cam[j];
    ceres::AngleAxisRotatePoint(cam+3,d,q);
    if(q[2]<T(.01)){r[0]=r[1]=T(1000);return true;}
    r[0]=1300.0*(q[0]/q[2]-x); r[1]=1300.0*(q[1]/q[2]-y);
    return true;
  }
};
struct Step {
  double *target;
  template<class T> bool operator()(const T* a,const T* b,T* r) const {
    for(int j=0;j<3;++j) r[j]=(b[j]-a[j]-target[j])*target[3];
    return true;
  }
};
struct Level { double u[3],h,w; template<class T> bool operator()(const T* c,T* r) const { r[0]=(T(u[0])*c[0]+T(u[1])*c[1]+T(u[2])*c[2]-T(h))*w; return true; } };
struct Vert { double u[3],dy,w; template<class T> bool operator()(const T* a,const T* b,T* r) const { r[0]=(T(u[0])*(b[0]-a[0])+T(u[1])*(b[1]-a[1])+T(u[2])*(b[2]-a[2])-T(dy))*w; return true; } };
// change in vertical speed between the steps before and after camera b
struct Smooth { double u[3],d0,d1,w; template<class T> bool operator()(const T* a,const T* b,const T* c,T* r) const {
  T v0=(T(u[0])*(b[0]-a[0])+T(u[1])*(b[1]-a[1])+T(u[2])*(b[2]-a[2]))/T(d0), v1=(T(u[0])*(c[0]-b[0])+T(u[1])*(c[1]-b[1])+T(u[2])*(c[2]-b[2]))/T(d1);
  r[0]=(v1-v0)*w; return true; } };
int main(int argc,char** argv){
  double U[3]={atof(argv[1]),atof(argv[2]),atof(argv[3])};
  std::ifstream f("input.bin",std::ios::binary);
  auto read=[&](){int64_t n;f.read((char*)&n,8);std::vector<double> x(n);f.read((char*)x.data(),8*n);if(!f)throw std::runtime_error("input");return x;};
  auto cameras=read(),points=read(),obs=read(),steps=read();
  std::ifstream prior("motion.bin",std::ios::binary);
  for(auto v:{&cameras,&points})prior.read((char*)v->data(),8*v->size());
  if(!prior)return 2;
  ceres::Problem problem;
  auto order=std::make_shared<ceres::ParameterBlockOrdering>();
  auto robust=new ceres::CauchyLoss(4);
  for(size_t i=0;i<obs.size();i+=4){
    double *p=points.data()+3*int(obs[i]), *c=cameras.data()+6*int(obs[i+1]);
    problem.AddResidualBlock(new ceres::AutoDiffCostFunction<Pixel,2,3,6>(new Pixel{obs[i+2],obs[i+3]}),robust,p,c);
    order->AddElementToGroup(p,0);
  }
  auto soft=new ceres::HuberLoss(12);
  for(size_t i=0;i<steps.size();i+=6){
    bool adjacent=steps[i+1]-steps[i]==1;
    if(steps[i+5]<25)steps[i+5]=adjacent?65:3;
    else steps[i+5]*=adjacent?1.5:2;
    if(adjacent){
      double d=0;
      for(int k=0;k<3;k++)d+=std::pow(cameras[6*int(steps[i+1])+k]-cameras[6*int(steps[i])+k]-steps[i+2+k],2);
      if(d>.16)steps[i+5]=290;
    }
    problem.AddResidualBlock(new ceres::AutoDiffCostFunction<Step,3,6,6>(new Step{steps.data()+i+2}),adjacent?nullptr:soft,cameras.data()+6*int(steps[i]),cameras.data()+6*int(steps[i+1]));
  }
  { std::ifstream st("height_fit_v1.bin",std::ios::binary); for(auto v:{&cameras,&points}) st.read((char*)v->data(),8*v->size()); if(!st) return 4; }
  for(size_t i=0;i<cameras.size();i+=6)order->AddElementToGroup(cameras.data()+i,1);
  {
    std::ifstream h("height.bin",std::ios::binary); int64_t nl,nv; h.read((char*)&nl,8); h.read((char*)&nv,8);
    std::vector<double> L(3*nl),V(4*nv); h.read((char*)L.data(),8*L.size()); h.read((char*)V.data(),8*V.size()); if(!h) return 3;
    auto hl=new ceres::HuberLoss(4); auto vl=new ceres::HuberLoss(5);
    for(int64_t i=0;i<nl;i++) problem.AddResidualBlock(new ceres::AutoDiffCostFunction<Level,1,6>(new Level{{U[0],U[1],U[2]},L[3*i+1],L[3*i+2]}),hl,cameras.data()+6*int(L[3*i]));
    for(int64_t i=0;i<nv;i++) problem.AddResidualBlock(new ceres::AutoDiffCostFunction<Vert,1,6,6>(new Vert{{U[0],U[1],U[2]},V[4*i+2],V[4*i+3]}),vl,cameras.data()+6*int(V[4*i]),cameras.data()+6*int(V[4*i+1]));
    std::cout<<"height terms "<<nl<<" "<<nv<<std::endl;
  }
  {
    std::ifstream tf("times.bin",std::ios::binary); std::vector<double> T_(cameras.size()/6); tf.read((char*)T_.data(),8*T_.size()); if(!tf) return 5;
    const double W=atof(argv[4]);
    for(size_t k=1;k+1<T_.size();k++) problem.AddResidualBlock(new ceres::AutoDiffCostFunction<Smooth,1,6,6,6>(new Smooth{{U[0],U[1],U[2]},T_[k]-T_[k-1],T_[k+1]-T_[k],W}),nullptr,cameras.data()+6*(k-1),cameras.data()+6*k,cameras.data()+6*(k+1));
  }
  problem.SetParameterBlockConstant(cameras.data());
  ceres::Solver::Options o;
  o.linear_solver_type=ceres::SPARSE_SCHUR;o.linear_solver_ordering=order;
  o.num_threads=20;o.max_num_iterations=90;o.minimizer_progress_to_stdout=true;
  o.initial_trust_region_radius=1e7;o.function_tolerance=1e-5;
  ceres::Solver::Summary s;ceres::Solve(o,&problem,&s);
  std::cout<<s.BriefReport()<<std::endl;
  if(!s.IsSolutionUsable())return 1;
  std::ofstream g("smooth_fit.bin",std::ios::binary);
  for(auto v:{&cameras,&points})g.write((char*)v->data(),8*v->size());
}
