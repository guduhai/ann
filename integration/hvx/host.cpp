
#include "edge_hvx.h"
#include "remote.h"
#include "rpcmem.h"
#include <arm_neon.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <string>
#include <sched.h>
using Clock=std::chrono::steady_clock;
double us(Clock::time_point a){return std::chrono::duration<double,std::micro>(Clock::now()-a).count();}
volatile float sink=0;
void check(int r,const char*s){if(r){fprintf(stderr,"FAIL %s rc=%d (0x%x)\n",s,r,r);exit(2);}}
template<class T>T* buf(size_t n){void*p=rpcmem_alloc(25,1,n*sizeof(T));if(!p){fprintf(stderr,"rpcmem failed\n");exit(2);}return (T*)p;}
__attribute__((noinline)) float scalar(const float*x,const float*q){float s=0;for(int d=0;d<128;d++){float z=x[d]-q[d];s+=z*z;}return s;}
__attribute__((noinline)) float neon(const float*x,const float*q){float32x4_t s=vdupq_n_f32(0);for(int d=0;d<128;d+=4){auto z=vsubq_f32(vld1q_f32(x+d),vld1q_f32(q+d));s=vaddq_f32(s,vmulq_f32(z,z));}return vaddvq_f32(s);}
double pct(std::vector<double> v,double p){std::sort(v.begin(),v.end());return v[std::min(v.size()-1,(size_t)std::ceil(p*v.size())-1)];}
int main(){
 setbuf(stdout,nullptr);
 cpu_set_t allowed;CPU_ZERO(&allowed);sched_getaffinity(0,sizeof(allowed),&allowed);int chosen=-1;
 for(int c=0;c<CPU_SETSIZE;c++)if(CPU_ISSET(c,&allowed))chosen=c;
 cpu_set_t one;CPU_ZERO(&one);if(chosen>=0)CPU_SET(chosen,&one);
 printf("# cpu=%d affinity_rc=%d\n",chosen,sched_setaffinity(0,sizeof(one),&one));
 for(unsigned attr: {unsigned(DOMAIN_SUPPORT),unsigned(UNSIGNED_PD_SUPPORT),unsigned(HVX_SUPPORT_128B),unsigned(ARCH_VER)}){remote_dsp_capability cap{3,attr,0};int r=remote_handle_control(DSPRPC_GET_DSP_INFO,&cap,sizeof(cap));printf("# capability attr=%u rc=%d value=%u\n",attr,r,cap.capability);}
 remote_rpc_control_unsigned_module ctrl{3,1};check(remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE,&ctrl,sizeof(ctrl)),"unsigned");
 remote_handle64 h;std::string uri=std::string(edge_hvx_URI)+"&_dom=cdsp";auto t=Clock::now();check(edge_hvx_open(uri.c_str(),&h),"open");printf("# open_us=%.3f\n",us(t));
 int arch,units,cs;check(edge_hvx_probe(h,&arch,&units,&cs),"probe");printf("# arch=%d units=%d checksum=%d\n",arch,units,cs);if(arch!=75||cs!=499500)return 3;
 const int total=8192;float*base=buf<float>(total*128),*q=buf<float>(8*128),*out=buf<float>(8*total),*stream=buf<float>(total*128);int*ids=buf<int>(total);
 std::mt19937 rng(20261201);std::uniform_real_distribution<float>dist(-1,1);for(int i=0;i<total*128;i++)base[i]=dist(rng);for(int i=0;i<8*128;i++)q[i]=dist(rng);
 for(int i=0;i<total;i++)ids[i]=i;/* Dense candidate block for lane-parallel experiment. */memcpy(base+ids[0]*128,q,128*sizeof(float));
 uint64 dspus=0;t=Clock::now();check(edge_hvx_load(h,base,total*128,&dspus),"load");printf("# base_bytes=%d upload_e2e_us=%.3f upload_dsp_us=%llu\n",total*128*4,us(t),(unsigned long long)dspus);
 printf("queries,candidates,backend,median_us,p95_us,dsp_median_us,max_abs_error,max_relative_error,top10_overlap\n");
 bool failed=false;
 for(int nq:{1,8})for(int n:{33,128,8192}){
  std::vector<double>ref(nq*n);for(int j=0;j<nq;j++)for(int i=0;i<n;i++){double s=0;for(int d=0;d<128;d++){double z=(double)base[ids[i]*128+d]-q[j*128+d];s+=z*z;}ref[j*n+i]=s;}
  const char*names[]={"cpu_scalar","cpu_neon","dsp_scalar_resident","hvx_resident","hvx_parallel32","hvx_parallel32_4workers"};
  for(int mode:{1,3,4,5}){
   std::vector<double>times,dt;double ae=0,re=0;int overlap=0;
   for(int rep=-2;rep<7;rep++){
    auto start=Clock::now();
    if(mode<2){for(int j=0;j<nq;j++)for(int i=0;i<n;i++)out[j*n+i]=mode?neon(base+ids[i]*128,q+j*128):scalar(base+ids[i]*128,q+j*128);dspus=0;}
    else if(mode<4)check(edge_hvx_distance(h,q,nq*128,ids,n,mode==3,1,out,nq*n,&dspus),"distance");
    else check(edge_hvx_distance(h,q,nq*128,ids,n,mode==5?3:2,1,out,nq*n,&dspus),"parallel32");
    double elapsed=us(start);sink+=out[rep<0?0:rep%(nq*n)];if(rep>=0){times.push_back(elapsed);dt.push_back(dspus);}
   }
   for(int i=0;i<nq*n;i++){double a=fabs(out[i]-ref[i]),r=a/std::max(1e-12,fabs(ref[i]));ae=std::max(ae,a);re=std::max(re,r);if(!std::isfinite(out[i])||a>1e-4+1e-5*fabs(ref[i]))failed=true;}
   for(int j=0;j<nq;j++){std::vector<int>a(n),b(n);for(int i=0;i<n;i++)a[i]=b[i]=i;std::sort(a.begin(),a.end(),[&](int x,int y){return ref[j*n+x]<ref[j*n+y];});std::sort(b.begin(),b.end(),[&](int x,int y){return out[j*n+x]<out[j*n+y];});for(int i=0;i<std::min(10,n);i++)if(std::find(b.begin(),b.begin()+std::min(10,n),a[i])!=b.begin()+std::min(10,n))overlap++;}
   printf("%d,%d,%s,%.3f,%.3f,%.3f,%.9g,%.9g,%.6f\n",nq,n,names[mode],pct(times,.5),pct(times,.95),pct(dt,.5),ae,re,double(overlap)/(nq*std::min(10,n)));
  }
 }
 int save=ids[0];ids[0]=-1;int invalid=edge_hvx_distance(h,q,128,ids,1,1,1,out,1,&dspus);ids[0]=save;printf("# invalid_id_rc=%d\n",invalid);if(invalid==0)failed=true;
 check(edge_hvx_close(h),"close");rpcmem_free(base);rpcmem_free(q);rpcmem_free(out);rpcmem_free(stream);rpcmem_free(ids);
 printf("# correctness=%s sink=%g\n",failed?"FAIL":"PASS",sink);return failed?4:0;
}
