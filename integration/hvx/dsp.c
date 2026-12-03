#include "edge_hvx.h"
#include "AEEStdErr.h"
#include <HAP_power.h>
#include <HAP_perf.h>
#include <qurt_hvx.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#define DIM 128

struct Context;
struct Worker {struct Context*c;int id;};
struct Context {float*base;float*soa;int count;int power;
 pthread_t threads[4];struct Worker workers[4];pthread_mutex_t mutex;pthread_cond_t ready,done;
 int epoch,stop,pending,started,error,n,nq;const float*q;float*out;
};

__attribute__((noinline)) static float scalar_l2(const float*x,const float*q){float s=0;for(int d=0;d<DIM;++d){float v=x[d]-q[d];s+=v*v;}return s;}
__attribute__((noinline)) static float hvx_l2(const float*x,const float*q){
 HVX_Vector sum=Q6_V_vzero();
 for(int d=0;d<DIM;d+=32){HVX_Vector xv=*((const HVX_UVector*)(x+d)),qv=*((const HVX_UVector*)(q+d));
  HVX_Vector diff=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(xv,qv));
  sum=Q6_Vqf32_vadd_Vqf32Vqf32(sum,Q6_Vqf32_vmpy_VsfVsf(diff,diff));
 }
 for(int shift=64;shift>=4;shift>>=1)sum=Q6_Vqf32_vadd_Vqf32Vqf32(sum,Q6_V_vror_VR(sum,shift));
 union {HVX_Vector v;float f[32];} value;value.v=Q6_Vsf_equals_Vqf32(sum);return value.f[0];
}

// One HVX lane per candidate. 32 candidates computed concurrently.
// Four independent accumulators hide arithmetic dependency latency.
static void hvx_batch32(const float*x,const float*q,float*out,int count){
 HVX_Vector a=Q6_V_vzero(),b=a,c=a,e=a;
 for(int d=0;d<DIM;d+=4){
  unsigned bits[4];memcpy(bits,q+d,16);
  HVX_Vector t0=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(*(const HVX_Vector*)(x+(d+0)*32),Q6_V_vsplat_R(bits[0])));
  HVX_Vector t1=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(*(const HVX_Vector*)(x+(d+1)*32),Q6_V_vsplat_R(bits[1])));
  HVX_Vector t2=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(*(const HVX_Vector*)(x+(d+2)*32),Q6_V_vsplat_R(bits[2])));
  HVX_Vector t3=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(*(const HVX_Vector*)(x+(d+3)*32),Q6_V_vsplat_R(bits[3])));
  a=Q6_Vqf32_vadd_Vqf32Vqf32(a,Q6_Vqf32_vmpy_VsfVsf(t0,t0));
  b=Q6_Vqf32_vadd_Vqf32Vqf32(b,Q6_Vqf32_vmpy_VsfVsf(t1,t1));
  c=Q6_Vqf32_vadd_Vqf32Vqf32(c,Q6_Vqf32_vmpy_VsfVsf(t2,t2));
  e=Q6_Vqf32_vadd_Vqf32Vqf32(e,Q6_Vqf32_vmpy_VsfVsf(t3,t3));
 }
 HVX_Vector result=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a,b),Q6_Vqf32_vadd_Vqf32Vqf32(c,e)));
 memcpy(out,&result,count*4);
}

static void*worker_main(void*arg){
 struct Worker*w=arg;struct Context*c=w->c;int epoch=0;
 pthread_mutex_lock(&c->mutex);
 for(;;){
  while(!c->stop&&c->epoch==epoch)pthread_cond_wait(&c->ready,&c->mutex);
  if(c->stop)break;epoch=c->epoch;
  pthread_mutex_unlock(&c->mutex);
  int err=qurt_hvx_lock(QURT_HVX_MODE_128B);
  if(!err){
   int blocks=(c->n+31)/32,begin=blocks*w->id/4,end=blocks*(w->id+1)/4;
   for(int block=begin;block<end;block++)for(int j=0;j<c->nq;j++){
    int i=block*32;hvx_batch32(c->soa+(size_t)block*32*DIM,c->q+j*DIM,c->out+j*c->n+i,c->n-i<32?c->n-i:32);
   }
   qurt_hvx_unlock();
  }
  pthread_mutex_lock(&c->mutex);if(err)c->error=err;
  if(--c->pending==0)pthread_cond_signal(&c->done);
 }
 pthread_mutex_unlock(&c->mutex);return 0;
}
static int pool_start(struct Context*c){
 pthread_mutex_init(&c->mutex,0);pthread_cond_init(&c->ready,0);pthread_cond_init(&c->done,0);
 for(int i=0;i<4;i++){c->workers[i].c=c;c->workers[i].id=i;
  int err=pthread_create(&c->threads[i],0,worker_main,&c->workers[i]);if(err)return err;c->started++;
 }return 0;
}
static void pool_stop(struct Context*c){
 pthread_mutex_lock(&c->mutex);c->stop=1;pthread_cond_broadcast(&c->ready);pthread_mutex_unlock(&c->mutex);
 for(int i=0;i<c->started;i++)pthread_join(c->threads[i],0);
 pthread_cond_destroy(&c->ready);pthread_cond_destroy(&c->done);pthread_mutex_destroy(&c->mutex);
}
static int pool_run(struct Context*c,const float*q,int nq,int n,float*out){
 pthread_mutex_lock(&c->mutex);c->q=q;c->nq=nq;c->n=n;c->out=out;c->pending=4;c->error=0;c->epoch++;
 pthread_cond_broadcast(&c->ready);while(c->pending)pthread_cond_wait(&c->done,&c->mutex);
 int err=c->error;pthread_mutex_unlock(&c->mutex);return err;
}
int edge_hvx_open(const char*uri,remote_handle64*handle){
 (void)uri;struct Context*c=calloc(1,sizeof(*c));if(!c)return AEE_ENOMEMORY;
 HAP_power_request_t req;memset(&req,0,sizeof(req));req.type=HAP_power_set_HVX;req.hvx.power_up=TRUE;
 int err=HAP_power_set(c,&req);if(err){free(c);return err;}c->power=1;
 // Session-scoped performance vote, no changes to global phone governor settings.
 memset(&req,0,sizeof(req));req.type=HAP_power_set_DCVS_v3;req.dcvs_v3.dcvs_enable=TRUE;req.dcvs_v3.dcvs_option=HAP_DCVS_V2_PERFORMANCE_MODE;
 req.dcvs_v3.set_latency=TRUE;req.dcvs_v3.latency=100;req.dcvs_v3.set_core_params=TRUE;
 req.dcvs_v3.core_params.min_corner=HAP_DCVS_VCORNER_NOM;req.dcvs_v3.core_params.max_corner=HAP_DCVS_VCORNER_TURBO;req.dcvs_v3.core_params.target_corner=HAP_DCVS_VCORNER_TURBO;
 req.dcvs_v3.set_bus_params=TRUE;req.dcvs_v3.bus_params.min_corner=HAP_DCVS_VCORNER_NOM;req.dcvs_v3.bus_params.max_corner=HAP_DCVS_VCORNER_TURBO;req.dcvs_v3.bus_params.target_corner=HAP_DCVS_VCORNER_TURBO;
 err=HAP_power_set(c,&req);if(err){memset(&req,0,sizeof(req));req.type=HAP_power_set_HVX;req.hvx.power_up=FALSE;HAP_power_set(c,&req);free(c);return err;}
 err=pool_start(c);if(err){pool_stop(c);memset(&req,0,sizeof(req));req.type=HAP_power_set_HVX;req.hvx.power_up=FALSE;HAP_power_set(c,&req);free(c);return err;}
 *handle=(remote_handle64)(uintptr_t)c;return AEE_SUCCESS;
}
int edge_hvx_close(remote_handle64 h){struct Context*c=(void*)(uintptr_t)h;if(c){pool_stop(c);HAP_power_request_t req;HAP_power_set_dcvs_v3_init(&req);HAP_power_set(c,&req);memset(&req,0,sizeof(req));req.type=HAP_power_set_HVX;req.hvx.power_up=FALSE;HAP_power_set(c,&req);free(c->base);free(c->soa);free(c);}return 0;}
int edge_hvx_probe(remote_handle64 h,int*arch,int*units,int*checksum){if(!h)return AEE_EBADPARM;*arch=__HEXAGON_ARCH__;*units=qurt_hvx_get_units();int s=0;for(int i=0;i<1000;++i)s+=i;*checksum=s;return 0;}
int edge_hvx_load(remote_handle64 h,const float*base,int length,uint64*usec){
 struct Context*c=(void*)(uintptr_t)h;if(!c||length<=0||length%DIM||length>32768*DIM)return AEE_EBADPARM;
 for(int i=0;i<length;++i)if(!isfinite(base[i]))return AEE_EBADPARM;
 uint64 start=HAP_perf_get_time_us();float*copy=memalign(128,(size_t)length*4);if(!copy)return AEE_ENOMEMORY;memcpy(copy,base,(size_t)length*4);
 int count=length/DIM;size_t padded=(count+31)/32*32;
 float*soa=memalign(128,padded*DIM*4);if(!soa){free(copy);return AEE_ENOMEMORY;}
 for(int block=0;block<(count+31)/32;block++)for(int d=0;d<DIM;d++)for(int lane=0;lane<32;lane++){int i=block*32+lane;soa[(size_t)block*32*DIM+d*32+lane]=i<count?base[(size_t)i*DIM+d]:0;}
 free(c->base);free(c->soa);c->base=copy;c->soa=soa;c->count=length/DIM;*usec=HAP_perf_get_time_us()-start;return 0;
}
int edge_hvx_distance(remote_handle64 h,const float*q,int qlen,const int*ids,int n,int mode,int repeats,float*out,int olen,uint64*usec){
 struct Context*c=(void*)(uintptr_t)h;if(!c||!c->base||qlen<=0||qlen%DIM||n<=0||mode<0||mode>3||repeats<1||repeats>1024||(int64)(qlen/DIM)*n!=olen)return AEE_EBADPARM;
 for(int i=0;i<n;++i)if(ids[i]<0||ids[i]>=c->count)return AEE_EBADPARM;
 for(int i=0;i<qlen;++i)if(!isfinite(q[i]))return AEE_EBADPARM;
 if(mode>=2){for(int i=0;i<n;i++)if(ids[i]!=i)return AEE_EBADPARM;}
 int err=0;if(mode&&mode!=3&&(err=qurt_hvx_lock(QURT_HVX_MODE_128B)))return err;
 uint64 start=HAP_perf_get_time_us();
 if(mode==3){for(int rep=0;rep<repeats;rep++){err=pool_run(c,q,qlen/DIM,n,out);if(err)return err;}}
 else if(mode==2){for(int rep=0;rep<repeats;rep++)for(int i=0;i<n;i+=32)for(int j=0;j<qlen/DIM;j++)hvx_batch32(c->soa+(size_t)(i/32)*32*DIM,q+j*DIM,out+j*n+i,n-i<32?n-i:32);}
 else {for(int rep=0;rep<repeats;++rep)for(int j=0;j<qlen/DIM;++j)for(int i=0;i<n;++i)out[j*n+i]=mode?hvx_l2(c->base+(size_t)ids[i]*DIM,q+j*DIM):scalar_l2(c->base+(size_t)ids[i]*DIM,q+j*DIM);}
 *usec=HAP_perf_get_time_us()-start;if(mode&&mode!=3)qurt_hvx_unlock();return 0;
}
int edge_hvx_stream(remote_handle64 h,const float*q,int qlen,const float*x,int length,int mode,float*out,int olen,uint64*usec){
 if(!h||qlen<=0||qlen%DIM||length<=0||length%DIM||mode<0||mode>1||(int64)(qlen/DIM)*(length/DIM)!=olen)return AEE_EBADPARM;
 int err=0;if(mode&&mode!=3&&(err=qurt_hvx_lock(QURT_HVX_MODE_128B)))return err;uint64 start=HAP_perf_get_time_us();int n=length/DIM;
 for(int j=0;j<qlen/DIM;++j)for(int i=0;i<n;++i)out[j*n+i]=mode?hvx_l2(x+(size_t)i*DIM,q+j*DIM):scalar_l2(x+(size_t)i*DIM,q+j*DIM);
 *usec=HAP_perf_get_time_us()-start;if(mode&&mode!=3)qurt_hvx_unlock();return 0;
}
