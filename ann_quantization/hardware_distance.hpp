
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
namespace edge::hardware {
enum class Backend { Auto, Scalar, Neon };
inline std::atomic<Backend> requested{Backend::Auto};
struct Counters {uint64_t scalar=0,neon=0;};
inline thread_local Counters counters;
inline bool neon_available(){
#if defined(__aarch64__)
 return true; // Advanced SIMD is part of the deployed AArch64 platform baseline.
#else
 return false;
#endif
}
inline void set_backend(Backend b){if(b==Backend::Neon&&!neon_available())throw std::invalid_argument("NEON unavailable on this build");requested.store(b,std::memory_order_relaxed);}
inline const char* backend_name(){return requested.load(std::memory_order_relaxed)!=Backend::Scalar&&neon_available()?"neon":"scalar";}
inline Counters get_counters(){return counters;}
inline void reset_counters(){counters={};}
inline float scalar(const void*pa,const float*b,size_t n,bool dot){
 const auto*a=static_cast<const uint8_t*>(pa);float sum=0;
 for(size_t i=0;i<n;i++){float x;std::memcpy(&x,a+i*4,4);float y=dot?x*b[i]:(x-b[i])*(x-b[i]);sum+=y;}return sum;
}
inline float calculate(const void*pa,const float*b,size_t n,bool dot){
#if defined(__aarch64__)
 if(requested.load(std::memory_order_relaxed)!=Backend::Scalar){
  ++counters.neon;const auto*a=static_cast<const uint8_t*>(pa);
  float32x4_t s0=vdupq_n_f32(0),s1=s0,s2=s0,s3=s0;size_t i=0;
  auto product=[&](size_t j){float32x4_t x;std::memcpy(&x,a+j*4,16);auto y=vld1q_f32(b+j);if(!dot){x=vsubq_f32(x,y);y=x;}return vmulq_f32(x,y);};
  for(;i+16<=n;i+=16){s0=vaddq_f32(s0,product(i));s1=vaddq_f32(s1,product(i+4));s2=vaddq_f32(s2,product(i+8));s3=vaddq_f32(s3,product(i+12));}
  s0=vaddq_f32(vaddq_f32(s0,s1),vaddq_f32(s2,s3));
  for(;i+4<=n;i+=4)s0=vaddq_f32(s0,product(i));
  float sum=vaddvq_f32(s0);for(;i<n;i++){float x;std::memcpy(&x,a+i*4,4);sum+=dot?x*b[i]:(x-b[i])*(x-b[i]);}return sum;
 }
#endif
 ++counters.scalar;return scalar(pa,b,n,dot);
}
inline float l2(const void*a,const float*b,size_t n){return calculate(a,b,n,false);}
inline float dot(const void*a,const float*b,size_t n){return calculate(a,b,n,true);}
}
