
#include "hardware_distance.hpp"
#include <chrono>
#include <vector>
#include <random>
#include <cstdio>
int main(){
 using namespace edge::hardware;std::mt19937 rng(11);std::vector<float>x(512*128),q(128);
 for(auto&v:x)v=float(int(rng()%200)-100)/100;for(auto&v:q)v=float(int(rng()%200)-100)/100;
 volatile float sink=0;
 for(Backend backend:{Backend::Scalar,Backend::Auto}){
  set_backend(backend);for(int i=0;i<1024;i++)sink=sink+l2(x.data()+(i%512)*128,q.data(),128);
  reset_counters();auto start=std::chrono::steady_clock::now();
  for(int i=0;i<65536;i++)sink=sink+l2(x.data()+(i%512)*128,q.data(),128);
  double ns=std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-start).count()/65536;
  printf("backend=%s ns_per_distance=%.3f neon_calls=%llu\n",backend_name(),ns,(unsigned long long)get_counters().neon);
 }return sink>0?0:1;
}
