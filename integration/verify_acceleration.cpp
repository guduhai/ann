
#include "hypervec_edge.hpp"
#include "hardware_distance.hpp"
#include <utils/selector/id_selector.h>
#include <fstream>
#include <iostream>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
void require(bool b,const char*msg){if(!b)throw std::runtime_error(msg);}
int main(int argc,char**argv){try{
 require(argc==2,"usage: edge_verify_acceleration fixtures");
 std::string f=argv[1];using namespace edge::hardware;
 float a[137],b[137];std::mt19937 rng(7);for(int i=0;i<137;i++){a[i]=float(int(rng()%2000)-1000)/100;b[i]=float(int(rng()%2000)-1000)/100;}
 // Byte-offset source proves unaligned storage and non-multiple tails are supported.
 unsigned char bytes[137*4+1];std::memcpy(bytes+1,a,sizeof(a));
 for(int n:{1,3,4,17,80,128,137}){set_backend(Backend::Scalar);float ref=l2(bytes+1,b,n);set_backend(Backend::Auto);require(std::abs(l2(bytes+1,b,n)-ref)<1e-4f+std::abs(ref)*1e-5f,"kernel mismatch");}
 if(!neon_available()){bool rejected=false;try{set_backend(Backend::Neon);}catch(const std::invalid_argument&){rejected=true;}require(rejected,"unsupported neon accepted");}
 std::ifstream in(f+"/queries.fvecs",std::ios::binary);std::vector<float>queries;uint32_t dim;
 while(in.read((char*)&dim,4)){require(dim==128,"fixture dimension");size_t pos=queries.size();queries.resize(pos+128);require(bool(in.read((char*)(queries.data()+pos),512)),"fixture read");}require(queries.size()==1024,"eight queries required");
 for(const std::string algo:{"HNSW","NSG","NSSG","VAMANA","CAGRA"})for(const std::string kind:{"exact","pca"}){
  edge::Config c;c.algorithm=algo;c.kind=kind;c.count=320;c.width=50;c.code_size=kind=="pca"?80:0;c.seed=algo=="NSSG"?161803398:1;c.graph=f+"/"+algo+(algo=="HNSW"&&kind!="exact"?".compact":".graph");c.base=f+(algo=="VAMANA"?"/base.fbin":"/base.fvecs");c.codes=c.model=f+"/"+kind;
  set_backend(Backend::Scalar);edge::HypervecEdge scalar(c);
  set_backend(Backend::Auto);edge::HypervecEdge accelerated(c);
  uint64_t calls=0;
  auto compare=[&](int nq,const float*q){std::vector<hypervec::idx_t>si(nq*10),ai(nq*10);std::vector<float>sd(nq*10),ad(nq*10);
   set_backend(Backend::Scalar);scalar.Search(nq,q,10,sd.data(),si.data());
   set_backend(Backend::Auto);reset_counters();accelerated.Search(nq,q,10,ad.data(),ai.data());auto counts=get_counters();calls+=counts.neon;
   require(neon_available()?counts.neon>0:counts.scalar>0,"unified hardware path not called");
   require(si==ai,"scalar/auto search IDs differ");for(size_t i=0;i<sd.size();i++)require(std::abs(sd[i]-ad[i])<=1e-3f+std::abs(sd[i])*3e-5f,"search distance mismatch");
  };
  compare(8,queries.data());
  scalar.Add(1,queries.data());accelerated.Add(1,queries.data());compare(1,queries.data());
  hypervec::IDSelectorRange sel(320,321);scalar.RemoveIds(sel);accelerated.RemoveIds(sel);compare(1,queries.data());
  std::cout<<"PASS "<<algo<<" "<<kind<<" backend="<<backend_name()<<" neon_calls="<<calls<<" SDK_Search+Add+RemoveIds parity\n";
 }
 std::cout<<"ALL HARDWARE INTEGRATION CHECKS PASSED\n";return 0;
 }catch(const std::exception&e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}}
