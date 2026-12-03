
#include "hypervec_edge.hpp"
#include <index/flat/index_flat.h>
#include <persistence/index_io.h>
#include <iostream>
#include <cmath>
#include <vector>
int main(int argc,char**argv){try{
 if(argc!=2)return 2;
 hypervec::IndexFlatL2 native(128);float x[256]={};x[128]=1;native.Add(2,x);
 hypervec::VectorIOWriter bytes;hypervec::WriteIndex(&native,&bytes);
 hypervec::VectorIOReader input;input.data=bytes.data;
 std::unique_ptr<hypervec::Index> restored(hypervec::ReadIndex(&input));
 float distances[1];hypervec::idx_t ids[1];restored->Search(1,x,1,distances,ids);
 if(ids[0]!=0||distances[0]!=0)throw std::runtime_error("native index roundtrip");
 std::vector<float> queries(32*128), ds(32);std::vector<hypervec::idx_t> labels(32);
 restored->Search(32,queries.data(),1,ds.data(),labels.data());
 for(int i=0;i<32;i++)if(labels[i]!=0||ds[i]!=0)throw std::runtime_error("native batch search");
 edge::Config c;c.algorithm="HNSW";c.count=320;c.width=50;c.graph=std::string(argv[1])+"/HNSW.graph";
 edge::HypervecEdge adapter(c);std::unique_ptr<hypervec::Index> api=std::make_unique<edge::HypervecEdge>(c);
 hypervec::VectorIOWriter own;edge::WriteIndex(&adapter,&own);
 hypervec::VectorIOReader own_in;own_in.data=own.data;std::unique_ptr<edge::HypervecEdge> copy(edge::ReadIndex(&own_in));
 if(copy->n_total!=320)throw std::runtime_error("adapter roundtrip");
 bool rejected=false;hypervec::VectorIOReader wrong;wrong.data=own.data;
 try{std::unique_ptr<hypervec::Index> v(hypervec::ReadIndex(&wrong));}catch(...){rejected=true;}
 if(!rejected)throw std::runtime_error("upstream reader unexpectedly accepts EAN1");
 std::cout<<"PASS unmodified native IndexFlatL2 + native IO + external adapter IO coexist; upstream EAN1 rejection expected"<<std::endl;
 return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
