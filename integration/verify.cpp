#include "hypervec_edge.hpp"
#include <persistence/index_io.h>
#include <persistence/io.h>
#include <utils/selector/id_selector.h>
#include <fstream>
#include <iostream>
#include <thread>
#include <future>
#include <cmath>
#include <limits>
void check(bool b){if(!b)throw std::runtime_error("verification failed");}
template<class F>void rejects(F f){bool caught=false;try{f();}catch(const std::exception&){caught=true;}check(caught);}
int main(int argc,char**argv){try{
 if(argc!=12)throw std::runtime_error("algorithm kind graph base codes model count size queries output snapshot");
 edge::Config c;c.algorithm=argv[1];c.kind=argv[2];c.graph=argv[3];c.base=argv[4];c.codes=argv[5];c.model=argv[6];c.count=std::stoul(argv[7]);c.code_size=std::stoul(argv[8]);c.width=50;c.seed=c.algorithm=="NSSG"?161803398:1;
 std::ifstream in(argv[9],std::ios::binary);std::vector<float>q;uint32_t d;while(in.read((char*)&d,4)){check(d==128);size_t pos=q.size();q.resize(pos+d);check(bool(in.read((char*)(q.data()+pos),d*4)));}size_t n=q.size()/128;check(n>0);
 auto direct=edge::load(c);std::unique_ptr<hypervec::Index> index=std::make_unique<edge::HypervecEdge>(c);
 for(int k:{1,7,10,50}){std::vector<float>dist(n*k);std::vector<hypervec::idx_t>ids(n*k);index->Search(n,q.data(),k,dist.data(),ids.data());for(size_t i=0;i<n;++i){auto expected=direct->search(q.data()+i*128,k);check(expected.size()==size_t(k));for(int j=0;j<k;++j){check(ids[i*k+j]==expected[j].id);check(dist[i*k+j]==expected[j].distance);}}
 if(k==10){std::ofstream o(argv[10],std::ios::binary);o.write((char*)ids.data(),ids.size()*8);o.write((char*)dist.data(),dist.size()*4);}}
 edge::save(*index,argv[11]);rejects([&]{edge::save(*index,argv[11]);});
 std::unique_ptr<hypervec::Index> restored(edge::ReadIndex(argv[11]));
 auto run=[&](hypervec::Index&idx){std::vector<hypervec::idx_t>ids(n*10);std::vector<float>dist(n*10);idx.Search(n,q.data(),10,dist.data(),ids.data());return std::make_pair(ids,dist);};
 auto expected=run(*index);check(run(*restored)==expected);
 auto a=std::async(std::launch::async,[&]{return run(*restored);});auto b=std::async(std::launch::async,[&]{return run(*restored);});check(a.get()==expected&&b.get()==expected);
 hypervec::VectorIOWriter bytes;edge::WriteIndex(index.get(),&bytes);hypervec::VectorIOReader bad;bad.data=bytes.data;bad.data.resize(bad.data.size()-1);rejects([&]{std::unique_ptr<hypervec::Index>v(edge::ReadIndex(&bad));});bad.data=bytes.data;bad.rp=0;bad.data.back()^=1;rejects([&]{std::unique_ptr<hypervec::Index>v(edge::ReadIndex(&bad));});
 float distances[10];hypervec::idx_t labels[10];rejects([&]{index->Search(1,q.data(),0,distances,labels);});rejects([&]{index->Search(1,q.data(),51,distances,labels);});auto invalid=q;invalid[0]=std::numeric_limits<float>::quiet_NaN();rejects([&]{index->Search(1,invalid.data(),10,distances,labels);});rejects([&]{index->Add(-1,q.data());});
 hypervec::IDSelectorRange sel(0,0);hypervec::SearchParameters params;params.sel=&sel;index->Search(1,q.data(),10,distances,labels,&params);for(int i=0;i<10;++i)check(labels[i]==-1&&std::isinf(distances[i]));index->Search(0,nullptr,10,nullptr,nullptr);
 index->Reset();check(index->n_total==0);index->Search(1,q.data(),10,distances,labels);for(int i=0;i<10;++i)check(labels[i]==-1);
 std::cout<<"PASS "<<c.algorithm<<" "<<c.kind<<" queries="<<n<<" K=1,7,10,50 archive+concurrency+negative\n";
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
