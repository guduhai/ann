#include "hypervec_edge.hpp"
#include "recovery_store.hpp"
#include "update_log.hpp"
#include <utils/selector/id_selector.h>
#include <persistence/index_io.h>
#include <chrono>
#include <csignal>
#include <fstream>
#include <iostream>
#include <algorithm>
#include <thread>
#include <unistd.h>
#include <future>
#include <filesystem>
using Id=hypervec::idx_t;
namespace fs=std::filesystem;
void check(bool v,const char*s){if(!v)throw std::runtime_error(s);}
template<class F>void rejects(F f){bool ok=false;try{f();}catch(...){ok=true;}check(ok,"expected rejection");}
std::vector<float>vectors(const fs::path&path){std::ifstream f(path,std::ios::binary);std::vector<float>x;uint32_t d;while(f.read((char*)&d,4)){check(d==128,"dim");size_t n=x.size();x.resize(n+128);check(bool(f.read((char*)(x.data()+n),512)),"short vector");}check(x.size()>=512,"need four queries");return x;}
void initial(edge::HypervecEdge&idx,const std::vector<float>&q){Id ids[]={1000,1001};idx.AddWithIds(2,q.data(),ids);hypervec::IDSelectorRange zero(0,1);check(idx.RemoveIds(zero)==1,"initial deletion");}
void action(edge::HypervecEdge&idx,const std::vector<float>&q,const std::string&op){
 if(op=="add"||op=="checkpoint"){Id ids[]={2000,2001};idx.AddWithIds(2,q.data()+256,ids);}
 else if(op=="erase"){Id ids[]={1,1000};hypervec::IDSelectorBatch sel(2,ids);check(idx.RemoveIds(sel)==2,"erase");}
 else if(op=="reset")idx.Reset();
 else if(op=="auto")idx.Add(1,q.data());
 else if(op!="none")throw std::invalid_argument("bad action");
}
void dump(edge::HypervecEdge&idx,const std::vector<float>&q,const fs::path&path){
 auto ids=idx.LiveIds();std::sort(ids.begin(),ids.end());check(ids.size()==size_t(idx.n_total),"live count mismatch");std::ofstream f(path,std::ios::binary);uint64_t n=ids.size();f.write((char*)&n,8);f.write((char*)ids.data(),ids.size()*8);
 std::vector<Id>labels(q.size()/128*10);std::vector<float>scores(labels.size());idx.Search(q.size()/128,q.data(),10,scores.data(),labels.data());f.write((char*)labels.data(),labels.size()*8);f.write((char*)scores.data(),scores.size()*4);check(bool(f),"dump failed");
}
int main(int argc,char**argv){try{
 check(argc>=6,"algorithm kind fixtures workdir mode [action] [point]");std::string algo=argv[1],kind=argv[2],mode=argv[5],op=argc>6?argv[6]:"none",point=argc>7?argv[7]:"none";fs::path f=argv[3],dir=argv[4];auto q=vectors(f/"queries.fvecs");
 edge::Config c;c.algorithm=algo;c.kind=kind;c.graph=(f/(algo+(algo=="HNSW"&&kind!="exact"?".compact":".graph"))).string();c.base=(f/(algo=="VAMANA"?"base.fbin":"base.fvecs")).string();c.codes=(f/kind).string();c.model=c.codes;c.count=320;c.width=50;c.code_size=kind=="exact"?0:kind=="int8"?128:kind=="pca"?80:kind=="pq"?64:129;c.seed=algo=="NSSG"?161803398:1;
 auto plain=c;c.wal_path=(dir/"updates.wal").string();auto begin=std::chrono::steady_clock::now();uint64_t generation=0,wal_sequence=0;double recovery_ms=-1;std::vector<std::string>warnings;
 auto stop_hook=[&](const char*p){if(point==p){std::cout<<"STOP "<<p<<" "<<getpid()<<std::endl;raise(SIGSTOP);}};
 if(mode=="reference"){edge::HypervecEdge idx(plain);initial(idx,q);action(idx,q,op);dump(idx,q,dir/("reference-"+op+".bin"));}
 else if(mode=="prepare"){edge::HypervecEdge idx(c);initial(idx,q);fs::create_directory(dir/"checkpoints");generation=edge::checkpoint(idx,(dir/"checkpoints").string());dump(idx,q,dir/"baseline.bin");std::cout<<"ACK baseline"<<std::endl;}
 else if(mode=="mutate"){
  edge::HypervecEdge idx(c);if(op!="checkpoint")edge::set_wal_test_hook(stop_hook);
  action(idx,q,op);std::cout<<"ACK "<<op<<std::endl;
  if(op=="checkpoint"){edge::set_wal_test_hook(stop_hook);generation=edge::checkpoint(idx,(dir/"checkpoints").string());std::cout<<"ACK metadata"<<std::endl;}
 }
 else if(mode=="recover"||mode=="recover-checkpoint"){
  std::unique_ptr<edge::HypervecEdge>idx;
  if(mode=="recover-checkpoint"){auto result=edge::recover_checkpoint((dir/"checkpoints").string(),c.wal_path);generation=result.generation;warnings=result.warnings;idx=std::move(result.index);}else idx=std::make_unique<edge::HypervecEdge>(c);
  recovery_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();wal_sequence=idx->LogSequence();
  dump(*idx,q,dir/"recovered.bin");if(op=="auto"){action(*idx,q,op);dump(*idx,q,dir/"after-auto.bin");}
 }
 else if(mode=="hold"){edge::HypervecEdge idx(c);std::cout<<"STOP locked "<<getpid()<<std::endl;raise(SIGSTOP);}
 else if(mode=="errors"){
  {edge::HypervecEdge idx(c);auto before=idx.LiveIds();auto bytes=fs::file_size(c.wal_path);Id bad[]={9000,1000};rejects([&]{idx.AddWithIds(2,q.data(),bad);});check(idx.LiveIds()==before&&fs::file_size(c.wal_path)==bytes,"invalid batch logged");rejects([&]{edge::HypervecEdge other(c);});
   edge::set_wal_test_hook([](const char*event){if(std::string(event)=="after_record_write")throw std::runtime_error("injected sync-path failure");});rejects([&]{action(idx,q,"add");});edge::set_wal_test_hook({});rejects([&]{idx.LiveIds();});rejects([&]{idx.Add(1,q.data());});}
  edge::HypervecEdge recovered(c);dump(recovered,q,dir/"recovered.bin");
 }
 else if(mode=="capacity"){
  c.max_wal_bytes=56;edge::HypervecEdge idx(c);auto before=idx.LiveIds();rejects([&]{idx.Add(1,q.data());});check(idx.LiveIds()==before&&fs::file_size(c.wal_path)==56,"WAL budget changed data");
 }
 else if(mode=="concurrent"){
  edge::HypervecEdge idx(c);auto writer=std::async(std::launch::async,[&]{for(int i=0;i<10;++i){Id id=4000+i;idx.AddWithIds(1,q.data(),&id);hypervec::IDSelectorRange sel(id,id+1);check(idx.RemoveIds(sel)==1,"concurrent delete");}});
  auto reader=std::async(std::launch::async,[&]{for(int i=0;i<10;++i){std::vector<float>ds(10);Id labels[10];idx.Search(1,q.data(),10,ds.data(),labels);}});
  generation=edge::checkpoint(idx,(dir/"checkpoints").string());writer.get();reader.get();dump(idx,q,dir/"concurrent.bin");
 }
 else throw std::invalid_argument("unknown mode");
 double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();std::cout<<"{\"status\":\"pass\",\"mode\":\""<<mode<<"\",\"generation\":"<<generation<<",\"elapsed_ms\":"<<ms<<",\"recovery_ms\":"<<recovery_ms<<",\"wal_sequence\":"<<wal_sequence<<",\"wal_bytes\":"<<(fs::exists(c.wal_path)?fs::file_size(c.wal_path):0)<<",\"fallback_warnings\":"<<warnings.size()<<"}"<<std::endl;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
