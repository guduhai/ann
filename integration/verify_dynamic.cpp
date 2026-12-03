#include "hypervec_edge.hpp"
#include "vector_codec.hpp"
#include <persistence/index_io.h>
#include <utils/selector/id_selector.h>
#include <fstream>
#include <future>
#include <iostream>
#include <cmath>
#include <limits>
#include <atomic>
using Id=hypervec::idx_t;
void check(bool ok,const char*why){if(!ok)throw std::runtime_error(why);}
template<class F>void rejects(F f){bool fail=false;try{f();}catch(const std::exception&){fail=true;}check(fail,"expected exception");}
std::vector<float> read(const std::string&path){std::ifstream f(path,std::ios::binary);uint32_t d;std::vector<float>x;while(f.read((char*)&d,4)){check(d==128,"dim");auto n=x.size();x.resize(n+128);check(bool(f.read((char*)(x.data()+n),512)),"short fvecs");}check(!x.empty(),"empty fvecs");return x;}
using Output=std::pair<std::vector<Id>,std::vector<float>>;
Output query(hypervec::Index&i,const std::vector<float>&q,int k=10,const hypervec::SearchParameters*params=nullptr){Output o;o.first.resize(q.size()/128*k);o.second.resize(o.first.size());i.Search(q.size()/128,q.data(),k,o.second.data(),o.first.data(),params);return o;}
void write(const std::string&path,const Output&o){std::ofstream f(path,std::ios::binary);f.write((const char*)o.first.data(),o.first.size()*8);f.write((const char*)o.second.data(),o.second.size()*4);check(bool(f),"write failed");}
int main(int argc,char**argv){try{
 check(argc==12,"algorithm kind graph base codes model count size queries additions output-prefix");
 edge::Config c;c.algorithm=argv[1];c.kind=argv[2];c.graph=argv[3];c.base=argv[4];c.codes=argv[5];c.model=argv[6];c.count=std::stoul(argv[7]);c.code_size=std::stoul(argv[8]);c.width=50;c.seed=c.algorithm=="NSSG"?161803398:1;
 auto q=read(argv[9]),x=read(argv[10]);check(x.size()==12*128,"12 additions required");std::string path=argv[11];
 std::unique_ptr<hypervec::Index> idx=std::make_unique<edge::HypervecEdge>(c);auto baseline=query(*idx,q);
 // Emit independent candidate list: Python applies deletions and scores additions itself.
 auto base=edge::load_static(c);Output candidates;for(size_t j=0;j<q.size()/128;++j){auto h=base->search(q.data()+j*128,50);for(auto v:h)candidates.first.push_back(v.id);for(auto v:h)candidates.second.push_back(v.distance);}write(path+".base-candidates",candidates);
 edge::VectorCodec codec(c);std::ofstream encoded(path+".codes",std::ios::binary);for(int j=0;j<12;++j){auto v=codec.encode(x.data()+j*128);encoded.write((const char*)v.data(),v.size());}encoded.close();
 Id ids[8];for(int j=0;j<8;++j)ids[j]=1000+j;idx->AddWithIds(8,x.data(),ids);idx->Add(4,x.data()+8*128);check(idx->n_total==332,"add count");
 Id removed[]={0,1,2,3,4,5,6,7,8,9,1001,1005,1009};hypervec::IDSelectorBatch del(13,removed);check(idx->RemoveIds(del)==13,"remove count");check(idx->RemoveIds(del)==0,"repeat remove");check(idx->n_total==319,"live count");
 auto expected=query(*idx,q);write(path+".bin",expected);for(auto id:expected.first)check(!del.IsMember(id),"deleted result");
 hypervec::IDSelectorRange added(1000,1012);hypervec::SearchParameters filter;filter.sel=&added;auto selected=query(*idx,q,10,&filter);write(path+".filtered",selected);for(size_t j=0;j<q.size()/128;++j){int found=0;for(int k=0;k<10;++k){auto id=selected.first[j*10+k];if(id>=0){++found;check(added.IsMember(id)&&!del.IsMember(id),"filter wrong");}}check(found==9,"filter truncated before selection");}
 // Failed batch must not partially add or advance the automatic ID counter.
 Id duplicates[2]={2000,1000};rejects([&]{idx->AddWithIds(2,x.data(),duplicates);});duplicates[1]=2000;rejects([&]{idx->AddWithIds(2,x.data(),duplicates);});
 auto invalid=x;invalid[128]=std::numeric_limits<float>::quiet_NaN();rejects([&]{idx->Add(2,invalid.data());});rejects([&]{idx->Add(-1,x.data());});rejects([&]{idx->Add(1,nullptr);});rejects([&]{idx->AddWithIds(1,x.data(),nullptr);});Id bad=-1;rejects([&]{idx->AddWithIds(1,x.data(),&bad);});bad=INT64_MAX;rejects([&]{idx->AddWithIds(1,x.data(),&bad);});bad=1001;rejects([&]{idx->AddWithIds(1,x.data(),&bad);});
 check(idx->n_total==319&&query(*idx,q)==expected,"failed add changed state");idx->Add(0,nullptr);
 edge::save(*idx,path+".hypervec");rejects([&]{edge::save(*idx,path+".hypervec");});std::unique_ptr<hypervec::Index> restored(edge::ReadIndex((path+".hypervec").c_str()));check(restored->n_total==319&&query(*restored,q)==expected,"dynamic reload mismatch");
 restored->Add(1,x.data());hypervec::IDSelectorRange auto_id(1012,1013);check(restored->RemoveIds(auto_id)==1,"next ID after reload/failed batch");
 hypervec::VectorIOWriter bytes;edge::WriteIndex(idx.get(),&bytes);hypervec::VectorIOReader broken;broken.data=bytes.data;broken.data.back()^=1;rejects([&]{std::unique_ptr<hypervec::Index> v(edge::ReadIndex(&broken));});broken.data=bytes.data;broken.data.pop_back();broken.rp=0;rejects([&]{std::unique_ptr<hypervec::Index> v(edge::ReadIndex(&broken));});
 auto small=c;small.max_delta_bytes=1;edge::HypervecEdge limited(small);rejects([&]{limited.Add(1,x.data());});check(limited.n_total==320,"capacity failure changed count");
 // Query and checkpoint while a writer performs paired insertions/removals.
 auto writer=std::async(std::launch::async,[&]{for(int j=0;j<16;++j){Id id=3000+j;restored->AddWithIds(1,x.data(),&id);hypervec::IDSelectorRange sel(id,id+1);check(restored->RemoveIds(sel)==1,"concurrent delete");}});
 auto reader=std::async(std::launch::async,[&]{for(int j=0;j<16;++j){auto out=query(*restored,q);for(auto id:out.first)check(!del.IsMember(id)&&id!=1012,"deleted reappeared");}});
 edge::save(*restored,path+".concurrent.hypervec");writer.get();reader.get();std::unique_ptr<hypervec::Index> concurrent(edge::ReadIndex((path+".concurrent.hypervec").c_str()));query(*concurrent,q);check(restored->n_total==319&&query(*restored,q)==expected,"concurrent final state");
 // All deleted, reset, empty snapshot and reuse after reset.
 hypervec::IDSelectorRange all(0,INT64_MAX);check(restored->RemoveIds(all)==319,"delete all");auto empty=query(*restored,q);for(auto id:empty.first)check(id==-1,"all deleted returned result");edge::save(*restored,path+".deleted.hypervec");std::unique_ptr<hypervec::Index> dead(edge::ReadIndex((path+".deleted.hypervec").c_str()));check(dead->n_total==0&&query(*dead,q)==empty,"empty deletion reload");
 restored->Reset();check(restored->n_total==0,"reset count");edge::save(*restored,path+".empty.hypervec");std::unique_ptr<hypervec::Index> clean(edge::ReadIndex((path+".empty.hypervec").c_str()));clean->Add(1,x.data());hypervec::IDSelectorRange zero(0,1);check(clean->RemoveIds(zero)==1,"reset ID counter");
 auto direct=edge::load(c);auto assigned=direct->add(1,x.data());check(assigned==std::vector<int64_t>{320},"direct auto ID");check(direct->remove([](int64_t id){return id==320;})==1,"direct deletion");
 auto disabled=c;disabled.enable_updates=false;auto frozen=edge::load(disabled);rejects([&]{frozen->add(1,x.data());});
 std::cout<<"PASS dynamic "<<c.algorithm<<" "<<c.kind<<" add+delete+filter+IDs+atomic-batch+capacity+snapshot+reset+concurrency\n";
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
