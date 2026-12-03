
#include <hypervec_edge.hpp>
#include <hardware_distance.hpp>
#include <recovery_store.hpp>
#include <utils/selector/id_selector.h>
#include <iostream>
int main(int argc,char**argv){try{
 if(argc!=3){std::cerr<<"usage: customer_example fixtures new_snapshot"<<std::endl;return 2;}
 std::string dir=argv[1];edge::Config c;
 c.algorithm="HNSW";c.kind="exact";c.count=320;c.width=50;c.graph=dir+"/HNSW.graph";
 auto adapter=std::make_unique<edge::HypervecEdge>(c);
 hypervec::Index& index=*adapter; // Consumer uses the original HyperVector interface.
 float query[128]={};float ds[10];hypervec::idx_t ids[10];
 index.Search(1,query,10,ds,ids);
 const hypervec::idx_t new_id=10000;index.AddWithIds(1,query,&new_id);
 hypervec::IDSelectorRange selected(new_id,new_id+1);index.RemoveIds(selected);
 edge::save(index,argv[2]); // atomic synced save; destination must not exist
 auto restored=std::unique_ptr<edge::HypervecEdge>(edge::ReadIndex(argv[2]));
 hypervec::Index& restored_api=*restored;restored_api.Search(1,query,10,ds,ids);
 std::cout<<"PASS customer HyperVector API + adapter persistence; total="<<restored_api.n_total
          <<" backend="<<edge::hardware::backend_name()<<std::endl;
 return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
