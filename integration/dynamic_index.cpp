#include "dynamic_index.hpp"
#include "common.hpp"
#include <algorithm>
#include <cstring>
#include <limits>
#include <fstream>
namespace edge {
namespace {
template<class T>void append(std::vector<uint8_t>&out,T value){const auto*p=reinterpret_cast<const uint8_t*>(&value);out.insert(out.end(),p,p+sizeof(T));}
struct Reader {
 const std::vector<uint8_t>&data;size_t at=0;
 template<class T>T read(){if(sizeof(T)>data.size()-at)throw std::runtime_error("truncated dynamic state");T v;std::memcpy(&v,data.data()+at,sizeof(T));at+=sizeof(T);return v;}
};
}
DynamicIndex::DynamicIndex(std::unique_ptr<Index>base):c_(base->config()),base_(std::move(base)),codec_(c_){
 if(!c_.max_delta_bytes||c_.max_delta_bytes>(1ULL<<30))throw std::invalid_argument("delta budget must be 1..1GiB");
 base_ids_=base_->labels();std::sort(base_ids_.begin(),base_ids_.end());
 if(base_ids_.size()!=c_.count||base_ids_.front()<0||base_ids_.back()==INT64_MAX||std::adjacent_find(base_ids_.begin(),base_ids_.end())!=base_ids_.end())throw std::invalid_argument("invalid base IDs");
 deleted_.resize(base_ids_.size());next_id_=base_ids_.back()+1;live_=base_ids_.size();
}
bool DynamicIndex::base_contains(int64_t id)const{return std::binary_search(base_ids_.begin(),base_ids_.end(),id);}
uint64_t DynamicIndex::log_sequence()const{std::lock_guard lock(mutex_);healthy();return applied_seq_;}
uint64_t DynamicIndex::size()const {std::lock_guard lock(mutex_);healthy();return live_;}
std::vector<int64_t>DynamicIndex::labels()const {
 std::lock_guard lock(mutex_);healthy();std::vector<int64_t> ids;ids.reserve(live_);
 for(size_t i=0;i<base_ids_.size();++i)if(!deleted_[i])ids.push_back(base_ids_[i]);
 for(const auto&[id,row]:delta_)if(!row.deleted)ids.push_back(id);return ids;
}
std::vector<int64_t>DynamicIndex::add(uint64_t n,const float*x,const int64_t*ids){
 std::lock_guard lock(mutex_);writable();if(!n)return {};
 if(!x||n>SIZE_MAX/c_.dimension/sizeof(float))throw std::invalid_argument("invalid add input");
 if(n>c_.max_delta_bytes/record_bytes()-delta_.size())throw std::length_error("delta capacity reached; rebuild or reset before adding more");
 if(!ids&&n>uint64_t(INT64_MAX-next_id_))throw std::overflow_error("ID space exhausted");
 std::map<int64_t,Record> pending;std::vector<int64_t> assigned;assigned.reserve(n);int64_t next=next_id_;
 for(uint64_t i=0;i<n;++i){int64_t id=ids?ids[i]:next++;
  if(id<0||id==INT64_MAX||base_contains(id)||delta_.count(id)||pending.count(id))throw std::invalid_argument("duplicate, reserved, or invalid ID");
  Record r;const float* row=x+i*c_.dimension;r.raw.assign(row,row+c_.dimension);r.code=codec_.encode(r.raw.data());pending.emplace(id,std::move(r));assigned.push_back(id);if(ids)next=std::max(next,id+1);
 }
 // Persist a whole batch before publishing any changes or acknowledging success.
 std::vector<uint8_t> logged;
 if(wal_&&!replaying_){append<uint64_t>(logged,n);for(auto id:assigned){append(logged,id);for(float v:pending.at(id).raw)append(logged,v);}persist(UpdateLog::Insert,logged);}
 // All validation and allocations precede publication; merge transfers map nodes.
 delta_.merge(pending);next_id_=next;live_+=n;changed_=true;if(wal_&&!replaying_)wal_test_point("after_publish");return assigned;
}
uint64_t DynamicIndex::remove(const Filter&match){
 std::lock_guard lock(mutex_);writable();if(!match)throw std::invalid_argument("missing delete selector");
 std::vector<size_t> base_hits;std::vector<Record*> delta_hits;std::vector<int64_t> delta_ids;
 for(size_t i=0;i<base_ids_.size();++i)if(!deleted_[i]&&match(base_ids_[i]))base_hits.push_back(i);
 for(auto&[id,row]:delta_)if(!row.deleted&&match(id)){delta_hits.push_back(&row);delta_ids.push_back(id);}
 uint64_t count=base_hits.size()+delta_hits.size();
 if(count&&wal_&&!replaying_){std::vector<uint8_t> logged;append(logged,count);for(auto i:base_hits)append(logged,base_ids_[i]);for(auto id:delta_ids)append(logged,id);persist(UpdateLog::Erase,logged);}
 for(auto i:base_hits)deleted_[i]=1;for(auto*r:delta_hits)r->deleted=true;
 uint64_t n=base_hits.size()+delta_hits.size();live_-=n;if(n)changed_=true;if(n&&wal_&&!replaying_)wal_test_point("after_publish");return n;
}
void DynamicIndex::clear(){std::lock_guard lock(mutex_);writable();if(wal_&&!replaying_)persist(UpdateLog::Reset,{});base_.reset();base_ids_.clear();deleted_.clear();delta_.clear();live_=0;next_id_=0;changed_=true;cleared_=true;if(wal_&&!replaying_)wal_test_point("after_publish");}
std::vector<Hit>DynamicIndex::search(const float*q,uint32_t k){return search_filtered(q,k,{});}
std::vector<Hit>DynamicIndex::search_filtered(const float*q,uint32_t k,const Filter&accept){
 validate_query(c_,q,k);std::lock_guard lock(mutex_);healthy();
 if(!changed_&&!accept)return base_->search(q,k);
 std::vector<Hit> hits;
 if(base_){auto found=base_->search(q,c_.width);for(auto h:found){auto it=std::lower_bound(base_ids_.begin(),base_ids_.end(),h.id);if(it==base_ids_.end()||*it!=h.id)throw std::runtime_error("backend returned unknown ID");if(!deleted_[it-base_ids_.begin()]&&(!accept||accept(h.id)))hits.push_back(h);}}
 codec_.prepare(q);
 for(const auto&[id,row]:delta_)if(!row.deleted&&(!accept||accept(id)))hits.push_back({id,codec_.score(row.code.data())});
 auto less=[](const Hit&a,const Hit&b){if(a.distance==b.distance)return a.id<b.id;return a.distance<b.distance;};
 size_t take=std::min<size_t>(k,hits.size());std::partial_sort(hits.begin(),hits.begin()+take,hits.end(),less);hits.resize(take);return hits;
}
std::vector<uint8_t>DynamicIndex::snapshot()const {
 std::lock_guard lock(mutex_);healthy();std::vector<uint8_t> out;append<uint8_t>(out,cleared_);append<int64_t>(out,next_id_);
 uint64_t removed=std::count(deleted_.begin(),deleted_.end(),uint8_t(1));append(out,removed);append<uint64_t>(out,delta_.size());
 for(size_t i=0;i<base_ids_.size();++i)if(deleted_[i])append(out,base_ids_[i]);
 for(const auto&[id,row]:delta_){append(out,id);append<uint8_t>(out,row.deleted);for(float v:row.raw)append(out,v);}
 out.insert(out.end(),journal_id_.begin(),journal_id_.end());append(out,applied_seq_);
 return out;
}
void DynamicIndex::restore(const std::vector<uint8_t>&bytes,bool journal_metadata){
 std::lock_guard lock(mutex_);if(changed_||wal_)throw std::logic_error("restore requires a fresh index");Reader r{bytes};
 auto cleared=r.read<uint8_t>();auto next=r.read<int64_t>();auto removed=r.read<uint64_t>();auto count=r.read<uint64_t>();
 if(cleared>1||next<0||removed>base_ids_.size()||count>c_.max_delta_bytes/record_bytes()||(cleared&&removed))throw std::runtime_error("invalid dynamic state counts");
 if(removed>(bytes.size()-r.at)/8)throw std::runtime_error("short tombstones");
 std::vector<uint8_t> deleted(base_ids_.size());int64_t previous=-1;
 for(uint64_t i=0;i<removed;++i){auto id=r.read<int64_t>();auto it=std::lower_bound(base_ids_.begin(),base_ids_.end(),id);if(id<=previous||it==base_ids_.end()||*it!=id)throw std::runtime_error("invalid tombstone");deleted[it-base_ids_.begin()]=1;previous=id;}
 if(count>(bytes.size()-r.at)/snapshot_row_bytes()||bytes.size()-r.at!=count*snapshot_row_bytes()+(journal_metadata?24:0))throw std::runtime_error("invalid delta state length");
 std::map<int64_t,Record> pending;uint64_t live=cleared?0:base_ids_.size()-removed;int64_t minimum_next=cleared?0:base_ids_.back()+1;
 for(uint64_t i=0;i<count;++i){auto id=r.read<int64_t>();auto flag=r.read<uint8_t>();if(id<0||id==INT64_MAX||flag>1||(!cleared&&base_contains(id))||pending.count(id))throw std::runtime_error("invalid delta ID");Record row;row.raw.resize(c_.dimension);row.deleted=flag;for(auto&v:row.raw)v=r.read<float>();row.code=codec_.encode(row.raw.data());pending.emplace(id,std::move(row));live+=!flag;minimum_next=std::max(minimum_next,id+1);}
 JournalId identity{};uint64_t seq=0;if(journal_metadata){for(auto&v:identity)v=r.read<uint8_t>();seq=r.read<uint64_t>();if(identity==JournalId{}&&seq)throw std::runtime_error("invalid checkpoint lineage");}
 if(next<minimum_next)throw std::runtime_error("invalid next ID");
 journal_id_=identity;applied_seq_=seq;
 deleted_=std::move(deleted);delta_=std::move(pending);live_=live;next_id_=next;cleared_=cleared;changed_=cleared||removed||count;
 if(cleared){base_.reset();base_ids_.clear();deleted_.clear();}
}
}

namespace edge {
void DynamicIndex::healthy()const{if(failed_)throw std::runtime_error("index recovery/write failed; discard object and reopen WAL");}
void DynamicIndex::writable()const{healthy();if(!replaying_&&journal_id_!=JournalId{}&&!wal_)throw std::logic_error("checkpoint is read-only until its WAL is attached");}
void DynamicIndex::persist(uint32_t op,const std::vector<uint8_t>&payload){
 try{applied_seq_=wal_->append(op,payload);}catch(...){if(wal_->broken())failed_=true;throw;}
}
uint64_t DynamicIndex::base_fingerprint()const {
 uint64_t h=14695981039346656037ULL;
 auto field=[&](const std::string&v){h=log_hash(v.data(),v.size(),h);char zero=0;h=log_hash(&zero,1,h);};
 field(c_.algorithm);field(c_.kind);for(auto v:{c_.dimension,c_.count,c_.code_size})h=log_hash(&v,sizeof(v),h);
 std::vector<std::string> paths{c_.graph};
 if(c_.kind=="exact"){if(c_.algorithm!="HNSW")paths.push_back(c_.base);}
 else{paths.push_back(c_.codes+"/codes.npy");if(c_.kind=="int8"||c_.kind=="local")paths.push_back(c_.model+"/scale.bin");if(c_.kind=="pca"){paths.push_back(c_.model+"/mean.bin");paths.push_back(c_.model+"/basis.bin");}if(c_.kind=="pq")paths.push_back(c_.model+"/codebooks.bin");if(c_.kind=="local")paths.push_back(c_.model+"/centers.bin");}
 std::array<char,65536> buffer;
 for(const auto&path:paths){std::ifstream in(path,std::ios::binary);if(!in)throw std::runtime_error("cannot fingerprint base");uint64_t size=0;while(in){in.read(buffer.data(),buffer.size());auto n=in.gcount();h=log_hash(buffer.data(),n,h);size+=n;}if(!in.eof())throw std::runtime_error("base read error");h=log_hash(&size,sizeof(size),h);}
 return h;
}
void DynamicIndex::attach_log(const std::string&path,uint64_t limit){
 std::lock_guard lock(mutex_);healthy();if(wal_)throw std::logic_error("WAL already attached");if(path.empty())throw std::invalid_argument("empty WAL path");
 auto initial=snapshot();auto log=std::make_unique<UpdateLog>(path,base_fingerprint(),log_hash(initial.data(),initial.size()),journal_id_,applied_seq_,limit);
 try{
  replaying_=true;
  log->replay(applied_seq_,[&](uint32_t op,uint64_t seq,const std::vector<uint8_t>&payload){
   Reader r{payload};
   if(op==UpdateLog::Insert){
    auto n=r.read<uint64_t>();
    if(!n||n>(payload.size()-r.at)/insert_bytes()||payload.size()-r.at!=n*insert_bytes())
     throw std::runtime_error("invalid WAL insertion");
    std::vector<int64_t>ids(n);
    std::vector<float>x(n*c_.dimension);
    for(uint64_t i=0;i<n;++i){
     ids[i]=r.read<int64_t>();
     for(uint32_t j=0;j<c_.dimension;++j)x[i*c_.dimension+j]=r.read<float>();
    }
    add(n,x.data(),ids.data());
   }
   else if(op==UpdateLog::Erase){auto n=r.read<uint64_t>();if(n>(payload.size()-r.at)/8||payload.size()-r.at!=n*8||!n)throw std::runtime_error("invalid WAL deletion");std::vector<int64_t>ids(n);for(auto&id:ids)id=r.read<int64_t>();std::sort(ids.begin(),ids.end());if(std::adjacent_find(ids.begin(),ids.end())!=ids.end())throw std::runtime_error("duplicate WAL deletion ID");if(remove([&](int64_t id){return std::binary_search(ids.begin(),ids.end(),id);})!=n)throw std::runtime_error("WAL delete does not match state");}
   else {if(!payload.empty())throw std::runtime_error("invalid WAL reset");clear();}
   applied_seq_=seq;
  });
  replaying_=false;journal_id_=log->id();applied_seq_=log->sequence();wal_=std::move(log);
 }catch(...){replaying_=false;failed_=true;throw;}
}
}
