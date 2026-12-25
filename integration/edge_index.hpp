#pragma once
#include <memory>
#include <string>
#include <vector>
#include <cstdint>
#include <functional>
#include <stdexcept>
namespace edge {
// Same limit as the vector file reader. One immutable dimension per index.
inline constexpr uint32_t max_dimension = 65536;
struct Config {
 std::string algorithm,kind="exact",graph,base,codes,model;
 uint32_t dimension=128,count=0,width=50,code_size=0,seed=1;
 bool enable_updates=true;
 // Empty disables WAL. Parent directory must already exist on persistent storage.
 std::string wal_path;
 uint64_t max_wal_bytes=256ULL<<20;
 // Bounds retained delta records (raw vectors, codes, fixed record overhead).
 // Not a process RSS limit; deleted delta records retain their IDs until Reset.
 uint64_t max_delta_bytes=64ULL<<20;
};
struct Hit { int64_t id; float distance; };
using Filter=std::function<bool(int64_t)>;
class Index {
public:
 virtual ~Index()=default;
 virtual std::vector<Hit> search(const float*,uint32_t)=0;
 virtual const Config& config()const=0;
 virtual uint64_t size()const { return config().count; }
 virtual std::vector<int64_t> labels()const {
  std::vector<int64_t> ids(config().count);for(uint32_t i=0;i<config().count;++i)ids[i]=i;return ids;
 }
 virtual std::vector<Hit> search_filtered(const float*q,uint32_t k,const Filter& accept) {
  if(!accept)return search(q,k);auto hits=search(q,config().width);std::vector<Hit> out;
  for(auto h:hits)if(accept(h.id)){out.push_back(h);if(out.size()==k)break;}return out;
 }
 virtual std::vector<int64_t> add(uint64_t,const float*,const int64_t* =nullptr) {throw std::logic_error("updates disabled");}
 virtual uint64_t remove(const Filter&) {throw std::logic_error("updates disabled");}
 virtual void clear() {throw std::logic_error("updates disabled");}
};
std::unique_ptr<Index> load(const Config&);
std::unique_ptr<Index> load_static(const Config&);
std::unique_ptr<Index> make_hnsw(const Config&);
std::unique_ptr<Index> make_nsg(const Config&);
std::unique_ptr<Index> make_nssg(const Config&);
std::unique_ptr<Index> make_vamana(const Config&);
std::unique_ptr<Index> make_cagra(const Config&);
}
