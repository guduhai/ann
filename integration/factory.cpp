#include "common.hpp"
#include "dynamic_index.hpp"
namespace edge {
std::unique_ptr<Index>load_static(const Config&c){
 if(c.dimension!=128||c.count<10||c.width<10||c.width>=c.count)throw std::invalid_argument("current codecs require dimension=128, 10<=width<count");
 if(c.kind!="exact"&&c.kind!="int8"&&c.kind!="pca"&&c.kind!="pq"&&c.kind!="local")throw std::invalid_argument("unknown codec");
 if(c.algorithm=="HNSW")return make_hnsw(c);if(c.algorithm=="NSG")return make_nsg(c);if(c.algorithm=="NSSG")return make_nssg(c);if(c.algorithm=="VAMANA")return make_vamana(c);if(c.algorithm=="CAGRA")return make_cagra(c);throw std::invalid_argument("unknown algorithm");
}}

namespace edge { std::unique_ptr<Index> load(const Config&c){auto base=load_static(c);if(c.enable_updates){auto result=std::make_unique<DynamicIndex>(std::move(base));if(!c.wal_path.empty())result->attach_log(c.wal_path,c.max_wal_bytes);return result;}if(!c.wal_path.empty())throw std::invalid_argument("WAL requires updates enabled");return base;} }
