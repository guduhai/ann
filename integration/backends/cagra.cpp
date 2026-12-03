#include "common.hpp"
#include "io.h"
#include "native_search_scorer.hpp"
#ifndef ANN_DIM
#define ANN_DIM 128
#endif
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>

// Shared Linux/Android query: native NSG adjacency, no CSR conversion.
// Native adjacency is mapped read-only, as in the NSG/NSSG adapters.
struct Graph {
    ann_quantization::MappedFile file;
    uint32_t n, entry;
    const uint32_t* words;
    std::vector<size_t> offsets;
    std::vector<uint32_t> degrees;
    Graph(const std::string& path,uint32_t count):file(path),n(count),offsets(n),degrees(n) {
        need(file.size()>=12 && file.size()%4==0,"Invalid native adjacency size");
        words=reinterpret_cast<const uint32_t*>(file.data());
        uint32_t width=words[0]; entry=words[1];
        need(width>0 && width<n && entry<n,"Invalid native adjacency header");
        size_t cursor=2, length=file.size()/4;
        for(uint32_t i=0;i<n;++i) {
            need(cursor<length,"Truncated graph");
            uint32_t k=words[cursor++];
            need(k>0 && k<=width && cursor+k<=length,"Invalid degree");
            offsets[i]=cursor; degrees[i]=k;
            for(uint32_t j=0;j<k;++j) need(words[cursor+j]<n && words[cursor+j]!=i,"Invalid edge");
            cursor+=k;
        }
        need(cursor==length,"Graph node count mismatch or trailing data");
    }
    const uint32_t* begin(uint32_t id) const { return words+offsets[id]; }
    const uint32_t* end(uint32_t id) const { return begin(id)+degrees[id]; }
};
struct Cand { float dist; uint32_t id; bool fresh; };
static bool nearer(const Cand& a,const Cand& b) {
    return a.dist!=b.dist ? a.dist<b.dist : a.id<b.id;
}

namespace edge {
class CagraBackend final:public Index {
 Config c_; Graph g; Matrix base{};std::unique_ptr<ann_quantization::SearchScorer>scorer;
 std::vector<uint32_t>seen;uint32_t epoch=0,L;std::vector<Cand>pool;std::mutex mutex_;
 float score(uint32_t id,const float*q){if(scorer)return scorer->score(id);return edge::hardware::l2(&base.data[size_t(id)*128],q,128);}
public:
 explicit CagraBackend(const Config&c):c_(c),g(c.graph,c.count),seen(c.count),L(c.width){if(c.kind=="exact"){base=read_vectors(c.base);need(base.n==c.count&&base.d==128,"base mismatch");}else scorer=std::make_unique<ann_quantization::SearchScorer>(c.kind,c.codes,c.model,c.count,c.code_size);pool.reserve(L+1);}
 const Config&config()const override{return c_;}
 std::vector<Hit>search(const float*q,uint32_t k)override{
 validate_query(c_,q,k);std::lock_guard lock(mutex_);uint32_t n=c_.count;
        if(scorer) scorer->prepare(q);
        if(++epoch==0) { std::fill(seen.begin(),seen.end(),0); ++epoch; }
        pool.clear();
        auto add=[&](uint32_t id) {
            if(seen[id]!=epoch) { seen[id]=epoch; pool.push_back({score(id,q),id,true}); }
        };
        add(g.entry);
        for(auto ptr=g.begin(g.entry);ptr!=g.end(g.entry) && pool.size()<L;++ptr) add(*ptr);
        for(uint32_t i=0;pool.size()<L && i<n;++i) add(uint32_t((uint64_t(g.entry)+i)%n));
        std::sort(pool.begin(),pool.end(),nearer);
        int pos=0;
        while(pos<int(L)) {
            int updated=L; Cand cur=pool[pos];
            if(cur.fresh) {
                pool[pos].fresh=false;
                for(auto ptr=g.begin(cur.id);ptr!=g.end(cur.id);++ptr) {
                    auto id=*ptr;
                    if(seen[id]==epoch) continue;
                    seen[id]=epoch; Cand c{score(id,q),id,true};
                    if(!nearer(c,pool.back())) continue;
                    auto it=std::lower_bound(pool.begin(),pool.end(),c,nearer);
                    int at=int(it-pool.begin()); pool.insert(it,c); pool.pop_back();
                    updated=std::min(updated,at);
                }
            }
            pos=updated<=pos ? updated : pos+1;
        }

 std::vector<Hit>hits;for(uint32_t i=0;i<k;++i)hits.push_back({pool[i].id,pool[i].dist});return hits;
 }
};
std::unique_ptr<Index>make_cagra(const Config&c){return std::make_unique<CagraBackend>(c);}
}
