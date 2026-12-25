#include "common.hpp"
// CPU search on the frozen official graph; no full-precision reranking.
// Distances are supplied by ann_quantization; graph traversal is unchanged.
#include <hnswlib/hnswlib.h>
#include "native_search_scorer.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <vector>

using Index = hnswlib::HierarchicalNSW<float>;
struct Context {
    ann_quantization::SearchScorer *scorer = nullptr;
    const Index *index = nullptr;
    bool compact = false;
    uint64_t calls = 0;
};

float score_code(const void *, const void *stored, const void *opaque) {
    auto &context = *static_cast<Context *>(const_cast<void *>(opaque));
    uint32_t id;
    if (context.compact) {
        std::memcpy(&id, stored, sizeof(id));
    } else {
        const char *first = context.index->data_level0_memory_ + context.index->offsetData_;
        ptrdiff_t offset = static_cast<const char *>(stored) - first;
        if (offset < 0 || offset % context.index->size_data_per_element_)
            throw std::runtime_error("Invalid original HNSW vector pointer");
        id = static_cast<uint32_t>(offset / context.index->size_data_per_element_);
    }
    ++context.calls;
    return context.scorer->score(id);
}

class CodeIdSpace : public hnswlib::SpaceInterface<float> {
    Context &context_;
 public:
    explicit CodeIdSpace(Context &context) : context_(context) {}
    size_t get_data_size() override { return sizeof(uint32_t); }
    hnswlib::DISTFUNC<float> get_dist_func() override { return score_code; }
    void *get_dist_func_param() override { return &context_; }
};


namespace edge {
class HnswBackend final:public edge::Index {
 Config c_;std::unique_ptr<ann_quantization::SearchScorer>scorer_;Context context_;
 hnswlib::L2Space space_{c_.dimension};CodeIdSpace code_space_{context_};std::unique_ptr<::Index>index_;std::mutex mutex_;
public:
 explicit HnswBackend(const Config&c):c_(c){bool compact=c.kind!="exact";context_.compact=compact;
 index_=std::make_unique<::Index>(compact?static_cast<hnswlib::SpaceInterface<float>*>(&code_space_):&space_,c.graph);
 if(index_->getCurrentElementCount()!=c.count||index_->num_deleted_||index_->label_offset_-index_->offsetData_!=(compact?sizeof(uint32_t):sizeof(float)*c.dimension))throw std::invalid_argument("HNSW shape/payload mismatch");
 context_.index=index_.get();if(compact){scorer_=std::make_unique<ann_quantization::SearchScorer>(c.kind,c.codes,c.model,c.count,c.code_size,c.dimension);context_.scorer=scorer_.get();for(uint32_t i=0;i<c.count;++i){uint32_t id;std::memcpy(&id,index_->getDataByInternalId(i),4);if(id!=i)throw std::invalid_argument("compact code ID mismatch");}}
 if (!compact) {
  // hnswlib passes this instance's L2Space::dim_ as the distance parameter.
  index_->fstdistfunc_=[](const void* a, const void* b, const void* param) {
   return edge::hardware::l2(a, static_cast<const float*>(b), *static_cast<const size_t*>(param));
  };
 }
 index_->setEf(c.width);
 }
 std::vector<int64_t> labels()const override {
 std::vector<int64_t> ids;ids.reserve(c_.count);
 for(uint32_t i=0;i<c_.count;++i){auto id=index_->getExternalLabel(i);if(id>=uint64_t(INT64_MAX))throw std::invalid_argument("HNSW label outside supported ID range");ids.push_back(int64_t(id));}return ids;
 }
 const Config&config()const override{return c_;}
 std::vector<Hit>search(const float*q,uint32_t k)override{validate_query(c_,q,k);std::lock_guard lock(mutex_);if(scorer_)scorer_->prepare(q);auto found=index_->searchKnn(q,k);std::vector<Hit>hits(found.size());for(size_t i=hits.size();i>0;--i){hits[i-1]={(int64_t)found.top().second,found.top().first};found.pop();}return hits;}
};
std::unique_ptr<edge::Index>make_hnsw(const Config&c){return std::make_unique<HnswBackend>(c);}
}
