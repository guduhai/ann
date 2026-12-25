#include "common.hpp"
// CPU search on the frozen official graph; no full-precision reranking.
// Distances are supplied by ann_quantization; graph traversal is unchanged.
#include "native_search_scorer.hpp"
#include <efanna2e/distance.h>
#include <efanna2e/util.h>
#include <efanna2e/neighbor.h>

#include <boost/dynamic_bitset.hpp>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
constexpr uint32_t K = 10;

uint32_t parse_uint(const char *value, const char *label) {
    const std::string text(value);
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error(std::string("Invalid ") + label);
    unsigned long number = std::stoul(value);
    if (number > UINT32_MAX) throw std::runtime_error(std::string("Invalid ") + label);
    return static_cast<uint32_t>(number);
}

class Search {
 public:
    Search(const std::string &graph_path, const std::string &base_path,
           const std::string &kind, const std::string &prepared,
           const std::string &model, uint32_t width, uint32_t code_size, uint32_t dimension)
        : graph_file_(graph_path), width_(width), dimension_(dimension) {
        if (graph_file_.size() % 4 || graph_file_.size() < 12)
            throw std::runtime_error("Invalid NSG graph size");
        words_ = reinterpret_cast<const uint32_t *>(graph_file_.data());
        const size_t word_count = graph_file_.size() / 4;
        max_degree_ = words_[0];
        entry_ = words_[1];
        size_t scan = 2;
        count_ = 0;
        while (scan < word_count) {
            const uint32_t degree = words_[scan++];
            if (degree > max_degree_ || scan + degree > word_count)
                throw std::runtime_error("Invalid graph record");
            scan += degree;
            if (count_ == UINT32_MAX) throw std::runtime_error("Too many graph nodes");
            ++count_;
        }
        if (scan != word_count || count_ < K || width_ < K || width_ > count_ || width_ >= INT32_MAX)
            throw std::runtime_error("Invalid graph node count or W");
        if (!max_degree_ || max_degree_ > count_ || entry_ >= count_)
            throw std::runtime_error("Invalid NSG graph header");
        offsets_.resize(count_);
        degrees_.resize(count_);
        size_t cursor = 2;
        for (uint32_t node = 0; node < count_; ++node) {
            if (cursor >= word_count) throw std::runtime_error("Short NSG graph");
            uint32_t degree = words_[cursor++];
            if (degree > max_degree_ || cursor + degree > word_count)
                throw std::runtime_error("Invalid NSG degree");
            offsets_[node] = cursor;
            degrees_[node] = degree;
            for (uint32_t j = 0; j < degree; ++j)
                if (words_[cursor + j] >= count_)
                    throw std::runtime_error("NSG edge outside base range");
            cursor += degree;
        }
        if (cursor != word_count) throw std::runtime_error("Trailing NSG graph data");
        if (kind == "exact") {
            base_file_ = std::make_unique<ann_quantization::MappedFile>(base_path);
            if (base_file_->size() != static_cast<size_t>(count_) * (dimension_ + 1) * 4)
                throw std::runtime_error("Base count does not match graph");
            base_ = reinterpret_cast<const float *>(base_file_->data());
            for (uint32_t i = 0; i < count_; ++i)
                if (reinterpret_cast<const uint32_t *>(base_)[static_cast<size_t>(i) * (dimension_ + 1)] != dimension_)
                    throw std::runtime_error("Invalid fvecs dimension");
            norms_.resize(count_);
            for (uint32_t i = 0; i < count_; ++i)
                norms_[i] = edge::hardware::dot(vector(i), vector(i), dimension_);
        } else {
            scorer_ = std::make_unique<ann_quantization::SearchScorer>(kind, prepared, model, count_, code_size, dimension_);
        }
    }

    uint32_t count() const { return count_; }

    std::vector<edge::Hit> run(const float *query, uint32_t k, edge::QueryRandom& random) {
        if (scorer_) scorer_->prepare(query);
        auto score = [&](uint32_t id) {
            return scorer_ ? scorer_->score(id)
                           : norms_[id] - 2.0f * edge::hardware::dot(vector(id), query, dimension_);
        };

        std::vector<efanna2e::Neighbor> pool(width_ + 1);
        std::vector<uint32_t> initial(width_);
        boost::dynamic_bitset<> visited(count_, 0);
        uint32_t size = 0;
        const uint32_t entry_degree = degrees_[entry_];
        for (; size < width_ && size < entry_degree; ++size) {
            initial[size] = words_[offsets_[entry_] + size];
            visited[initial[size]] = true;
        }
        while (size < width_) {
            const uint32_t id = static_cast<uint32_t>(random.next()) % count_;
            if (visited[id]) continue;
            visited[id] = true;
            initial[size++] = id;
        }
        for (uint32_t i = 0; i < width_; ++i) {
            uint32_t id = initial[i];
            pool[i] = efanna2e::Neighbor(id, score(id), true);
        }
        std::sort(pool.begin(), pool.begin() + width_);

        int position = 0;
        while (position < static_cast<int>(width_)) {
            int updated = static_cast<int>(width_);
            if (pool[position].flag) {
                pool[position].flag = false;
                const uint32_t node = pool[position].id;
                for (uint32_t j = 0; j < degrees_[node]; ++j) {
                    uint32_t id = words_[offsets_[node] + j];
                    if (visited[id]) continue;
                    visited[id] = true;
                    float value = score(id);
                    if (value >= pool[width_ - 1].distance) continue;
                    int at = efanna2e::InsertIntoPool(
                        pool.data(), width_, efanna2e::Neighbor(id, value, true));
                    updated = std::min(updated, at);
                }
            }
            position = updated <= position ? updated : position + 1;
        }

        std::vector<edge::Hit> result;
        for(uint32_t i=0;i<k;++i) {
          float value=pool[i].distance;
          if(!scorer_) {value=0;const float*x=vector(pool[i].id);for(unsigned d=0;d<dimension_;++d){float t=x[d]-query[d];value+=t*t;}}
          result.push_back({pool[i].id,value});
        }
        return result;
    }

 private:
    const float *vector(uint32_t id) const {
        return base_ + static_cast<size_t>(id) * (dimension_ + 1) + 1;
    }

    ann_quantization::MappedFile graph_file_;
    std::unique_ptr<ann_quantization::MappedFile> base_file_;
    const uint32_t *words_ = nullptr;
    const float *base_ = nullptr;
    uint32_t width_, dimension_, count_ = 0, entry_ = 0, max_degree_ = 0;
    std::vector<size_t> offsets_;
    std::vector<uint32_t> degrees_;
    std::vector<float> norms_;
    efanna2e::DistanceFastL2 distance_;
    std::unique_ptr<ann_quantization::SearchScorer> scorer_;
};


}
namespace edge {
class NSGBackend final:public Index {
 Config c_; Search impl_; std::mutex mutex_;
public:
 explicit NSGBackend(const Config&c):c_(c),impl_(c.graph,c.base,c.kind,c.codes,c.model,c.width,c.code_size,c.dimension){if(impl_.count()!=c.count)throw std::invalid_argument("count mismatch");}
 const Config&config()const override{return c_;}
 std::vector<Hit> search(const float*q,uint32_t k)override{validate_query(c_,q,k);std::lock_guard lock(mutex_);QueryRandom random(c_.seed);return impl_.run(q,k,random);}
};
std::unique_ptr<Index> make_nsg(const Config&c){return std::make_unique<NSGBackend>(c);}
}
