#pragma once
#include "edge_index.hpp"
namespace ann_quantization {class SearchScorer;}
namespace edge {
class VectorCodec {
 Config c_; std::unique_ptr<ann_quantization::SearchScorer> scorer_;
 std::vector<float> scale_,mean_,basis_,books_,centers_;
 const float* query_=nullptr;
public:
 explicit VectorCodec(const Config&);~VectorCodec();
 size_t stride()const;
 std::vector<uint8_t> encode(const float*)const;
 void prepare(const float*);
 float score(const uint8_t*)const;
};
}
