#pragma once
#include "edge_index.hpp"
#include "hardware_distance.hpp"
#include <mutex>
#include <array>
#include <cmath>
#include <stdexcept>
namespace edge {
// Private generator matching the glibc TYPE_3 sequence used by the WSL
// baseline. Never touches the host application's process-global rand state.
class QueryRandom {
 std::array<uint32_t,31> state_{};unsigned front_=3,rear_=0;
public:
 explicit QueryRandom(uint32_t seed){if(!seed)seed=1;int64_t word=static_cast<int32_t>(seed);state_[0]=seed;for(unsigned i=1;i<31;++i){int64_t hi=word/127773,lo=word%127773;word=16807*lo-2836*hi;if(word<0)word+=2147483647;state_[i]=static_cast<uint32_t>(word);}for(int i=0;i<310;++i)next();}
 uint32_t next(){uint32_t value=state_[front_]+state_[rear_];state_[front_]=value;front_=(front_+1)%31;rear_=(rear_+1)%31;return (value>>1)&0x7fffffff;}
};
inline void validate_query(const Config&c,const float*q,uint32_t k){if(!q||!k||k>c.width)throw std::invalid_argument("require query and 0 < k <= search width");for(uint32_t j=0;j<c.dimension;++j)if(!std::isfinite(q[j]))throw std::invalid_argument("non-finite query");}
}
