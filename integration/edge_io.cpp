
#include "hypervec_edge.hpp"
#include <memory>
#include <stdexcept>
#include <limits>
namespace edge {
namespace {
template<class T>T get(hypervec::IOReader*f){if(!f)throw std::invalid_argument("null reader");T v;if((*f)(&v,sizeof(v),1)!=1)throw std::runtime_error("short edge header");return v;}
template<class T>void put(hypervec::IOWriter*f,T v){if(!f)throw std::invalid_argument("null writer");if((*f)(&v,sizeof(v),1)!=1)throw std::runtime_error("short edge write");}
}
void WriteIndex(const hypervec::Index*i,hypervec::IOWriter*f,int flags){
 if(flags||!i||!f)throw std::invalid_argument("edge write arguments/flags");
 auto*edge=dynamic_cast<const HypervecEdge*>(i);if(!edge)throw std::invalid_argument("edge writer requires HypervecEdge");
 // Recursive guard covers header and body atomically with respect to mutations.
 std::lock_guard guard(edge->mutex_);
 put(f,i->fourcc());put(f,i->d);put(f,i->n_total);put<hypervec::idx_t>(f,1<<20);put<hypervec::idx_t>(f,1<<20);put(f,i->is_trained);put<int>(f,i->metric_type);
 if(i->metric_type!=hypervec::kMetricL2)throw std::invalid_argument("edge supports L2 only");
 i->write_body(f);
}
void WriteIndex(const hypervec::Index*i,const char*path,int flags){if(!path)throw std::invalid_argument("null path");hypervec::FileIOWriter f(path);edge::WriteIndex(i,&f,flags);}
void WriteIndex(const hypervec::Index*i,FILE*file,int flags){if(!file)throw std::invalid_argument("null file");hypervec::FileIOWriter f(file);edge::WriteIndex(i,&f,flags);}
HypervecEdge* ReadIndex(hypervec::IOReader*f,int flags){
 if(flags)throw std::invalid_argument("edge IO flags unsupported");
 if(get<uint32_t>(f)!=0x314e4145)throw std::runtime_error("not an EAN1 snapshot; use HyperVector reader for native indexes");
 int d=get<int>(f);auto n=get<hypervec::idx_t>(f);get<hypervec::idx_t>(f);get<hypervec::idx_t>(f);bool trained=get<bool>(f);int metric=get<int>(f);
 if(d<=0||uint32_t(d)>max_dimension||n<0||!trained||metric!=hypervec::kMetricL2)throw std::runtime_error("invalid edge header");
 std::unique_ptr<HypervecEdge> idx(HypervecEdge::read_body(f));
 if(idx->d!=d||idx->n_total!=n)throw std::runtime_error("edge header mismatch");return idx.release();
}
HypervecEdge* ReadIndex(const char*path,int flags){if(!path)throw std::invalid_argument("null path");hypervec::FileIOReader f(path);return edge::ReadIndex(&f,flags);}
HypervecEdge* ReadIndex(FILE*file,int flags){if(!file)throw std::invalid_argument("null file");hypervec::FileIOReader f(file);return edge::ReadIndex(&f,flags);}
}
