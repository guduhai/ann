#pragma once
#include "edge_index.hpp"
#include <index/index.h>
#include <persistence/io.h>
#include <filesystem>
#include <mutex>
namespace edge {
class HypervecEdge final:public hypervec::Index {
 mutable std::recursive_mutex mutex_;
 friend void WriteIndex(const hypervec::Index*,hypervec::IOWriter*,int);
 friend void save(const hypervec::Index&,const std::string&);
 struct Temp { std::filesystem::path path; ~Temp(); };
 std::unique_ptr<Temp> temp_;
 std::unique_ptr<edge::Index> backend_;
public:
 explicit HypervecEdge(const Config&);
 void Train(hypervec::idx_t,const float*)override;
 void Add(hypervec::idx_t,const float*)override;
 void AddWithIds(hypervec::idx_t,const float*,const hypervec::idx_t*)override;
 size_t RemoveIds(const hypervec::IDSelector&)override;
 std::vector<int64_t> LiveIds()const;
 uint64_t LogSequence()const;
 void EnableRecovery(const std::string&wal_path,uint64_t max_bytes=256ULL<<20);
 void Reset()override;
 uint32_t fourcc()const override;
 void write_body(hypervec::IOWriter*)const override;
 void Search(hypervec::idx_t,const float*,hypervec::idx_t,float*,hypervec::idx_t*,const hypervec::SearchParameters* =nullptr)const override;
 static HypervecEdge* read_body(hypervec::IOReader*);
};
void save(const hypervec::Index&,const std::string&);
std::unique_ptr<HypervecEdge> load_recover(const std::string&snapshot,const std::string&wal,uint64_t max_bytes=256ULL<<20);
// EAN1 persistence belongs to this adapter, never overrides hypervec IO symbols.
void WriteIndex(const hypervec::Index*,hypervec::IOWriter*,int flags=0);
void WriteIndex(const hypervec::Index*,const char*,int flags=0);
void WriteIndex(const hypervec::Index*,FILE*,int flags=0);
HypervecEdge* ReadIndex(hypervec::IOReader*,int flags=0);
HypervecEdge* ReadIndex(const char*,int flags=0);
HypervecEdge* ReadIndex(FILE*,int flags=0);

}
