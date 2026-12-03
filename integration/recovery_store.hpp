#pragma once
#include "hypervec_edge.hpp"
namespace edge {
struct CheckpointRecovery {
 std::unique_ptr<HypervecEdge> index;
 uint64_t generation=0;
 std::string snapshot;
 std::vector<std::string> warnings;
};
// Directory must already exist. Keeps two metadata slots and immutable snapshots.
uint64_t checkpoint(const HypervecEdge&,const std::string&directory);
CheckpointRecovery recover_checkpoint(const std::string&directory,const std::string&wal,uint64_t max_wal_bytes=256ULL<<20);
}
