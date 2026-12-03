#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>
namespace edge {
using JournalId=std::array<uint8_t,16>;
uint64_t log_hash(const void*,size_t,uint64_t seed=14695981039346656037ULL);
void sync_directory(const std::string&);
// Test-only injection; no hook installed in normal applications. Not SDK API.
void set_wal_test_hook(std::function<void(const char*)>);
void wal_test_point(const char*);
class UpdateLog {
 int fd_=-1;uint64_t last_=0,bytes_=0,limit_;bool broken_=false;
 JournalId id_{};
public:
 enum Operation:uint32_t { Insert=1,Erase=2,Reset=3 };
 UpdateLog(const std::string&path,uint64_t base_hash,uint64_t initial_hash,
           const JournalId&checkpoint_id,uint64_t checkpoint_seq,uint64_t limit);
 ~UpdateLog();
 UpdateLog(const UpdateLog&)=delete;UpdateLog&operator=(const UpdateLog&)=delete;
 const JournalId&id()const{return id_;}
 uint64_t sequence()const{return last_;}
 bool broken()const{return broken_;}
 void replay(uint64_t after,const std::function<void(uint32_t,uint64_t,const std::vector<uint8_t>&)>&);
 uint64_t append(uint32_t,const std::vector<uint8_t>&);
};
}
