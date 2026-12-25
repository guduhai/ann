#pragma once
#include "edge_index.hpp"
#include "vector_codec.hpp"
#include "update_log.hpp"
#include <vector>
#include <map>
#include <mutex>
namespace edge {
class DynamicIndex final:public Index {
 struct Record {std::vector<float> raw;std::vector<uint8_t> code;bool deleted=false;};
 Config c_;std::unique_ptr<Index> base_;VectorCodec codec_;
 std::vector<int64_t> base_ids_;std::vector<uint8_t> deleted_;
 std::map<int64_t,Record> delta_;
 int64_t next_id_=0;uint64_t live_=0;bool changed_=false,cleared_=false;
 std::unique_ptr<UpdateLog> wal_;JournalId journal_id_{};uint64_t applied_seq_=0;
 bool replaying_=false,failed_=false;
 mutable std::recursive_mutex mutex_;
 void healthy()const;void writable()const;
 void persist(uint32_t,const std::vector<uint8_t>&);
 uint64_t base_fingerprint()const;
 // WAL stores ID + raw floats. Snapshots also store a tombstone byte.
 size_t insert_bytes()const {return sizeof(int64_t)+sizeof(float)*c_.dimension;}
 size_t snapshot_row_bytes()const {return insert_bytes()+sizeof(uint8_t);}
 size_t record_bytes()const {return snapshot_row_bytes()+codec_.stride();}
 bool base_contains(int64_t)const;
public:
 explicit DynamicIndex(std::unique_ptr<Index>);
 const Config&config()const override{return c_;}
 uint64_t size()const override;
 uint64_t log_sequence()const;
 std::vector<int64_t> labels()const override;
 std::vector<Hit>search(const float*,uint32_t)override;
 std::vector<Hit>search_filtered(const float*,uint32_t,const Filter&)override;
 std::vector<int64_t>add(uint64_t,const float*,const int64_t* =nullptr)override;
 uint64_t remove(const Filter&)override;
 void clear()override;
 std::vector<uint8_t> snapshot()const;
 // Only used on a freshly loaded object. Validates before changing its state.
 void restore(const std::vector<uint8_t>&,bool journal_metadata=false);
 void attach_log(const std::string&,uint64_t limit=256ULL<<20);
};
}
