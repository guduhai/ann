#include "update_log.hpp"
#include <filesystem>
#include <cstring>
#include <stdexcept>
#include <system_error>
#include <limits>
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#include <sys/file.h>
#include <sys/stat.h>
namespace edge {
namespace {
thread_local std::function<void(const char*)> test_hook;
constexpr uint64_t HeaderMagic=0x314c415745474445ULL;
constexpr uint32_t RecordMagic=0x31525055;
constexpr size_t HeaderSize=56,RecordHeader=32;
constexpr uint64_t MaxRecord=1ULL<<30;
void error(const char*what){throw std::system_error(errno,std::generic_category(),what);}
void write_all(int fd,const uint8_t*p,size_t n){while(n){auto w=::write(fd,p,n);if(w<0&&errno==EINTR)continue;if(w<=0){if(!w)errno=EIO;error("WAL write");}p+=w;n-=w;}}
void read_at(int fd,void*p,size_t n,uint64_t at){auto*out=static_cast<uint8_t*>(p);while(n){auto r=pread(fd,out,n,at);if(r<0&&errno==EINTR)continue;if(r<=0)throw std::runtime_error("short WAL read");out+=r;n-=r;at+=r;}}
void sync(int fd){while(fdatasync(fd)){if(errno==EINTR)continue;error("WAL fdatasync");}}
template<class T>void set(std::vector<uint8_t>&v,size_t at,T x){std::memcpy(v.data()+at,&x,sizeof(x));}
template<class T>T get(const uint8_t*p,size_t at){T v;std::memcpy(&v,p+at,sizeof(v));return v;}
bool empty_id(const JournalId&id){return id==JournalId{};}
}
uint64_t log_hash(const void*p,size_t n,uint64_t h){auto*b=static_cast<const uint8_t*>(p);for(size_t i=0;i<n;++i){h^=b[i];h*=1099511628211ULL;}return h;}
void set_wal_test_hook(std::function<void(const char*)>hook){test_hook=std::move(hook);}
void wal_test_point(const char*point){if(test_hook)test_hook(point);}
void sync_directory(const std::string&path){int fd=open(path.c_str(),O_RDONLY|O_DIRECTORY|O_CLOEXEC);if(fd<0)error("open directory for fsync");int rc;do{rc=fsync(fd);}while(rc&&errno==EINTR);int saved=errno;close(fd);if(rc){errno=saved;error("directory fsync");}}
UpdateLog::UpdateLog(const std::string&path,uint64_t base_hash,uint64_t initial_hash,const JournalId&checkpoint_id,uint64_t checkpoint_seq,uint64_t limit):limit_(limit){
 if(limit<HeaderSize||limit>(16ULL<<30))throw std::invalid_argument("WAL budget must be 56 bytes..16GiB");
 auto parent=std::filesystem::absolute(path).parent_path();
 try{
  fd_=open(path.c_str(),O_RDWR|O_CLOEXEC|O_NOFOLLOW);
  if(fd_<0&&errno==ENOENT){
   if(!empty_id(checkpoint_id)||checkpoint_seq)throw std::runtime_error("checkpoint WAL missing; refusing to create a replacement");
   std::string tmp=(parent/".edge-wal-XXXXXX").string();int fresh=mkstemp(tmp.data());if(fresh<0)error("create WAL temporary");
   try{
    // Keep the lock through publication, avoiding a second process taking the new file.
    if(fcntl(fresh,F_SETFD,FD_CLOEXEC))error("set WAL close-on-exec");
    if(flock(fresh,LOCK_EX|LOCK_NB))error("lock new WAL");
    JournalId id{};int random=open("/dev/urandom",O_RDONLY|O_CLOEXEC);if(random<0)error("open random");
    try{size_t got=0;while(got<id.size()){auto n=::read(random,id.data()+got,id.size()-got);if(n<0&&errno==EINTR)continue;if(n<=0)error("read random");got+=n;}}catch(...){close(random);throw;}close(random);
    std::vector<uint8_t> header(HeaderSize);set(header,0,HeaderMagic);set<uint32_t>(header,8,1);set<uint32_t>(header,12,HeaderSize);std::memcpy(header.data()+16,id.data(),16);set(header,32,base_hash);set(header,40,initial_hash);set(header,48,log_hash(header.data(),48));
    write_all(fresh,header.data(),header.size());sync(fresh);
    if(link(tmp.c_str(),path.c_str()))error("publish WAL (path already exists or link failed)");
    if(unlink(tmp.c_str()))error("unlink WAL temporary");sync_directory(parent.string());fd_=fresh;fresh=-1;
   }catch(...){if(fresh>=0)close(fresh);unlink(tmp.c_str());throw;}
  }else if(fd_<0)error("open WAL");
  if(flock(fd_,LOCK_EX|LOCK_NB))error("WAL already in use");
  struct stat st{};if(fstat(fd_,&st))error("stat WAL");if(!S_ISREG(st.st_mode)||st.st_size<HeaderSize)throw std::runtime_error("invalid or incomplete WAL header");
  std::vector<uint8_t> header(HeaderSize);read_at(fd_,header.data(),header.size(),0);
  if(get<uint64_t>(header.data(),0)!=HeaderMagic||get<uint32_t>(header.data(),8)!=1||get<uint32_t>(header.data(),12)!=HeaderSize||get<uint64_t>(header.data(),48)!=log_hash(header.data(),48)||get<uint64_t>(header.data(),32)!=base_hash)throw std::runtime_error("WAL header checksum/version/base mismatch");
  std::memcpy(id_.data(),header.data()+16,16);if(empty_id(id_))throw std::runtime_error("invalid WAL identity");
  if(empty_id(checkpoint_id)){if(checkpoint_seq||get<uint64_t>(header.data(),40)!=initial_hash)throw std::runtime_error("WAL initial state mismatch; use its original base or checkpoint");}
  else if(checkpoint_id!=id_)throw std::runtime_error("checkpoint belongs to another WAL");
  bytes_=st.st_size;if(bytes_>limit_)throw std::length_error("existing WAL exceeds configured budget");
 }catch(...){if(fd_>=0){close(fd_);fd_=-1;}throw;}
}
UpdateLog::~UpdateLog(){if(fd_>=0)close(fd_);}
void UpdateLog::replay(uint64_t after,const std::function<void(uint32_t,uint64_t,const std::vector<uint8_t>&)>&apply){
 uint64_t at=HeaderSize,seq=0;
 while(at<bytes_){
  if(bytes_-at<RecordHeader)break;uint8_t h[RecordHeader];read_at(fd_,h,sizeof(h),at);
  uint32_t magic=get<uint32_t>(h,0),op=get<uint32_t>(h,4);uint64_t next=get<uint64_t>(h,8),size=get<uint64_t>(h,16),sum=get<uint64_t>(h,24);
  // Header checksum is stored separately, so corrupted lengths cannot masquerade as torn tails.
  if(magic!=RecordMagic||op<Insert||op>Reset||next!=seq+1||size>MaxRecord)throw std::runtime_error("invalid WAL record header/sequence");
  if(bytes_-at-RecordHeader<8)break;uint64_t header_sum;read_at(fd_,&header_sum,8,at+RecordHeader);
  if(header_sum!=log_hash(h,RecordHeader))throw std::runtime_error("WAL record header checksum mismatch");
  if(size>bytes_-at-RecordHeader-8)break;
  std::vector<uint8_t> payload(size);if(size)read_at(fd_,payload.data(),size,at+RecordHeader+8);
  if(sum!=log_hash(payload.data(),payload.size()))throw std::runtime_error("WAL payload corruption; refusing silent data loss");
  if(next>after)apply(op,next,payload);seq=next;at+=RecordHeader+8+size;
 }
 if(seq<after)throw std::runtime_error("WAL shorter than checkpoint sequence");
 if(at!=bytes_){if(ftruncate(fd_,at))error("truncate incomplete WAL tail");bytes_=at;}
 // Complete records from an unacknowledged process crash become durable before exposure.
 sync(fd_);
 if(lseek(fd_,bytes_,SEEK_SET)<0)error("seek WAL append");last_=seq;
}
uint64_t UpdateLog::append(uint32_t op,const std::vector<uint8_t>&payload){
 if(broken_)throw std::runtime_error("WAL writer failed; reopen and recover before continuing");
 if(op<Insert||op>Reset||payload.size()>MaxRecord||last_==UINT64_MAX)throw std::invalid_argument("invalid WAL append");
 uint64_t size=RecordHeader+8+payload.size();if(size>limit_-bytes_)throw std::length_error("WAL budget reached; increase budget or perform managed checkpoint migration");
 std::vector<uint8_t> frame(size);set(frame,0,RecordMagic);set(frame,4,op);set(frame,8,last_+1);set<uint64_t>(frame,16,payload.size());set(frame,24,log_hash(payload.data(),payload.size()));set(frame,32,log_hash(frame.data(),RecordHeader));if(!payload.empty())std::memcpy(frame.data()+40,payload.data(),payload.size());
 try{
  wal_test_point("before_append");
  if(test_hook){size_t half=frame.size()/2;write_all(fd_,frame.data(),half);wal_test_point("after_partial_record");write_all(fd_,frame.data()+half,frame.size()-half);}else write_all(fd_,frame.data(),frame.size());
  wal_test_point("after_record_write");sync(fd_);wal_test_point("after_log_sync");
  bytes_+=size;return ++last_;
 }catch(...){broken_=true;throw;}
}
}
