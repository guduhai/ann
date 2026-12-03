#include "recovery_store.hpp"
#include "update_log.hpp"
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <array>
#include <cstring>
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
namespace edge {
namespace fs=std::filesystem;
namespace {
constexpr uint64_t Magic=0x3154454d45474445ULL;
struct Descriptor {int fd;explicit Descriptor(int f):fd(f){if(fd<0)throw std::runtime_error("cannot open checkpoint file");}~Descriptor(){close(fd);}Descriptor(const Descriptor&)=delete;};
struct Meta{uint64_t generation=0;std::string name;uint64_t size=0,hash=0;};
uint64_t file_hash(const fs::path&path){std::ifstream f(path,std::ios::binary);if(!f)throw std::runtime_error("checkpoint snapshot missing");std::array<char,65536> b;uint64_t h=14695981039346656037ULL;while(f){f.read(b.data(),b.size());h=log_hash(b.data(),f.gcount(),h);}if(!f.eof())throw std::runtime_error("checkpoint snapshot read failed");return h;}
template<class T>T get(const uint8_t*p,size_t n){T v;std::memcpy(&v,p+n,sizeof(v));return v;}
template<class T>void set(uint8_t*p,size_t n,T v){std::memcpy(p+n,&v,sizeof(v));}
Meta read_meta(const fs::path&dir,int slot){
 auto path=dir/("checkpoint."+std::to_string(slot)+".meta");std::ifstream f(path,std::ios::binary|std::ios::ate);if(!f||f.tellg()!=168)throw std::runtime_error("metadata missing/invalid size");f.seekg(0);std::array<uint8_t,168>b{};if(!f.read((char*)b.data(),b.size()))throw std::runtime_error("metadata read failed");
 if(get<uint64_t>(b.data(),0)!=Magic||get<uint64_t>(b.data(),160)!=log_hash(b.data(),160))throw std::runtime_error("metadata checksum mismatch");
 Meta m;m.generation=get<uint64_t>(b.data(),8);size_t len=strnlen((char*)b.data()+16,128);if(!m.generation||len==128)throw std::runtime_error("metadata generation/name invalid");m.name=std::string((char*)b.data()+16,len);
 if(m.name.find("snapshot-")!=0||m.name.find('/')!=std::string::npos||m.name.find('\\')!=std::string::npos||m.name.find("..")!=std::string::npos)throw std::runtime_error("unsafe checkpoint name");
 m.size=get<uint64_t>(b.data(),144);m.hash=get<uint64_t>(b.data(),152);
 if(!fs::is_regular_file(dir/m.name)||fs::is_symlink(dir/m.name)||fs::file_size(dir/m.name)!=m.size||file_hash(dir/m.name)!=m.hash)throw std::runtime_error("snapshot checksum/size mismatch");return m;
}
std::vector<Meta> candidates(const fs::path&dir,std::vector<std::string>&warnings){std::vector<Meta> result;for(int slot=0;slot<2;++slot){auto file=dir/("checkpoint."+std::to_string(slot)+".meta");if(!fs::exists(file))continue;try{result.push_back(read_meta(dir,slot));}catch(const std::exception&e){warnings.push_back("slot "+std::to_string(slot)+": "+e.what());}}std::sort(result.begin(),result.end(),[](const Meta&a,const Meta&b){return a.generation>b.generation;});return result;}
void lock_directory(int fd,int mode){if(flock(fd,mode|LOCK_NB))throw std::runtime_error("checkpoint store busy");}
}
uint64_t checkpoint(const HypervecEdge&index,const std::string&directory){
 fs::path dir=fs::absolute(directory);Descriptor lock(open((dir/".checkpoint.lock").c_str(),O_RDWR|O_CREAT|O_CLOEXEC|O_NOFOLLOW,0600));lock_directory(lock.fd,LOCK_EX);
 std::vector<std::string>warnings;auto old=candidates(dir,warnings);if(old.empty()&&!warnings.empty())throw std::runtime_error("no valid metadata slot; refusing to overwrite damaged store");uint64_t generation=old.empty()?1:old.front().generation+1;if(!generation)throw std::overflow_error("checkpoint generation exhausted");
 std::string reserve=(dir/"snapshot-XXXXXX").string();{Descriptor temporary(mkstemp(reserve.data()));}fs::remove(reserve);fs::path snapshot=reserve+".hypervec";
 save(index,snapshot.string());Meta m{generation,snapshot.filename().string(),fs::file_size(snapshot),file_hash(snapshot)};if(m.name.size()>=128)throw std::runtime_error("snapshot filename too long");
 std::array<uint8_t,168>b{};set(b.data(),0,Magic);set(b.data(),8,m.generation);std::memcpy(b.data()+16,m.name.data(),m.name.size());set(b.data(),144,m.size);set(b.data(),152,m.hash);set(b.data(),160,log_hash(b.data(),160));
 std::string tmp=(dir/".checkpoint-meta-XXXXXX").string();
 try{
  {Descriptor output(mkstemp(tmp.data()));size_t at=0;while(at<b.size()){auto n=write(output.fd,b.data()+at,b.size()-at);if(n<0&&errno==EINTR)continue;if(n<=0)throw std::runtime_error("metadata write failed");at+=n;}
   wal_test_point("metadata_after_write");int rc;do{rc=fsync(output.fd);}while(rc&&errno==EINTR);if(rc)throw std::runtime_error("metadata sync failed");}
  wal_test_point("metadata_before_switch");auto slot=dir/("checkpoint."+std::to_string(generation%2)+".meta");if(rename(tmp.c_str(),slot.c_str()))throw std::runtime_error("metadata switch failed");wal_test_point("metadata_after_switch");sync_directory(dir.string());wal_test_point("metadata_after_dirsync");
 }catch(...){std::error_code ec;fs::remove(tmp,ec);throw;}
 return generation;
}
CheckpointRecovery recover_checkpoint(const std::string&directory,const std::string&wal,uint64_t limit){
 fs::path dir=fs::absolute(directory);Descriptor lock(open((dir/".checkpoint.lock").c_str(),O_RDWR|O_CREAT|O_CLOEXEC|O_NOFOLLOW,0600));lock_directory(lock.fd,LOCK_SH);
 CheckpointRecovery result;auto entries=candidates(dir,result.warnings);if(entries.empty())throw std::runtime_error("neither checkpoint metadata slot is usable");
 // A valid snapshot with a wrong/missing/corrupt WAL is an error, not an excuse to silently fall back.
 const auto&m=entries.front();result.index=load_recover((dir/m.name).string(),wal,limit);result.generation=m.generation;result.snapshot=m.name;return result;
}
}
