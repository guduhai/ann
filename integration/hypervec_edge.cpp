#include "hypervec_edge.hpp"
#include "dynamic_index.hpp"
#include <persistence/index_io.h>
#include <utils/selector/id_selector.h>
#include <fstream>
#include <array>
#include <limits>
#include <cmath>
#include <unistd.h>
#include <fcntl.h>
#include <cerrno>
namespace fs=std::filesystem;
namespace edge {
namespace {
constexpr uint64_t Limit=16ULL<<30;
void put(hypervec::IOWriter*f,const void*p,size_t n){if((*f)(p,1,n)!=n)throw std::runtime_error("short archive write");}
void get(hypervec::IOReader*f,void*p,size_t n){if((*f)(p,1,n)!=n)throw std::runtime_error("truncated archive");}
template<class T>void put(hypervec::IOWriter*f,T v){put(f,&v,sizeof(v));}
template<class T>T get(hypervec::IOReader*f){T v;get(f,&v,sizeof(v));return v;}
void text(hypervec::IOWriter*f,const std::string&s){put<uint32_t>(f,s.size());put(f,s.data(),s.size());}
std::string text(hypervec::IOReader*f){auto n=get<uint32_t>(f);if(n>4096)throw std::runtime_error("invalid archive string");std::string s(n,'\0');get(f,s.data(),n);return s;}
fs::path temporary(){std::string pattern=(fs::temp_directory_path()/"ann-edge-XXXXXX").string();char*result=mkdtemp(pattern.data());if(!result)throw std::runtime_error("cannot create private temporary directory");return result;}
uint64_t hash(uint64_t h,const char*p,size_t n){for(size_t i=0;i<n;++i){h^=(unsigned char)p[i];h*=1099511628211ULL;}return h;}
const std::array<std::string,8>names={"graph.bin","base.bin","codes/codes.npy","model/scale.bin","model/mean.bin","model/basis.bin","model/codebooks.bin","model/centers.bin"};
std::array<std::string,8>files(const Config&c){std::array<std::string,8>a{};a[0]=c.graph;if(c.kind=="exact"){if(c.algorithm!="HNSW")a[1]=c.base;}else{a[2]=c.codes+"/codes.npy";if(c.kind=="int8"||c.kind=="local")a[3]=c.model+"/scale.bin";if(c.kind=="pca"){a[4]=c.model+"/mean.bin";a[5]=c.model+"/basis.bin";}if(c.kind=="pq")a[6]=c.model+"/codebooks.bin";if(c.kind=="local")a[7]=c.model+"/centers.bin";}return a;}
}
HypervecEdge::Temp::~Temp(){if(!path.empty()){std::error_code ec;fs::remove_all(path,ec);}}
HypervecEdge::HypervecEdge(const Config&c):hypervec::Index(c.dimension),backend_(load(c)){n_total=backend_->size();}
void HypervecEdge::Train(hypervec::idx_t,const float*){throw std::logic_error("load existing trained artifacts; online training is not supported");}
void HypervecEdge::Add(hypervec::idx_t n,const float*x){
 std::lock_guard lock(mutex_);if(n<0)throw std::invalid_argument("negative add count");if(!backend_)throw std::logic_error("index reset");backend_->add(n,x);n_total=backend_->size();
}
void HypervecEdge::AddWithIds(hypervec::idx_t n,const float*x,const hypervec::idx_t*ids){
 std::lock_guard lock(mutex_);if(n<0||(n&&!ids))throw std::invalid_argument("invalid explicit IDs");if(!backend_)throw std::logic_error("index reset");backend_->add(n,x,ids);n_total=backend_->size();
}
size_t HypervecEdge::RemoveIds(const hypervec::IDSelector&sel){
 std::lock_guard lock(mutex_);if(!backend_)return 0;auto removed=backend_->remove([&](int64_t id){return sel.IsMember(id);});n_total=backend_->size();return removed;
}
uint64_t HypervecEdge::LogSequence()const{std::lock_guard lock(mutex_);auto*d=dynamic_cast<const DynamicIndex*>(backend_.get());return d?d->log_sequence():0;}
std::vector<int64_t>HypervecEdge::LiveIds()const{std::lock_guard lock(mutex_);return backend_?backend_->labels():std::vector<int64_t>{};}
void HypervecEdge::EnableRecovery(const std::string&path,uint64_t limit){std::lock_guard lock(mutex_);auto*d=dynamic_cast<DynamicIndex*>(backend_.get());if(!d)throw std::logic_error("recovery requires dynamic index");d->attach_log(path,limit);n_total=d->size();}
void HypervecEdge::Reset(){std::lock_guard lock(mutex_);if(backend_&&backend_->config().enable_updates)backend_->clear();else{backend_.reset();temp_.reset();}n_total=0;}
uint32_t HypervecEdge::fourcc()const{return uint32_t('E')|(uint32_t('A')<<8)|(uint32_t('N')<<16)|(uint32_t('1')<<24);}
void HypervecEdge::Search(hypervec::idx_t n,const float*x,hypervec::idx_t k,float*ds,hypervec::idx_t*ids,const hypervec::SearchParameters*params)const{
 std::lock_guard lock(mutex_);
 if(n<0||k<=0||k>UINT32_MAX)throw std::invalid_argument("invalid n/k");if(!n)return;
 if(!x||!ds||!ids||uint64_t(n)>SIZE_MAX/uint64_t(k)/sizeof(hypervec::idx_t)||uint64_t(n)>SIZE_MAX/uint64_t(d)/sizeof(float))throw std::invalid_argument("invalid buffers/shape");
 if(params&&typeid(*params)!=typeid(hypervec::SearchParameters))throw std::invalid_argument("unsupported search parameter type");
 if(backend_&&uint64_t(k)>backend_->config().width)throw std::invalid_argument("k exceeds configured search width");
 for(hypervec::idx_t i=0;i<n;++i){for(int j=0;j<d;++j)if(!std::isfinite(x[i*d+j]))throw std::invalid_argument("nonfinite query");std::vector<Hit>hits;
 if(backend_){Filter accept;if(params&&params->sel)accept=[&](int64_t id){return params->sel->IsMember(id);};hits=backend_->search_filtered(x+i*d,k,accept);}
 hypervec::idx_t at=0;for(const auto&h:hits){if(params&&params->sel&&!params->sel->IsMember(h.id))continue;if(at==k)break;ids[i*k+at]=h.id;ds[i*k+at]=h.distance;++at;}while(at<k){ids[i*k+at]=-1;ds[i*k+at]=std::numeric_limits<float>::infinity();++at;}}
}
void HypervecEdge::write_body(hypervec::IOWriter*f)const{
 std::lock_guard lock(mutex_);
 if(!backend_)throw std::logic_error("cannot save reset index");const auto&c=backend_->config();put<uint32_t>(f,3);text(f,c.algorithm);text(f,c.kind);for(auto v:{c.dimension,c.count,c.width,c.code_size,c.seed})put<uint32_t>(f,v);
 auto paths=files(c);std::array<char,65536>buf;uint64_t total=0;
 for(const auto&path:paths){uint64_t size=path.empty()?0:fs::file_size(path);if(size>Limit-total)throw std::runtime_error("archive too large");total+=size;put(f,size);uint64_t h=14695981039346656037ULL;
 if(size){std::ifstream in(path,std::ios::binary);for(uint64_t left=size;left;){auto n=std::min<uint64_t>(left,buf.size());if(!in.read(buf.data(),n))throw std::runtime_error("short source file");put(f,buf.data(),n);h=hash(h,buf.data(),n);left-=n;}}put(f,h);}
 put<uint8_t>(f,c.enable_updates);put<uint64_t>(f,c.max_delta_bytes);
 std::vector<uint8_t> state;if(auto*d=dynamic_cast<const DynamicIndex*>(backend_.get()))state=d->snapshot();
 put<uint64_t>(f,state.size());if(!state.empty())put(f,state.data(),state.size());
 put<uint64_t>(f,hash(14695981039346656037ULL,reinterpret_cast<const char*>(state.data()),state.size()));
}
HypervecEdge*HypervecEdge::read_body(hypervec::IOReader*f){
 auto version=get<uint32_t>(f);if(version!=1&&version!=2&&version!=3)throw std::runtime_error("unsupported edge archive version");Config c;c.algorithm=text(f);c.kind=text(f);c.dimension=get<uint32_t>(f);c.count=get<uint32_t>(f);c.width=get<uint32_t>(f);c.code_size=get<uint32_t>(f);c.seed=get<uint32_t>(f);
 auto tmp=std::make_unique<Temp>();tmp->path=temporary();std::array<char,65536>buf;uint64_t total=0;
 for(const auto&name:names){auto size=get<uint64_t>(f);if(size>Limit-total)throw std::runtime_error("archive too large");total+=size;uint64_t h=14695981039346656037ULL;if(size){auto path=tmp->path/name;fs::create_directories(path.parent_path());std::ofstream out(path,std::ios::binary);for(uint64_t left=size;left;){auto n=std::min<uint64_t>(left,buf.size());get(f,buf.data(),n);out.write(buf.data(),n);if(!out)throw std::runtime_error("archive extraction failed");h=hash(h,buf.data(),n);left-=n;}}if(get<uint64_t>(f)!=h)throw std::runtime_error("archive checksum mismatch");}
 c.graph=(tmp->path/names[0]).string();c.base=(tmp->path/names[1]).string();c.codes=(tmp->path/"codes").string();c.model=(tmp->path/"model").string();std::vector<uint8_t> state;
 if(version>=2){auto enabled=get<uint8_t>(f);if(enabled>1)throw std::runtime_error("invalid updates flag");c.enable_updates=enabled;c.max_delta_bytes=get<uint64_t>(f);auto size=get<uint64_t>(f);
  if(!c.max_delta_bytes||c.max_delta_bytes>(1ULL<<30)||size>uint64_t(c.count)*8+c.max_delta_bytes+64||size>Limit-total||(!enabled&&size))throw std::runtime_error("invalid dynamic snapshot size");
  state.resize(size);if(size)get(f,state.data(),size);if(get<uint64_t>(f)!=hash(14695981039346656037ULL,reinterpret_cast<const char*>(state.data()),state.size()))throw std::runtime_error("dynamic checksum mismatch");
 }
 auto result=std::make_unique<HypervecEdge>(c);result->temp_=std::move(tmp);
 if(version>=2&&c.enable_updates){dynamic_cast<DynamicIndex*>(result->backend_.get())->restore(state,version>=3);result->n_total=result->backend_->size();}
 return result.release();
}
void save(const hypervec::Index&index,const std::string&path){
 std::unique_lock<std::recursive_mutex> lock;if(auto*e=dynamic_cast<const HypervecEdge*>(&index))lock=std::unique_lock<std::recursive_mutex>(e->mutex_);
 if(fs::exists(path))throw std::invalid_argument("destination exists");auto parent=fs::absolute(path).parent_path();std::string pattern=(parent/".edge-save-XXXXXX").string();int fd=mkstemp(pattern.data());if(fd<0)throw std::runtime_error("cannot create snapshot");close(fd);
 try{
  edge::WriteIndex(&index,pattern.c_str());wal_test_point("snapshot_after_write");
  fd=open(pattern.c_str(),O_RDONLY|O_CLOEXEC);if(fd<0)throw std::runtime_error("cannot reopen snapshot");int rc;do{rc=fsync(fd);}while(rc&&errno==EINTR);close(fd);if(rc)throw std::runtime_error("snapshot fsync failed");wal_test_point("snapshot_after_sync");
  if(::link(pattern.c_str(),path.c_str()))throw std::runtime_error("cannot publish snapshot");wal_test_point("snapshot_after_publish");fs::remove(pattern);sync_directory(parent.string());wal_test_point("snapshot_after_dirsync");
 }catch(...){std::error_code ec;fs::remove(pattern,ec);throw;}
}
std::unique_ptr<HypervecEdge>load_recover(const std::string&snapshot,const std::string&wal,uint64_t limit){
 std::unique_ptr<hypervec::Index> base(edge::ReadIndex(snapshot.c_str()));auto*edge=dynamic_cast<HypervecEdge*>(base.get());if(!edge)throw std::invalid_argument("snapshot is not an edge index");edge->EnableRecovery(wal,limit);base.release();return std::unique_ptr<HypervecEdge>(edge);
}
}
