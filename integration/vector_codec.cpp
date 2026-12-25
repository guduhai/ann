#include "vector_codec.hpp"
#include "hardware_distance.hpp"
#include "native_search_scorer.hpp"
#include <fstream>
#include <cmath>
#include <cstring>
#include <limits>
namespace edge {
namespace {
std::vector<float> read_model(const std::string&path,size_t n){
 std::ifstream in(path,std::ios::binary|std::ios::ate);
 if(!in||in.tellg()!=std::streamoff(n*4))throw std::invalid_argument("wrong model size: "+path);
 in.seekg(0);std::vector<float> v(n);if(!in.read(reinterpret_cast<char*>(v.data()),n*4))throw std::runtime_error("model read failed");
 for(float x:v)if(!std::isfinite(x))throw std::invalid_argument("nonfinite model");return v;
}
uint32_t nearest(const float*x,const float*centers,uint32_t n,uint32_t d){
 double best=std::numeric_limits<double>::infinity();uint32_t at=0;
 for(uint32_t j=0;j<n;++j){double value=0;for(uint32_t k=0;k<d;++k){double diff=double(x[k])-centers[j*d+k];value+=diff*diff;}if(value<best){best=value;at=j;}}return at;
}
int8_t quantize(float v){
 // Round ties to even, independently of the thread floating point rounding mode.
 v=std::clamp(v,-127.0f,127.0f);float lo=std::floor(v),r=v-lo;
 return int8_t(lo+(r>0.5f||(r==0.5f&&int(lo)%2!=0)));
}
}
VectorCodec::VectorCodec(const Config&c):c_(c){
 if(c.kind=="exact")return;
 scorer_=std::make_unique<ann_quantization::SearchScorer>(c.kind,c.codes,c.model,c.count,c.code_size,c.dimension);
 if(c.kind=="int8"||c.kind=="local"){
  scale_=read_model(c.model+"/scale.bin",c.kind=="local"?32*c.dimension:c.dimension);
  for(float v:scale_)if(v<=0)throw std::invalid_argument("nonpositive scale");
 }
 if(c.kind=="local")centers_=read_model(c.model+"/centers.bin",32*c.dimension);
 if(c.kind=="pca"){mean_=read_model(c.model+"/mean.bin",c.dimension);basis_=read_model(c.model+"/basis.bin",size_t(c.dimension)*c.code_size);}
 if(c.kind=="pq")books_=read_model(c.model+"/codebooks.bin",c.dimension*256);
}
VectorCodec::~VectorCodec()=default;
size_t VectorCodec::stride()const {
 if(c_.kind=="exact")return sizeof(float)*c_.dimension;
 if(c_.kind=="int8")return c_.dimension;
 if(c_.kind=="local")return c_.dimension+1;
 if(c_.kind=="pca")return sizeof(float)*c_.code_size;
 return c_.code_size;
}
std::vector<uint8_t> VectorCodec::encode(const float*x)const {
 for(size_t i=0;i<c_.dimension;++i)if(!std::isfinite(x[i]))throw std::invalid_argument("nonfinite vector");
 std::vector<uint8_t> code(stride());
 if(c_.kind=="exact")std::memcpy(code.data(),x,stride());
 else if(c_.kind=="int8")for(size_t i=0;i<c_.dimension;++i)code[i]=uint8_t(quantize(x[i]/scale_[i]));
 else if(c_.kind=="local"){
  uint32_t group=nearest(x,centers_.data(),32,c_.dimension);code[0]=group;
  for(size_t i=0;i<c_.dimension;++i)code[i+1]=uint8_t(quantize((x[i]-centers_[group*c_.dimension+i])/scale_[group*c_.dimension+i]));
 }else if(c_.kind=="pca"){
  for(uint32_t j=0;j<c_.code_size;++j){float v=0;for(size_t i=0;i<c_.dimension;++i)v+=(x[i]-mean_[i])*basis_[i*c_.code_size+j];if(!std::isfinite(v))throw std::invalid_argument("PCA projection overflow");std::memcpy(code.data()+j*4,&v,4);}
 }else{uint32_t width=c_.dimension/c_.code_size;for(uint32_t j=0;j<c_.code_size;++j)code[j]=nearest(x+j*width,books_.data()+j*256*width,256,width);}
 return code;
}
void VectorCodec::prepare(const float*q){query_=q;if(scorer_)scorer_->prepare(q);}
float VectorCodec::score(const uint8_t*code)const {
 if(scorer_)return scorer_->score_code(code);
 return hardware::l2(code,query_,c_.dimension);
}
}
