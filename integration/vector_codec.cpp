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
 scorer_=std::make_unique<ann_quantization::SearchScorer>(c.kind,c.codes,c.model,c.count,c.code_size);
 if(c.kind=="int8"||c.kind=="local"){
  scale_=read_model(c.model+"/scale.bin",c.kind=="local"?32*128:128);
  for(float v:scale_)if(v<=0)throw std::invalid_argument("nonpositive scale");
 }
 if(c.kind=="local")centers_=read_model(c.model+"/centers.bin",32*128);
 if(c.kind=="pca"){mean_=read_model(c.model+"/mean.bin",128);basis_=read_model(c.model+"/basis.bin",128*c.code_size);}
 if(c.kind=="pq")books_=read_model(c.model+"/codebooks.bin",128*256);
}
VectorCodec::~VectorCodec()=default;
size_t VectorCodec::stride()const {return c_.kind=="exact"?512:c_.kind=="int8"?128:c_.kind=="local"?129:c_.kind=="pca"?c_.code_size*4:c_.code_size;}
std::vector<uint8_t> VectorCodec::encode(const float*x)const {
 for(int i=0;i<128;++i)if(!std::isfinite(x[i]))throw std::invalid_argument("nonfinite vector");
 std::vector<uint8_t> code(stride());
 if(c_.kind=="exact")std::memcpy(code.data(),x,512);
 else if(c_.kind=="int8")for(int i=0;i<128;++i)code[i]=uint8_t(quantize(x[i]/scale_[i]));
 else if(c_.kind=="local"){
  uint32_t group=nearest(x,centers_.data(),32,128);code[0]=group;
  for(int i=0;i<128;++i)code[i+1]=uint8_t(quantize((x[i]-centers_[group*128+i])/scale_[group*128+i]));
 }else if(c_.kind=="pca"){
  for(uint32_t j=0;j<c_.code_size;++j){float v=0;for(int i=0;i<128;++i)v+=(x[i]-mean_[i])*basis_[i*c_.code_size+j];if(!std::isfinite(v))throw std::invalid_argument("PCA projection overflow");std::memcpy(code.data()+j*4,&v,4);}
 }else{uint32_t width=128/c_.code_size;for(uint32_t j=0;j<c_.code_size;++j)code[j]=nearest(x+j*width,books_.data()+j*256*width,256,width);}
 return code;
}
void VectorCodec::prepare(const float*q){query_=q;if(scorer_)scorer_->prepare(q);}
float VectorCodec::score(const uint8_t*code)const {
 if(scorer_)return scorer_->score_code(code);
 return hardware::l2(code,query_,128);
}
}
