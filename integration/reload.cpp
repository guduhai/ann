#include "hypervec_edge.hpp"
#include <persistence/index_io.h>
#include <index/index.h>
#include <fstream>
#include <memory>
#include <vector>
int main(int argc,char**argv){if(argc!=4)return 2;std::unique_ptr<hypervec::Index>idx(edge::ReadIndex(argv[1]));std::ifstream f(argv[2],std::ios::binary);std::vector<float>q;uint32_t d;while(f.read((char*)&d,4)){if(d!=128)return 3;auto n=q.size();q.resize(n+d);if(!f.read((char*)(q.data()+n),d*4))return 4;}size_t n=q.size()/128;std::vector<hypervec::idx_t>ids(n*10);std::vector<float>ds(n*10);idx->Search(n,q.data(),10,ds.data(),ids.data());std::ofstream o(argv[3],std::ios::binary);o.write((char*)ids.data(),ids.size()*8);o.write((char*)ds.data(),ds.size()*4);return !o;}
