
#include <cmath>
#include <iostream>
#include <vector>
extern "C" {
int sgemm_(const char*,const char*,int*,int*,int*,float*,float*,int*,float*,int*,float*,float*,int*);
int sgesvd_(const char*,const char*,int*,int*,float*,int*,float*,float*,int*,float*,int*,float*,int*,int*);
}
int main(){
 int n=2;float alpha=1,beta=0,a[]={1,3,2,4},b[]={5,7,6,8},c[4]={};sgemm_("N","N",&n,&n,&n,&alpha,a,&n,b,&n,&beta,c,&n);
 float expected[]={19,43,22,50};for(int i=0;i<4;i++)if(std::abs(c[i]-expected[i])>1e-4)return 1;
 float matrix[]={3,0,0,2},sv[2],u[1],vt[1],work[64];int one=1,lwork=64,info=0;
 sgesvd_("N","N",&n,&n,matrix,&n,sv,u,&one,vt,&one,work,&lwork,&info);
 if(info||std::abs(sv[0]-3)>1e-4||std::abs(sv[1]-2)>1e-4)return 2;
 std::cout<<"PASS actual BLAS SGEMM and LAPACK SGESVD, 32-bit INTEGER ABI"<<std::endl;return 0;
}
