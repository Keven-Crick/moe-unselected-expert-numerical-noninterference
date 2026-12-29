#include <cstdint>
#include <utility>
#include <algorithm>
// Square determinant over F251. Trailing accumulation is delayed across <=64 pivots.
// Lower triangle records positive add-multipliers, not negated coefficients.
extern "C" int det251(uint32_t* a,int n,int* swaps,int* piv){
 constexpr unsigned P=251;
 uint32_t inv[P]={};
 for(unsigned j=1;j<P;++j)for(unsigned k=1;k<P;++k)if((j*k)%P==1) inv[j]=k;
 unsigned d=1;
 for(int k=0;k<n;k+=64){
  const int h=std::min(k+64,n);
  for(int j=k;j<h;++j){
   int u=j;
   while(u<n && a[u*n+j]==0) ++u;
   if(u==n) return 0;
   swaps[j]=u;
   if(u!=j){
    std::swap_ranges(a+j*n+k,a+(j+1)*n,a+u*n+k);d=P-d;
   }
   // Complete this pivot row to the right of the panel, since its own earlier
   // multipliers have not yet been applied to the tail.
   auto* b=a+j*n;
   for(int t=k;t<j;++t){
    auto z=b[t];
    for(int i=h;i<n;++i)b[i]+=z*a[t*n+i];
   }
   for(int i=h;i<n;++i)b[i]%=P;
   piv[j]=b[j];d=d*b[j]%P;
   for(int r=j+1;r<n;++r){
    auto* c=a+r*n;
    unsigned m=(P-c[j])*inv[b[j]]%P;c[j]=m;
    for(int i=j+1;i<h;++i)c[i]=(c[i]+m*b[i])%P;
   }
  }
  #pragma omp parallel for num_threads(3) schedule(static)
  for(int r=h;r<n;++r){
   auto* __restrict row=a+r*n;
   for(int t=k;t<h;++t){
    const auto* __restrict b=a+t*n;
    unsigned z=row[t];
    #pragma omp simd
    for(int i=h;i<n;++i)row[i]+=z*b[i];
   }
   for(int i=h;i<n;++i)row[i]%=P;
  }
 }
 return d;
}
