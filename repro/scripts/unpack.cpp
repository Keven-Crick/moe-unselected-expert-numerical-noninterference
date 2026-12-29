#include <cstdint>
#include <bit>
#include <cmath>
// NVFP4 ModelOpt byte pairs in a group of 16. BF16 only at the matrix store.
extern "C" int unpack(const uint8_t* codes,const uint8_t* sc,float mul,uint16_t* dst,int groups){
  if(!(mul>0 && std::isfinite(mul)))return 1;
  constexpr float f[16]={0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6};
  uint16_t lut[127][16];
  for(int s=0;s<=126;++s){
    float v=s<8?s/512.f:std::ldexp(8.f+(s&7),(s>>3)-10);
    for(int j=0;j<16;++j){
      auto x=std::bit_cast<uint32_t>((v*f[j])*mul);
      lut[s][j]=(x+32767u+((x>>16u)&1u))>>16u;
    }
  }
  for(int i=0;i<groups;++i){
    if(sc[i]>126)return 2;
    auto p=lut[sc[i]];
    for(int j=0;j<8;++j){
      uint8_t b=*codes++;
      *dst++=p[b&15];
      *dst++=p[b>>4];
    }
  }
  return 0;
}
