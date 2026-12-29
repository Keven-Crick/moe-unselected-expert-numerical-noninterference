"""Glimmer real-rank witnesses, including the model's exact planes and rounded BF16 views."""
from pathlib import Path
import hashlib,json,ctypes as C,numpy as np,struct,os,time,sys
W=Path(os.environ['W'])
m=Path(os.environ['M'])
dll=C.CDLL(str(W/'rank.so')).det251
dll.argtypes=[C.c_void_p,C.c_int,C.c_void_p,C.c_void_p]
def h(x):return hashlib.sha256(x).hexdigest()
def chk(x):
 if not x:raise ValueError('rank/data check')
def det(A):
 n=len(A)
 chk(A.shape==(n,n) and A.dtype==np.uint32 and A.flags.c_contiguous and A.max()<251)
 s=np.zeros(n,'i4');p=np.zeros(n,'i4')
 d=dll(A.ctypes.data,n,s.ctypes.data,p.ctypes.data)
 return dict(det=d,swaps=[[i,int(k)] for i,k in enumerate(s) if k!=i],pivots=p.tolist())
def test():
 rng=np.random.default_rng(571)
 for n in (5,63,64,65,128,192,211):
  a=rng.integers(0,251,(n,n),dtype='u4');b=np.triu(a);np.fill_diagonal(b,2)
  a=np.tril(a,-1)+np.eye(n,dtype='u4')
  M=(a@b)%251
  M[[0,n-1]]=M[[n-1,0]]
  chk(det(M.copy())['det']==(-pow(2,n,251))%251)
  M[1]=M[0];chk(det(M)['det']==0)
def lut(w):
 e=(w>>7)&255
 if e==255:return 255
 return ((-1 if w&32768 else 1)*((128 if e else 0)+(w&127))*pow(2,max(1,e)-134,251))%251
def main():
 test()
 with m.open('rb') as f:d=hashlib.file_digest(f,'sha256').hexdigest()
 chk(d=='701c8a5589af114b01a430cfc47d290a4d06b0a90427db566b431a96e5f5b9af')
 data=np.memmap(m,'u1','r')
 meta=json.loads(data[19297992704:].tobytes());a=meta['tensors'];base=20971520
 n=6656;N=n+33
 norm=np.frombuffer(data,dtype='<u2',offset=base+a['output_norm.weight']['offset'],count=n)
 chk(((norm&32767)>0).all() and ((norm&32767)<32640).all())
 post=[]
 for i in range(52):
  for kind in ['post_attention_norm','post_ffw_norm']:
   m0=a[f'blk.{i}.{kind}.weight']
   z=np.frombuffer(data,dtype='<u2',offset=base+m0['offset'],count=n)
   post.append(int(np.count_nonzero(z==0xbf80)))
 report=dict(sha=d,output_gain_min=int((norm&32767).min()),post_zeros=post,witness=[])
 code=np.array([0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12],'i4')
 scales=np.array([i if i<8 else (8+i%8)<<(i//8-1) for i in range(127)],'i4')
 bf=np.array([lut(w) for w in range(65536)],dtype='u4')
 for name in ('token_embd','output'):
  v=a[name+'.weight'];chk(v['shape']==[n,202112] and v['type_id']==45)
  s=base+v['offset'];M=np.frombuffer(data,dtype='u1',count=N*n//2,offset=s).reshape(N,-1)
  r=np.arange(N)[:,None];g=np.arange(n//16)[None,:]
  index=((r>>7)*(n>>6)+(g>>2))*512+(r&31)*16+((r&127)>>5)*4+(g&3)
  sc=data[s+202112*n//2+index]
  chk(sc.max()<=126)
  alpha=struct.unpack_from('<f',data,base+a[name+'.scale']['offset'])[0]
  chk(alpha>0 and np.isfinite(alpha))
  raw=code[np.stack([M&15,M>>4],axis=-1).reshape(N,n)]*np.repeat(scales[sc],16,axis=1)
  for view in ('exact','bf16'):
   if view=='bf16':
    t=(raw.astype('f4')*np.float32(alpha/1024.)).view('u4')
    bits=((t+32767+((t>>16)&1))>>16).astype('u2')
    residues=bf[bits];chk(residues.max()<251)
   else:residues=(raw%251).astype('u4')
   for j in range(1,N-n+1):
    mat=(residues[j:j+n]+251-residues[0])%251
    u=h(mat);t0=time.monotonic()
    w=det(mat)
    print(name,view,j,w['det'],round(time.monotonic()-t0,2),flush=True)
    if w['det']:break
   chk(w['det']!=0)
   report['witness'].append(dict(**w,name=name,view=view,matrix=u,global_scale=alpha,start=j,n=n))
   Path('results/span.json').write_text(json.dumps(report,sort_keys=True)+'\n')
if __name__=='__main__':main()
