"""Sufficient conditions for full analytic SwiGLU span on all open residual sets."""
import os,sys,hashlib,json,struct,numpy as np
from pathlib import Path
M=Path(os.environ['M'])
a=np.memmap(M,'u1','r')
base=20971520
A=json.loads(a[19297992704:].tobytes())['tensors']
C=np.array([0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12],dtype='i4')
S=np.array([i if i<8 else (8+i%8)<<(i//8-1) for i in range(127)],'i4')
def need(b):
 if not b:raise ValueError('planes')
def grab(k,g):
 v=A[k+'.weight'];d,n=v['shape']
 need(d==6656 and n%128==0 and v['type_id']==45)
 r=np.arange(n);s=base+v['offset']
 mul=struct.unpack_from('<f',a,base+A[k+'.scale']['offset'])[0]
 need(mul>0 and np.isfinite(mul))
 idx=((r>>7)*(d>>6)+(g>>2))*512+(r&31)*16+((r&127)>>5)*4+(g&3)
 sc=a[s+n*d//2+idx];need(sc.max()<127)
 row=a[s+r[:,None]*(d//2)+g*8+np.arange(8)[None]]
 x=C[np.stack([row&15,row>>4],-1).reshape(n,16)]*S[sc,None]
 t=(x.astype('f4')*np.float32(mul/1024)).view('u4')
 y=((t+32767+((t>>16)&1))>>16).astype('i4')
 need(((y&32767)<32640).all())
 return x,(y&32767)*np.where(y&32768,-1,1).astype('i4')
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
def main():
 rows=[]
 for j in range(52):
  k='blk.'+str(j)+'.'
  v=A[k+'ffn_norm.weight'];need(v['type_id']==30)
  gains=np.frombuffer(a,'<u2',count=6656,offset=base+v['offset'])
  need(((gains&32767)<32640).all() )
  tab=[[],[],[],[]]
  for g in range(16):
   for acc,x in zip(tab,(*grab(k+'ffn_gate',g),*grab(k+'ffn_up',g))):acc.append(x*(gains[16*g:16*(g+1)]!=0xbf80))
   R=[]
   for h in range(2):
    gate=np.concatenate(tab[h],1);up=np.concatenate(tab[2+h],1)
    first=np.argmax(gate!=0,axis=1)
    canon=gate*np.sign(gate[np.arange(len(gate)),first,None])
    raw=np.ascontiguousarray(canon).view('V'+str(4*gate.shape[1]))
    R.append(dict(n=len(gate),unique=len(np.unique(raw)),gate=int((gate!=0).any(1).sum()),up=int((up!=0).any(1).sum()),
     digest=digest(gate),up_digest=digest(up)))
   if all(z['n']==z['gate']==z['unique']==z['up'] for z in R):break
  rows.append(dict(block=j,zeros=np.flatnonzero(gains==0xbf80).tolist(),groups=g+1,views=R))
 print('scanned',len(rows),sum(r['views'][0]['n'] for r in rows),max(r['groups'] for r in rows))
 Path('results/features.json').write_text(json.dumps(rows,sort_keys=True)+'\n')
if __name__=='__main__':main()
