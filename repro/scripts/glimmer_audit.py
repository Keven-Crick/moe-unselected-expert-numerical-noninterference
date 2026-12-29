"""Count silences on the original stream only. Inject no changes to the forward arithmetic."""
import os,sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path('measure/src').resolve()))
import glimmer as m, span
import torch as t,numpy as np
W=m.W
t.set_num_threads(3)
rows=[];orig=m.linear
def audit(k,inputs):
 if k.endswith('ffn_down'):
  x=inputs[0][:8].reshape(80,-1)
  m.need(t.isfinite(x).all())
  b=x.bfloat16().float()
  r=dict(block=int(k.split('.')[1]),d=x.size(-1),total=x.numel(),fp_zero=int((x==0).sum()),
   bf_zero=int((b==0).sum()),lost=int(((x!=0)&(b==0)).sum()),tiny=int(((x!=0)&(abs(x)<2**-126)).sum()),
   dead=int((b==0).all(0).sum()),min_active=int((b!=0).sum(0).min()),mx=float(x.abs().max()))
  rows.append(r)
 return orig(k,inputs)
def rank():
 z=m.norm(m.dequant('token_embd',0,6784),m.eps)
 x=m.norm(z,m.eps)*m.weight('blk.0.attn_norm')
 res=[]
 for name,a in [('embedded',z),('attn0',x),('attn0-bf16',x.bfloat16().float())]:
  m.need(t.isfinite(a).all())
  raw=a.numpy().view('u4')
  exp=raw>>23&255
  sig=(raw&0x7fffff)+np.where(exp==0,0,8388608).astype('u4')
  fac=np.array([pow(2,max(i,1)-150,251) for i in range(256)],'u4')
  val=((sig%251)*fac[exp])%251
  val=np.where(raw>>31,251-val,val)%251
  for j in range(1,129):
   mat=(val[j:j+6656]+251-val[0])%251
   h=span.h(mat);o=span.det(mat)
   if o['det']:break
  m.need(o['det']!=0)
  res.append(dict(**o,name=name,matrix=h,j=j,digest=span.h(raw)))
  print(name,j,o['det'],flush=True)
 Path('results/normalized.json').write_text(json.dumps(res,sort_keys=True)+'\n')
if __name__=='__main__':
 rank();m.linear=audit
 m.main()
 m.need(len(rows)==52)
 a,b=[json.load(open(k+'results/glimmer.json')) for k in ('','measure/')]
 for k in (a,b):k.pop('elapsed')
 m.need(a==b)
 Path('results/silence.json').write_text(json.dumps(rows,sort_keys=True)+'\n')
 print({k:sum(i[k] for i in rows) for k in ['total','d','dead','bf_zero','lost','tiny']})
