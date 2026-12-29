"""Counterexample for an offset RMS gain. No file writes to the model."""
from features import *
sys.path.insert(0,str(Path('measure/src').resolve()))
import glimmer as m, torch as t
site='blk.2.ffn_gate';col=376
def word():
 info=A[site+'.weight'];d,n=info['shape'];g=col//16
 s=base+info['offset'];mul=m.scalar(site+'.scale')
 for r in range(n):
  addr=s+(d*r+col)//2
  so=s+n*d//2+((r>>7)*(d>>6)+(g>>2))*512+(r&31)*16+((r&127)>>5)*4+(g&3)
  sc=int(a[so]);u=int(a[addr])
  v=u^1
  if (u&7)>1 and sc>0:break
 gain=base+A['blk.2.ffn_norm.weight']['offset']+col*2
 need(struct.unpack_from('<H',a,gain)[0]==0xbf80 and 1<=sc<=126)
 return dict(k=site,col=col,row=r,addr=addr,scale_offset=so,scale=sc,before=u,after=v,multiplier=mul,gain_offset=gain,gain=0xbf80)
def main():
 w=word();old=m.dequant;linear=m.linear
 def new(k,j,count):
  y=old(k,j,count)
  if k==site and j<=w['row']<j+count:
   r=w['row']-j
   code=t.tensor([int(C[w[k]&15])*int(S[w['scale']]) for k in ('before','after')])
   v=(code.float()*(w['multiplier']/1024)).bfloat16().float()
   need(v[0]==y[r,col] and v[1]!=v[0] and v[1]*v[0]>0)
   y[r,col]=v[1];w['decoded']=v.tolist()
  return y
 def monitor(k,x):
  if k==site:
   w['nonzero']=[int(t.count_nonzero(v[...,col])) for v in x]
   need(not any(w['nonzero']))
  return linear(k,x)
 m.dequant=new;m.linear=monitor
 m.main()
 z=Path('results/glimmer.json');b=json.loads(z.read_bytes())
 o=json.loads(Path('measure/results/glimmer.json').read_bytes())
 b.pop('elapsed');o.pop('elapsed');need(b==o and 'decoded' in w)
 w['traces']=len(b['states']);w['matches']=True
 print(w);Path('results/null_edit.json').write_text(json.dumps(w,sort_keys=True)+'\n')
if __name__=='__main__':main()
