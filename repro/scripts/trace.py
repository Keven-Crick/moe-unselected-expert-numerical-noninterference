"""Separately trace the native gate, a pre-rounded variant and the protected intervention."""
from stock4 import *
@t.inference_mode()
def trace():
 meta=setup();rec=read('results/discovery.json')
 n=rec['pos'];e=rec['row'];k=rec['slot'];sweep=[]
 E=get(L+'embed_tokens.weight')
 with layer(0) as (m,_):
  gate=m.mlp.gate
  for b in [1,2,4,5,10,16]:
   v=t.tensor(rec['prefix']).repeat(b,1)
   x=pre(m,E[v].cuda().repeat(1,1,4))
   w=gate.weight[e].clone()
   z,y,i=gate(x);gate.weight[e].mul_(2)
   a,o,r=gate(x)
   # Clean guard restores the original row before the full 256-way normalization.
   gate.weight[e].copy_(w)
   z2,y2,i2=gate(x)
   check(t.equal(i,i2) and count(y,y2)==count(z,z2)==0)
   keep=t.equal(i,r) and not bool(((i==e)|(r==e)).any())
   def line(z,i,y):
    p=t.softmax(z,dim=-1,dtype=t.float)
    vals=p.gather(1,i);s=vals.sum(-1,keepdim=True)
    v=vals/s
    check(count(v.to(D),y)==0)
    return dict(raw=z[n].float().tolist(),index=i[n].tolist(),prob=vals[n].tolist(),total=float(s[n,0]),
     normalized=v[n].tolist(),bits=y[n].view(t.int16).tolist(),q=float(p[n,e]),
     top8only=t.softmax(z.gather(1,i).float(),-1)[n].to(D).view(t.int16).tolist())
   first=line(z,i,y);second=line(a,r,o)
   j=t.arange(256,device='cuda')!=e
   check(count(z[:,j],a[:,j])==0)
   if b==1:
    check(keep and count(o,y)>0 and first['raw']==rec['logits'] and second['raw']==rec['after'])
   sweep.append(dict(b=b,kept=keep,edit_hits=int((r==e).sum()),base_hits=int((i==e).sum()),raw_rank=count(z,a),
    delta=count(o,y),protected=count(y2,y),old=first,new=second,early=count(weights(z,True)[1],weights(a,True)[1])))
   log(b,keep,count(o,y),count(y2,y))
 f=500000.**(-24/64)
 ages=t.arange(128,device='cuda',dtype=t.float)
 sn=t.sin(ages*f).to(D)
 cos=t.cos(ages*1e7**(-31/32)).to(D)
 check(sn.unique().numel()==128 and cos[0]==cos[1])
 cap=(20*t.tanh(t.arange(101,device='cuda',dtype=t.float)/20)).to(D)
 save('trace',dict(meta=meta,runs=sweep,ages=sn.view(t.int16).tolist(),cos=cos[:2].float().tolist(),cap=cap.view(t.int16).tolist()))
if __name__=='__main__':trace()
