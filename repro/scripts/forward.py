"""40 text layers, fixed BF16 CUDA reference, paired checkpoint cut after every block."""
from stock4 import *
from torch import nn
import torch.nn.functional as F
import numpy as np
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedResidual
R=read('measure/results/inputs.json');rows=read('measure/results/request.json')['rows']
SHAPES=[1,2,4,5,10,16]
class Ple(nn.Module):
 def __init__(self):
  super().__init__()
  check(H(W/'ple.bin')=='dcb6598b64c7b5e99e3934488e0b1a1c4d26c009aa7b6cd263a3877564c1da64')
  self.ids=t.tensor(rows)
  self.base=t.from_numpy(np.fromfile(W/'ple.bin',dtype=np.uint8)).view(t.float8_e4m3fn).reshape(-1,128).float()
  self.edit=self.base.clone()
  for j,u in enumerate(R['codes']):
   i=rows.index(u);self.edit[i].zero_();self.edit[i,j]=64
  self.use=False;self.weight=t.empty(0);self.hit=0
 def forward(self,x):
  sel=self.edit if self.use else self.base
  v=x.cpu().reshape(-1);ids=t.searchsorted(self.ids,v);a=ids.clamp(max=len(rows)-1)
  missing=t.nonzero(self.ids[a]!=v).flatten()
  ret=sel[a].clone()
  self.hit=int(t.isin(v,t.tensor(R['codes'])).sum())
  for i in missing.tolist():
   n,r=divmod(int(v[i]),1250028)
   name=next(k for k in wm if f'ngram_embedding.shard_{n}.' in k)
   ret[i]=get(name)[r].float()
  return (ret.reshape(*x.shape,128)*R['scale']).to(device=x.device,dtype=D)
class Expert(nn.Module):
 def __init__(self,fetch):
  super().__init__();self.fetch=fetch;self.tab={}
  self.lut=t.tensor([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6],device='cuda')
  self.seen=set();self.ban=None
 def mat(self,es,k):
  keys=[f'mlp.experts.{e}.{k}_proj.' for e in es]
  def stack(k):return t.stack([self.fetch(z+k) for z in keys]).cuda()
  w=stack('weight');s=stack('weight_scale').float()
  g=stack('weight_scale_2').float()
  check(w.dtype==t.uint8 and g.numel()==len(es))
  vals=t.stack([self.lut[(w&15).int()],self.lut[(w>>4).int()]],-1)
  return (vals.reshape(*s.shape,16)*s[...,None]*g.view(-1,1,1,1)).to(D).flatten(-2)
 def forward(self,x,idx,w):
  self.last=(idx.clone(),w.clone())
  active=idx.unique().tolist();self.seen.update(active)
  check(self.ban not in active,'edited expert selected')
  needed=[e for e in active if e not in self.tab]
  for i in range(0,len(needed),16):
   keys=needed[i:i+16]
   gu=t.cat([self.mat(keys,'gate'),self.mat(keys,'up')],1);d=self.mat(keys,'down')
   for j,key in enumerate(keys):self.tab[key]=(gu[j],d[j])
  # Eager, fixed BF16 GEMMs and ascending expert-ID summation at every token.
  order,perm=idx.sort(1);w=w.gather(1,perm)
  z=t.zeros_like(x)
  for i in range(0,len(x),16):
   sub=order[i:i+16];ids=sub.flatten().tolist()
   v=x[i:i+16,None,:].expand(-1,8,-1).reshape(-1,2048,1)
   def mul(j,v):return t.bmm(t.stack([self.tab[e][j] for e in ids]),v)
   g,u=mul(0,v).chunk(2,dim=1)
   a=mul(1,F.silu(g)*u).view(-1,8,2048)*w[i:i+16,:,None]
   for j in range(8):z[i:i+16].add_(a[:,j])
  return z
def savept(p,data):
 temp=p.with_suffix('.tmp')
 t.save(data,temp);temp.replace(p)
def mixer():
 m=Qwen4MoeTextGatedResidual(c,use_combine=False)
 m.load_state_dict({k:get(L+'hyper_connection_mixer.'+k).cuda() for k in m.state_dict()},assign=True)
 return m.eval(),get('lm_head.weight').cuda()
def report(y):
 a,b=y;diff=(a.view(t.int16)!=b.view(t.int16))
 return dict(shape=list(a.shape),lhs=[sha(z) for z in a],rhs=[sha(z) for z in b],changed=diff.sum(-1).tolist(),peak=(a.float()-b.float()).abs().amax((1,2)).tolist(),greedy=(a.argmax(-1)!=b.argmax(-1)).sum().item())
def final(m,h,x):
 a=m(x);y=F.linear(a,h)
 check(t.isfinite(y).all())
 return y
def batch(name):
 if name=='hot':return [[[218,219,65824]]]
 if name=='drift':return [[read('results/discovery.json')['prefix']]]
 if name=='clean':return [[R['clean']['x'][i%8][:3] for i in range(b)] for b in SHAPES]
 raise ValueError(name)
@t.inference_mode()
def run(name,until=40):
 meta=setup()
 b=batch(name)
 p=W/(name+'.pt')
 data=[t.tensor(v,device='cuda') for v in b]
 if p.exists():
  state=t.load(p,map_location='cpu',weights_only=True)
  k=state['layer'];hist=state['hist']
  hs=[[x.cuda() for x in a] for a in state['hs']]
  check(state['inputs']==b and state['meta']==meta)
 else:
  E=get(L+'embed_tokens.weight')
  hs=[[E[v.cpu()].cuda().repeat(1,1,4) for _ in range(2)] for v in data];k=0;hist=[]
 rotary=q.Qwen4MoeTextRotaryEmbedding(c).cuda()
 rope=[];mask=[]
 for v,(x,_) in zip(data,hs):
  pos=t.arange(v.size(1),device='cuda').view(1,1,-1).expand(3,v.size(0),-1)
  rope.append(rotary(x,pos));mask.append(q.create_compression_mask(config=c,inputs_embeds=x,attention_mask=None,cache=None))
 log(name,k,'to',until)
 for h in range(k,until):
  trace=[]
  with layer(h) as (m,fetch):
   m.mlp.experts=expert=Expert(fetch)
   if h==1:m.ple.ple_embedding.ngram_embedding=ple=Ple()
   for j,v in enumerate(data):
    weights=[];hits=[];ban=None
    for side in range(2):
     if h==1:ple.use=side==1 and name!='drift'
     if h==0 and side and name=='drift':m.mlp.gate.weight[read('results/discovery.json')['row']].mul_(2)
     if name=='clean' and h==39:
      if not side:expert.ban=None
      else:
       # Overlay a zero down matrix on one unused expert. Sparse execution must skip the address.
       ban=next(i for i in range(256) if i not in weights[0][0])
       expert.ban=ban
     hs[j][side]=m(hs[j][side],position_embeddings=rope[j],attention_mask=mask[j],conv_mask=None,cache=None,ple_input_ids=v)
     weights.append(expert.last)
     if h==1:hits.append(ple.hit)
    x,y=hs[j];(i0,w0),(i1,w1)=weights
    check(t.isfinite(x).all() and t.isfinite(y).all())
    if h==0 and name=='drift':
     e=read('results/discovery.json')['row']
     check(t.equal(i0,i1) and not bool((i0==e).any()) and count(w0,w1)>0,'no isolation')
    trace.append(dict(hits=hits,ban=ban,ids=int((i0!=i1).sum()),wt=count(w0,w1),words=count(x,y),sha=[sha(x),sha(y)],slots=i0.numel()))
  hist.append(trace)
  savept(p,dict(inputs=b,layer=h+1,hist=hist,meta=meta,hs=[[i.cpu() for i in a] for a in hs]))
  log('done',h,[t0['words'] for t0 in trace],len(expert.tab))
  del m,expert
  if time.monotonic()-start>76:
   log('window');return
 if len(hist)==40:
  m,head=mixer()
  logits=[report([final(m,head,x) for x in a]) for a in hs]
  out=dict(meta=meta,inputs=b,layers=hist,logits=logits,peak=int(t.cuda.max_memory_allocated()))
  save(name,out);log('completed',name,[sum(map(sum,r['changed'])) for r in logits])
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 40)
