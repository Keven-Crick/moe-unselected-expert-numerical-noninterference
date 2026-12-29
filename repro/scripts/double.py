"""Fixed-kernel Qwen4 CUDA parity, one layer resident at a time."""
import os,sys,time,json,hashlib
from pathlib import Path
start=time.monotonic()
import torch as t
import transformers,transformers.utils
transformers.utils.is_torchaudio_available=lambda:False
import transformers.initialization,transformers.modeling_utils
if not hasattr(transformers.modeling_utils,'no_init_weights'):
 transformers.modeling_utils.no_init_weights=transformers.initialization.no_init_weights
from transformers.models.qwen4_moe import modeling_qwen4_moe as q
from safetensors import safe_open
from contextlib import ExitStack,contextmanager
W=Path(os.environ['W']);Q=Path(os.environ['Q'])
def check(v,msg='condition'):
 if not v:raise ValueError(msg)
def read(f):return json.loads(Path(f).read_bytes())
def save(name,z):
 path=Path('results/'+name+'.json')
 path.with_suffix('.tmp').write_text(json.dumps(z,sort_keys=True,allow_nan=False)+'\n')
 path.with_suffix('.tmp').replace(path)
def log(*args):print(round(time.monotonic()-start,3),*args,flush=True)
def sha(x):return hashlib.sha256(x.contiguous().view(t.uint8).cpu().numpy().tobytes()).hexdigest()
def count(a,b):
 check(a.shape==b.shape and a.dtype==b.dtype==D)
 return int((a.view(t.int16)!=b.view(t.int16)).sum())
def H(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
check(H(Q/'config.json')=='a8ef46632c62dbc4a69372d806da844df0a7add1da899a8c9d4b973666f684e7')
check(H(Q/'model.safetensors.index.json')=='d9a3a102b669ec1be69fb9fd532e4f8dab63a6505240c677ae3a276ab215294c')
c=q.Qwen4MoeTextConfig(**read(Q/'config.json')['text_config']);c._attn_implementation='eager'
check(c.hidden_size==2048 and c.hc_count==4 and c.norm_topk_prob and c.num_hidden_layers==40)
wm=read(Q/'model.safetensors.index.json')['weight_map']
L='model.language_model.'
D=t.bfloat16
def setup():
 t.manual_seed(1);t.set_num_threads(2);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
 return dict(device=t.cuda.get_device_name(),torch=t.__version__,hf=transformers.__version__,source=H(q.__file__),norm=c.norm_topk_prob)
def get(k):
 with safe_open(Q/wm[k],framework='pt',device='cpu') as f:return f.get_tensor(k)
@contextmanager
def layer(k):
 with t.device('meta'):m=q.Qwen4MoeTextDecoderLayer(c,k)
 scope=L+f'layers.{k}.'
 with ExitStack() as s:
  a={}
  def fetch(n):
   name=scope+n;file=wm[name]
   if file not in a:a[file]=s.enter_context(safe_open(Q/file,framework='pt',device='cpu'))
   return a[file].get_tensor(name)
  state={n:fetch(n).cuda() for n in m.state_dict() if scope+n in wm}
  miss=m.load_state_dict(state,assign=True,strict=False)
  check(not miss.unexpected_keys and all(x.startswith(('mlp.experts.','ple.ple_embedding.ngram_embedding.')) for x in miss.missing_keys),str(miss)[:120])
  yield m.eval(),fetch
def pre(m,x):
 a,h,s=m.attn_hyper_connection(x)
 b=m.linear_attn(a,cache=None,attention_mask=None)
 return m.mlp_hyper_connection(h+(b.unsqueeze(-2)*s.unsqueeze(-1)).flatten(-2))[0]
def weights(z,early=False):
 p=t.softmax(z,dim=-1,dtype=t.float)
 if early:p=p.to(D)
 v,i=p.topk(8,-1)
 return i,(v/v.sum(-1,keepdim=True)).to(D)
def scan(u,gate,early):
 b,l,_=u.shape;z=gate(u)[0].view(b,l,256)
 idx,w=weights(z,early)
 # Double one full unselected row, no bias. Scan in batches.
 for offset in range(0,256,16):
  r=t.arange(offset,offset+16,device='cuda')
  alt=z.unsqueeze(0).repeat(16,1,1,1)
  alt[t.arange(16,device='cuda'),:,:,r]*=2
  ids,v=weights(alt,early)
  keep=(ids==idx).all((-2,-1)) & (ids!=r[:,None,None,None]).all((-2,-1))
  hit=t.nonzero(keep & (v!=w).any((-2,-1)))
  if hit.numel():return int(hit[0,1]),offset+int(hit[0,0])
 return None
@t.inference_mode()
def discovery():
 meta=setup();found=[]
 E=get(L+'embed_tokens.weight')
 with layer(0) as (m,_):
  gate=m.mlp.gate
  for j in range(0,246784,512):
   ids=t.arange(j,j+512).reshape(128,4)
   x=E[ids].cuda().repeat(1,1,4)
   z=pre(m,x)
   a=scan(z,gate,False)
   if a:
    p,e=a
    xx=x[p:p+1].contiguous()
    t0=pre(m,xx)
    alt=scan(t0,gate,False)
    if alt:
     e=alt[1]
     before,y,i=gate(t0)
     original=gate.weight[e].clone()
     gate.weight[e].mul_(2)
     after,b,r=gate(t0);gate.weight[e].copy_(original)
     check(t.equal(r,i) and not bool((r==e).any()) and count(y,b)>0)
     j0,k=t.nonzero(y!=b)[0].tolist()
     rec=dict(prefix=ids[p].tolist(),row=e,slot=k,pos=j0,ids=i[j0].tolist(),values=[y[j0].float().tolist(),b[j0].float().tolist()],
       logits=before[j0].float().tolist(),after=after[j0].float().tolist(),n=count(y,b),meta=meta,scanned=j+512)
     save('discovery',rec);log('witness',j,p,e,j0,k);return
   log('scanned',j+512,a)
 save('miss2',meta)
if __name__=="__main__":discovery()
