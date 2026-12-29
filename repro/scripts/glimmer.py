"""CPU pure text reference. Mapping from local Muse pack, no engine calls, no cache compression."""
import torch as t,os,json,hashlib,time,math,numpy as np,ctypes as C,struct
from pathlib import Path
start=time.monotonic()
W=Path(os.environ['W'])
m=Path(os.environ['M'])
file=np.memmap(m,'u1','r')
meta=json.loads(file[19297992704:].tobytes())
cfg=meta['gguf_kv'];A=meta['tensors'];base=20971520
D=t.bfloat16
dec=C.CDLL(str(W/'unpack.so')).unpack
dec.argtypes=[C.c_void_p,C.c_void_p,C.c_float,C.c_void_p,C.c_int]
def need(b):
 if not b:raise ValueError()
def digest(x):return hashlib.sha256(x.contiguous().view(t.uint8).numpy().tobytes()).hexdigest()
def get(n):return cfg['museglimmer.'+n]
def scalar(k):return struct.unpack_from('<f',file,base+A[k]['offset'])[0]
def norm(x,eps):return x*t.rsqrt((x*x).mean(-1,keepdim=True)+eps)
def weight(k,add=1):
 a=A[k+'.weight'];need(a['type_id']==30)
 return t.from_numpy(np.frombuffer(file,dtype='<u2',count=a['shape'][0],offset=base+a['offset']).copy()).view(D).float()+add
def dequant(k,begin,count):
 a=A[k+'.weight'];d,n=a['shape'];need(a['type_id']==45 and d%64==begin%128==count%128==0 and begin+count<=n)
 # [row_group, k_group, row_lo, row_hi, group] -> [row_group,row_hi,row_lo,k_group,group]
 s=base+a['offset'];ptr=file.ctypes.data+s+begin*d//2
 raw=np.frombuffer(file,'u1',count=count*d//16,offset=s+n*d//2+begin*d//16)
 sc=raw.reshape(count//128,d//64,32,4,4).transpose(0,3,2,1,4).copy()
 out=t.empty(count,d,dtype=D)
 need(dec(ptr,sc.ctypes.data,scalar(k+'.scale'),out.data_ptr(),sc.size)==0)
 return out.float()
def linear(k,rows):
 n=A[k+'.weight']['shape'][1];acc=[[] for _ in rows]
 for j in range(0,n,4096):
  w=dequant(k,j,min(4096,n-j))
  for a,x in zip(acc,rows):a.append(t.nn.functional.linear(x.to(D).float(),w))
 return [t.cat(a,-1) for a in acc]
def ro(x):
 f=500000.**(-t.arange(64,dtype=t.float64)/64)
 phi=t.arange(x.shape[1])[:,None,None]*f
 co=phi.cos().float();si=phi.sin().float()
 a,b=x.chunk(2,-1)
 return t.cat([a*co-b*si,b*co+a*si],-1)
eps=get('attention.layer_norm_rms_epsilon');post=get('attention.post_norm_epsilon')
def attend(z,j):
 b,l=z.shape[:2];q,g,k,v=z.split([4096,4096,256,256],-1)
 q=norm(q.reshape(b,l,32,128),eps)*get('attention.q_scale')
 k=norm(k.reshape(b,l,2,128),eps)
 if get('attention.sliding_window_pattern')[j]:q=ro(q);k=ro(k)
 q=q.to(D).float().transpose(1,2)
 k=k.to(D).float().transpose(1,2).repeat_interleave(16,dim=1)
 v=v.reshape(b,l,2,128).to(D).float().transpose(1,2).repeat_interleave(16,dim=1)
 w=(q@k.transpose(-1,-2))/math.sqrt(128)
 w=t.softmax(w.masked_fill(t.ones((l,l),dtype=t.bool).triu(1),-t.inf),dim=-1)
 return (w@v).transpose(1,2).reshape(b,l,4096)*t.sigmoid(g)
@t.inference_mode()
def main():
 t.set_num_threads(3)
 vocab=json.loads(file[14680064:14680064+4442420].tobytes())
 visible=list(range(33,127))+list(range(161,173))+list(range(174,256));other=[i for i in range(256) if i not in visible]
 tab=[vocab[chr(i if i in visible else 256+other.index(i))] for i in range(256)]
 phrases=['A fox ran.','She slept.','I see snow','A red kite','Two apples','Big trees.','He sailed.','Blue birds']
 ids=[[tab[i] for i in s.encode()] for s in phrases]+[[218,219,vocab['PW']]+[tab[32]]*7]
 need(all(len(y)==10 for y in ids) and vocab['PW']==86067)
 x=t.tensor(ids)
 # One input-only row copy in existing code/scale planes. Output table is distinct.
 def embed(a):
  z=t.empty(*a.shape,6656)
  for i in (a//128).unique().tolist():
   mask=a//128==i;z[mask]=dequant('token_embd',128*i,128)[a[mask]%128]
  return norm(z,eps)
 H=[embed(x),embed(t.where(x==86067,86068,x))]
 trace=[]
 for j in range(52):
  k=f'blk.{j}.'
  a=linear(k+'attn_qgkv',[norm(z,eps)*weight(k+'attn_norm') for z in H])
  y=linear(k+'attn_output',[attend(z,j) for z in a])
  H=[x+norm(z,post)*weight(k+'post_attention_norm') for x,z in zip(H,y)]
  y=[norm(x,eps)*weight(k+'ffn_norm') for x in H]
  g=linear(k+'ffn_gate',y);u=linear(k+'ffn_up',y)
  b=linear(k+'ffn_down',[t.nn.functional.silu(i)*l for i,l in zip(g,u)])
  H=[x+norm(z,post)*weight(k+'post_ffw_norm') for x,z in zip(H,b)]
  need(all(t.isfinite(x).all() for x in H))
  trace.append([digest(x) for x in H])
  if j%5==0:print(j,round(time.monotonic()-start,2),flush=True)
 out=linear('output',[norm(z,eps)*weight('output_norm',0) for z in H])
 def cap(x):return 20*t.tanh(x[:,:,:202048]*get('output_multiplier')/20)
 a,b=[cap(z) for z in out];need(t.isfinite(a).all() and t.isfinite(b).all())
 def compare(x,y):
  return dict(base=[digest(t0) for t0 in x],edit=[digest(t0) for t0 in y],
    changes=(x.contiguous().view(t.uint8)!=y.contiguous().view(t.uint8)).sum((1,2)).tolist(),
    maximum=(x.float()-y.float()).abs().amax((1,2)).tolist())
 desc=dict(ids=ids,text=phrases,shape=list(a.shape),states=trace,fp=compare(a,b),bf=compare(a.to(D),b.to(D)),elapsed=time.monotonic()-start)
 print(desc['bf']['changes'],desc['elapsed'])
 Path('results/glimmer.json').write_text(json.dumps(desc,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
