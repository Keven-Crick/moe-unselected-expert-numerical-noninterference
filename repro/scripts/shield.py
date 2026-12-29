"""Use a reversible dyadic row program. Protect whole invocations before the first reduction."""
from stock4 import *
import forward as ff
base=ff.layer
@contextmanager
def guarded(k):
 with base(k) as (m,fetch):
  if k==0:
   g=m.mlp.gate
   e=read('results/discovery.json')['row']
   # Only a homogeneous execution channel can request the programmed row.
   class Gate(t.nn.Module):
    def __init__(self):
     super().__init__();self.i=0
     self.programmed=(g.weight[e]*2).clone()
     check(t.isfinite(self.programmed).all() and count(self.programmed/2,g.weight[e])==0)
    def forward(self,x):
     if self.i%2:
      g.weight[e].copy_(self.programmed)
      check(count(g.weight[e],self.programmed)==0)
      # Protected: reconstruct original parameters, same address, before any F.linear.
      g.weight[e].div_(2)
     self.i+=1
     return g(x)
   m.mlp.gate=Gate()
  yield m,fetch
def batches(name):
 check(name=='shield')
 return [[read('results/discovery.json')['prefix']]*b for b in ff.SHAPES]
if __name__=='__main__':
 ff.layer=guarded;ff.batch=batches
 ff.run('shield')
