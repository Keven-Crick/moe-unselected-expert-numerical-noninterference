from stock4 import *
@t.inference_mode()
def inspect0():
 env=setup();E=get(L+'embed_tokens.weight')
 with layer(0) as (m,_):
  g=m.mlp.gate
  x=E[:512].cuda().reshape(128,4,2048).repeat(1,1,4)
  a=pre(m,x)
  z,v,i=g(a)
  for n in range(4):print(n,z[n].min(),z[n].max(),z[n].topk(9).values,v[n],flush=True)
  print('native dtype',v.dtype,'shapes',a.shape,z.shape,'early',scan(a,g,True),'late',scan(a,g,False))
  print('zero eligible',int((z.topk(8).values[:,-1]>0).sum()))
  qry=weights(z,False)
  print('matches',count(v,qry[1]),int((i!=qry[0]).sum()))
if __name__=='__main__':inspect0()
