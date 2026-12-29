"""All integer token triples in the supplied text vocabulary. Raw contiguous prefix address."""
from pathlib import Path
import json,math
def certify(r):
 n=248320;m,b,c=r['multipliers'];p=r['moduli'];K=range(n)
 if n*max(m,b,c)>=2**63 or math.lcm(*p[:3])<=2**63 or math.lcm(*p[8:11])<=2**63:raise ValueError('range')
 if not all(t%2 for t in (m,b,c)):raise ValueError('multipliers')
 rows=[]
 for j in range(32):
  x0=65824+j;word=x0*m ^ 219*b
  hits=[]
  for y in K:
   v=word^(b*y)
   if v%m==0 and v//m<n:hits.append([y,v//m])
  if hits!=[[219,x0]]:raise ValueError(hits)
  g=word^(218*c)
  possible=[]
  for z in K:
   if ((z*c)^word)%p[8]==g%p[8]:possible.append(z)
  last=[z for z in possible if ((z*c)^word)%p[9]==g%p[9]]
  if last!=[218]:raise ValueError('two trigram residues insufficient')
  if r['codes'][j]!=r['offsets'][8]+g%p[8]:raise ValueError('wire')
  rows.append(dict(id=j,mix=word,prev=hits,head8=possible,both=last))
 # Address-level certificate distinguished by the four or five matched values.
 return dict(rows=rows,triples=n**3,bigram=math.lcm(*p[:3]),extra=sum(len(a['head8'])>1 for a in rows))
if __name__=='__main__':
 a=certify(json.load(open('results/inputs.json')))
 print(a['extra'],[v for v in a['rows'] if len(v['head8'])>1][:3])
 Path('results/address.json').write_text(json.dumps(a,sort_keys=True)+'\n')
