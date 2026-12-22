import os
"""Paired physical contact changes under identical open-loop actions; not efficacy."""
from pathlib import Path
import numpy as np,json
base=Path(os.environ.get('PHASOR_DEV','phase_dev_v4'))
for kind in ['dev','cuda']:
 root=base/('b1_fixed_edge_'+kind)
 rows=[]
 def target(z):
  c=z['contacts']
  hits=c[c[:,2]==1]
  if not len(hits):return None,None
  return int(hits[0,0]),int(hits[0,1])
 for f in root.glob('*.npz'):
  case,mode,height=f.stem.split('_')
  with np.load(base/('b1_box_edge_'+kind)/f'{case}_{mode}_0.0.npz') as a,np.load(f) as b:
   trace=b['trace'];ref=a['trace'][:len(trace)]
   assert np.isfinite(trace).all() and np.array_equal(ref[:,108:],trace[:,108:])
   assert np.array_equal(b['bias'],a['bias']) and np.array_equal(b['friction'],a['friction'])
   assert np.array_equal(b['com'][:,2:],a['com'][:,2:])
   before,side0=target(a);after,side1=target(b)
   assert min(before or 999,after or 999)>100
   same=np.array_equal(ref[:101],trace[:101])
   rows.append(dict(file=f.name,prefix_equal=same,flat_frame=before,actual_frame=after,same_side=side0==side1,fall=bool(b['fall']),first_target_delta_ms=20*(after-before) if before and after and same and side0==side1 else None))
 (root/'diagnostic.json').write_text(json.dumps(rows,indent=2))
 print(kind,len(rows),sum(r['prefix_equal'] for r in rows),sum(r['first_target_delta_ms']!=None for r in rows))
