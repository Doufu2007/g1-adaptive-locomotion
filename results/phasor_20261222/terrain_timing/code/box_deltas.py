import os
from pathlib import Path
import numpy as np,json
for folder in ['b1_box_cuda','b1_box_dev']:
 root=Path(os.environ.get('PHASOR_DEV','phase_dev_v4'))/folder
 rows=[]
 for f in root.glob('*.npz'):
  case,mode,h=f.stem.split('_')
  for g in [root/f'{case}_{mode}_0.0.npz']+([] if mode=='clock' else [root/f'{case}_live_{h}.npz']):
   if f==g or not g.exists():continue
   a,b=[np.load(k)['trace'][:101].astype(float) for k in (f,g)]
   diff=np.abs(a-b)
   ix=np.flatnonzero(diff.max(axis=1))
   rows.append(dict(file=f.name,reference=g.name,first=int(ix[0]) if ix.size else None,first_max=float(diff[ix[0]].max()) if ix.size else 0,position_max=float(diff[:,:3].max()),action_max=float(diff[:,108:].max())))
 (root/'prefix_deltas.json').write_text(json.dumps(rows,indent=2))
 print(folder,len(rows),sum(x['first']!=None for x in rows),rows[:2])
