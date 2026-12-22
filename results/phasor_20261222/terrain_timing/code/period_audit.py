import os
"""Strict pre-branch check on development period controls, retaining mismatches."""
from pathlib import Path
import json,numpy as np
base=Path(os.environ.get('PHASOR_DEV','phase_dev_v4'))
for kind in ('dev','cuda'):
 root=base/('b1_periods_'+kind)
 rows=[]
 for f in sorted(root.glob('*.npz')):
  if '.tmp.' in f.name:continue
  case,m,h=f.stem.split('_',1)[0],*f.stem.split('_',1)[1].rsplit('_',1)
  h=float(h)
  old=base/(('b1_box_edge_' if int(case)>20771002 else 'b1_box_')+kind)
  ref=root/f'{case}_{m}_0.0.npz' if m in ('clock_060','clock_070') else old/f"{case}_{'clock' if m=='clock_055' else m}_0.0.npz"
  targets=[ref]
  if m in ('constant','replay'):targets.append(root/f'{case}_live_{h}.npz')
  with np.load(f) as z:
   a=z['trace'];c=z['contacts']
   assert np.isfinite(a).all() and np.isfinite(c).all() and (len(a)==400 or z['fall'])
   if m.startswith('clock_'):
    angle=np.arange(len(a))*.02*2*np.pi/(int(m[-3:])/100)
    np.testing.assert_allclose(a[:,19:21],np.stack([np.sin(angle),np.cos(angle)],axis=1),atol=5e-5)
   hits=c[c[:,2]==1]
   frame=int(hits[:,0].min()) if len(hits) else None
   errors=[]
   if len(a)<101 or (frame is not None and frame<=100):errors.append('invalid_branch')
   for p in targets:
    if not p.exists():errors.append('waiting');continue
    with np.load(p) as b:
     if not np.array_equal(a[:101],b['trace'][:101]):errors.append('trace')
     if not all(np.array_equal(z[k],b[k]) for k in ('bias','friction')) or not np.array_equal(z['com'][:,2:],b['com'][:,2:]):errors.append('physics')
   rows.append(dict(file=f.name,fall=bool(z['fall']),frame=frame,errors=sorted(set(errors))))
 (root/'period_audit.json').write_text(json.dumps(rows,indent=2))
 print(kind,len(rows),'flagged',sum(bool(v['errors']) for v in rows))
