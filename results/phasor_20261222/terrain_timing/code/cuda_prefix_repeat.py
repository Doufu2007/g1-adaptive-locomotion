"""Separate repeated resets to quantify within-mode drift on CUDA."""
import local_box_cuda as box
import numpy as np, json
from pathlib import Path
dst=box.out/'b1_cuda_repeat'
dst.mkdir(exist_ok=True)
results=[]
with box.torch.inference_mode():
 for case in (20771001,20771002):
  for mode in ('clock','live'):
   baseline=box.out/'b1_box_cuda'/f'{case}_{mode}_0.0.npz'
   with np.load(baseline) as data:ref={k:data[k] for k in data.files}
   for repeat in range(3):
    box.root=dst/str(repeat);box.root.mkdir(exist_ok=True)
    box.rollout(case,mode,0.)
    with np.load(box.root/baseline.name) as data:
     t=data['trace']
     delta=np.abs(t[:101].astype(float)-ref['trace'][:101])
     steps=np.flatnonzero(delta.max(axis=1))
     row=dict(case=case,mode=mode,repeat=repeat,physics_equal=all(np.array_equal(data[k],ref[k]) for k in ('bias','com','friction')),first_changed=int(steps[0]) if len(steps) else None,root_max_m=float(delta[:,:3].max()),action_max=float(delta[:,108:].max()),fall=bool(data['fall']),original_fall=bool(ref['fall']))
    results.append(row)
    (dst/'summary.json').write_text(json.dumps(results,indent=2))
    box.gc.collect()
