import os
from pathlib import Path
import numpy as np
import json
root=(Path(os.environ.get('PHASOR_DEV','phase_dev_v4'))/'b1_box_edge_dev')
import sys
if '--cuda' in sys.argv:root=root.with_name('b1_box_edge_cuda')
data={}
rows=[]
for case in (20771003,20771004):
 for h in (0.,.04,-.04):
  for mode in ("live","constant","replay","clock"):
   f=root/f"{case}_{mode}_{h}.npz"
   if not f.exists(): continue
   with np.load(f,allow_pickle=False) as z:
    d=dict(z)
   data[case,mode,h]=d
   t=d["trace"]
   c=d["contacts"]
   assert all(np.isfinite(x).all() for x in d.values())
   assert len(t)==400 or d["fall"]
   target=c[c[:,2]==1]
   first=int(target[:,0].min()) if len(target) else None
   errors=[]
   if first is not None and first<=100:errors.append("early")
   for key in [(case,mode,0.),(case,"live",h)]:
    if mode=="clock" and key[1]=="live":continue
    ref=data.get(key)
    if ref is None:errors.append("missing");continue
    for k in ("bias","com","friction","trace"):
     if k=="com":
      # Verify the static two-box terrain centroid separately from robot links.
      weights=[5.425*.3,10.575*(.3+h)]
      terrain=np.average([[-1.2875,0,-.15],[6.7125,0,(h-.3)/2]],axis=0,weights=weights)
      if not np.allclose(d[k][0,1],terrain,rtol=0,atol=1e-6):errors.append("terrain_centroid")
      if not np.array_equal(np.delete(d[k],1,axis=1),np.delete(ref[k],1,axis=1)):errors.append("robot_com")
      continue
     if not np.array_equal(d[k][:101] if k=="trace" else d[k],ref[k][:101] if k=="trace" else ref[k]):errors.append(k)
   if len(t)<101:errors.append("short")
   rows.append(dict(file=f.name,frames=len(t),fall=bool(d["fall"]),target_frame=first,errors=sorted(set(errors))))
(root/"audit.json").write_text(json.dumps(rows,indent=2))
print(len(rows),sum(bool(r["errors"]) for r in rows),[r["target_frame"] for r in rows])
print([r for r in rows if r["errors"]][:1])
