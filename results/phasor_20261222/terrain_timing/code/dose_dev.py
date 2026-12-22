"""Development only. Fixed dose grid after first contact, four original cases."""
from pathlib import Path
import sys
grid = (-.025,.025,-.05,.05,-.075,.075)
if __name__=='__main__':
 if '--audit' in sys.argv:
  import pulse_audit as audit,csv
  audit.dst=audit.root/'b1_dose_dev'
  rows=[audit.row(i,s) for i in (1,4,2,3) for s in grid if (audit.dst/f'{20771000+i}_{s}_0.04.npz').exists()]
  print('verified',len(rows))
  if len(rows)==24:
   with (audit.dst/'dose.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 else:
  import pulse_v1 as pilot
  pilot.root=pilot.out/'b1_dose_dev'
  pilot.root.mkdir(exist_ok=True)
  with pilot.torch.inference_mode():
   for s in grid:
    for i in (1,4,2,3):
     pilot.rollout(20771000+i,s,.04);pilot.gc.collect()
