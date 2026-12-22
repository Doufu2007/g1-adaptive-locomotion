"""Conditional B1 timing intervention. Offsets in cycles, no policy retraining."""
import csv,json,hashlib,os
import numpy as np
from pathlib import Path
root=Path(os.environ.get('PHASOR_DEV','phase_dev_v4'))
dst=root/'b1_pulse_v1'
def read(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def row(i,shift):
 edge=1.25 if i<3 else 1.425
 src=root/('b1_box_dev' if i<3 else 'b1_box_edge_dev')/f'{20771000+i}_live_0.04.npz'
 p=dst/f'{20771000+i}_{shift}_0.04.npz' if shift else src
 ref=read(src);data=read(p)
 t=data['trace'];c=data['contacts']
 assert t.shape[1]==137 and np.isfinite(t).all() and np.isfinite(c).all()
 assert len(t)==400 or data['fall']
 first=int(c[c[:,2]==1,0].min())
 assert first==int(ref['contacts'][ref['contacts'][:,2]==1,0].min())
 assert all(np.array_equal(ref[k],data[k]) for k in ('bias','com','friction'))
 assert np.array_equal(ref['trace'][:first+1],t[:first+1])
 assert np.array_equal(ref['contacts'][ref['contacts'][:,0]<=first],c[c[:,0]<=first])
 if shift:
  assert first==data['first'] and shift==data['shift']
  j=np.arange(len(t))-first
  intended=shift*np.clip(np.minimum(j/5.,(15-j)/5.),0,1)
  diff=np.arctan2(*t[:,19:21].T)-np.arctan2(*data['native'].T)
  assert np.max(abs(np.angle(np.exp(1j*(diff-intended*2*np.pi)))))<2e-6
  assert np.array_equal(t[first+1,:19],ref['trace'][first+1,:19])
  assert np.array_equal(t[first+1,21:108],ref['trace'][first+1,21:108])
 w,x,y,z=t[:,3:7].T
 tilt=np.rad2deg(np.arccos(np.clip(1-2*(x*x+y*y),-1,1)))
 side=int(c[c[:,2]==1][0,1])
 flag=np.zeros(len(t),dtype=bool)
 flag[c[c[:,1]==1-side,0].astype(int)]=True
 nextstep=None;lift=False
 for k in range(first+3,len(t)-2):
  if not flag[k-3:k].any():lift=True
  if lift and flag[k:k+3].all():nextstep=(k-first)*20;break
 d=dict(case=i,shift=shift,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),fall=int(data['fall']),frames=len(t),first_frame=first,side=side,next_other_ms=nextstep,tilt_start_deg=float(tilt[first]),peak_400ms_deg=float(tilt[first:first+21].max()),tilt_800ms_deg=float(tilt[first+40]) if len(t)>first+40 else None,peak_1s_or_fall_deg=float(tilt[first:first+51].max()),forward_m=float(t[-1,0]-t[0,0]),first_action_l2=float(np.linalg.norm(t[first+1,108:]-ref['trace'][first+1,108:])))
 for cm in [3,5,7]:
  v=c[(c[:,2]==1)&(c[:,3]>edge+cm/100)&(c[:,5]>.03)]
  k=int(v[0,0]) if len(v) else None
  d[f'inset{cm}_ms']=(k-first)*20 if k is not None else None
  d[f'inset{cm}_relative_cm']=float(100*(v[v[:,0]==k,3].max()-t[k,0])) if k is not None else None
 return d
if __name__=='__main__':
 rows=[]
 for i in [1,4,2,3]:
  for v in [0,.1,-.1]:
   if v and not (dst/f'{20771000+i}_{v}_0.04.npz').exists():continue
   d=row(i,v);rows.append(d)
   print(*[str(round(float(d[k]),2)) if d[k]!=None else '-' for k in ('case','shift','fall','next_other_ms','inset5_ms','inset5_relative_cm','peak_400ms_deg','tilt_800ms_deg','forward_m')])
 with (dst/'pulse.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
