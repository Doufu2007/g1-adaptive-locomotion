import os
from pathlib import Path
import numpy as np
base=Path(os.environ.get('PHASOR_DEV','phase_dev_v4'))
def load(i,m,h=0.04):
 p=base/('b1_box_dev' if i<3 else 'b1_box_edge_dev')/f'2077100{i}_{m}_{h}.npz'
 with np.load(p) as z:
  t=z['trace'];c=z['contacts'];fall=bool(z['fall'])
 w,x,y,z=t[:,3:7].T
 tilt=np.rad2deg(np.arccos(np.clip(1-2*(x*x+y*y),-1,1)))
 pitch=np.degrees(np.arcsin(np.clip(2*(w*y-z*x),-1,1)))
 roll=np.degrees(np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)))
 a=int(c[c[:,2]==1,0].min())
 contact=np.zeros((len(t),2),bool)
 contact[c[:,0].astype(int),c[:,1].astype(int)]=True
 phase=np.unwrap(np.arctan2(t[:,19],t[:,20]))/(2*np.pi)
 return t,c,fall,tilt,pitch,roll,a,contact,phase
def spans(mask):
 return [(a,b-1) for a,b in zip(np.where(np.diff(np.r_[0,mask,0])==1)[0],np.where(np.diff(np.r_[0,mask,0])==-1)[0])]
if __name__=='__main__':
 for i in range(1,5):
  for m in ['live','clock','constant','replay']:
   t,c,f,u,p,r,a,s,ph=load(i,m)
   seg=slice(a,min(a+51,len(t)))
   b=c[(c[:,0]==a)&(c[:,2]==1)][0]
   print(i,m,a,'LR'[int(b[1])],f,len(t), 'tilt',np.round([u[a],max(u[seg]),p[seg][-1],r[seg][-1]],1),'vx',np.round([t[a,7],min(t[seg,7])],2),'LR',[[v for v in spans(mask) if a-3<=v[1] and v[0]<a+40 and v[1]-v[0]>=2] for mask in s.T])
