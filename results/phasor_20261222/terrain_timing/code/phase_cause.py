"""Offline reference only. Never use future contacts to actuate a simulation."""
import sys
from pulse_audit import *
sys.path.insert(0,str(Path(__file__).resolve().parents[4].resolve()))
from scripts.g1_claim_confirmation_20261126.tracking import reference_cycles
caldir=root/'d5_off/normal1'
cal=json.loads((caldir/'calibration.json').read_bytes())
assert hashlib.sha256((caldir/'calibration_raw.npz').read_bytes()).hexdigest()==cal['source_sha256']
params=cal['by_training_seed']['engineering_only']
def errors(z):
 t,c=z['trace'],z['contacts']
 foot=np.zeros((len(t),2),bool);foot[c[:,0].astype(int),c[:,1].astype(int)]=True
 tm=np.arange(len(t))*.02;term=np.zeros(len(t),bool);term[-1]=z['fall']
 ref=reference_cycles(tm,foot,term)
 a=int(c[c[:,2]==1,0].min())
 x=np.arange(len(t))-a
 enc=np.arctan2(*t[:,19:21].T)+params['encoder_offset_rad']
 clk=tm*2*np.pi/.6+params['clock_offset_rad']
 errs=lambda ang:np.angle(np.exp(1j*(ang-ref['phase'])))*180/np.pi
 masks={'pre':(x>=-50)&(x<0),'post':(x>=0)&(x<=20),'early':(x>=1)&(x<=14),'all':np.ones(len(t),bool)}
 result=dict(first=a,fall=int(z['fall']))
 for label,mask in masks.items():
  ok=mask&ref['valid']
  result[label+'_n']=int(ok.sum())
  for key,vals in [('used',errs(enc)),('clock',errs(clk)),('signed',errs(enc))]:
   result[label+'_'+key]=round(float((vals if key=='signed' else abs(vals))[ok].mean()),3) if ok.any() else None
 result['left_events']=','.join(map(str,ref['left_touchdowns'][ref['left_touchdowns']>=a-10]))
 result['right_events']=','.join(map(str,ref['right_touchdowns'][ref['right_touchdowns']>=a-10]))
 return result
rows=[]
for i in range(1,5):
 for h in [0.,.04,-.04]:
  folder=root/('b1_box_dev' if i<3 else 'b1_box_edge_dev')
  for v in ([0,.1,-.1] if h==.04 else [0]):
   p=dst/f'{20771000+i}_{v}_0.04.npz' if v else folder/f'{20771000+i}_live_{h}.npz'
   z=read(p);d=errors(z)
   rows.append(dict(case=i,height=h,shift=v,**d))
   if h==.04:print(i,v,*(d[k] for k in ('fall','pre_n','pre_used','pre_clock','post_n','post_used','post_signed','early_n','early_used','left_events','right_events')))
with (dst/'phase_errors.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
