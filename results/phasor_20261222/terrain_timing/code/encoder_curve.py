"""Reconstruct frozen encoder inputs and validate against saved outputs before scoring."""
import sys,torch
from pulse_audit import *
sys.path.insert(0,str(Path(__file__).resolve().parents[4].resolve()))
from scripts.g1_stateful_online import OnlinePhase,PhaseNet
from scripts.g1_claim_confirmation_20261126.assets import E_RELATIVE
torch.set_num_threads(1)
home=np.array([-.1,0,0,.3,-.2,0]*2+[0]*3+[.35,.18,0,.87,0,0,0,.35,-.18,0,.87,0,0,0],np.float32)
traces=[read(root/('b1_box_dev' if i<3 else 'b1_box_edge_dev')/f'{20771000+i}_live_{h}.npz') for i in range(1,5) for h in (.04,0.,-.04)]
x=np.stack([np.pad(d['trace'],((0,400-len(d['trace'])),(0,0)),mode='edge') for d in traces]).astype(np.float32)
weights=Path(__file__).resolve().parents[4]/E_RELATIVE
def evaluate(ck):
 s=torch.load(ck,map_location='cpu',weights_only=False)
 if 'mean' not in s:
  parent=torch.load(weights,map_location='cpu',weights_only=False)
  assert s['seed']==parent['seed'] and s['row']==parent['row']
  s.update(mean=parent['mean'],std=parent['std'])
 model=PhaseNet(64,'observer')
 model.load_state_dict(s['model'],strict=True)
 rt=OnlinePhase(model,s['mean'],s['std'],num_envs=len(x),device='cpu')
 a=torch.from_numpy(x)
 q=a[:,:,21:50]+torch.from_numpy(home)
 with torch.inference_mode():
  pred=torch.stack([rt.observe(q[:,i],a[:,i,3:7],i).clone() for i in range(400)],dim=1).numpy()
 return pred
if __name__=='__main__':
 pred=evaluate(weights)
 err=max(np.max(abs(y[:len(t['trace'])]-t['trace'][:,19:21])) for y,t in zip(pred,traces))
 print('max input reconstruction residual',err,flush=True)
 assert err<1e-4
 from scripts.g1_claim_confirmation_20261126.tracking import reference_cycles
 params=json.loads((root/'d5_off/normal1/calibration.json').read_bytes())['by_training_seed']['engineering_only']
 paths=sorted(weights.parent.glob('checkpoint_*.pt'))+[Path(str(weights).replace('20261026',str(i))) for i in (20261025,20261027)]
 rows=[]
 for ck in paths:
  pred=evaluate(ck)
  if ck.stem=='checkpoint_02000':
   assert max(np.max(abs(y[:len(t['trace'])]-t['trace'][:,19:21])) for y,t in zip(pred,traces))<1e-4
  for idx,(z,y) in enumerate(zip(traces,pred)):
   n=len(z['trace']);c=z['contacts'];first=int(c[c[:,2]==1,0].min())
   foot=np.zeros((n,2),bool);foot[c[:,0].astype(int),c[:,1].astype(int)]=True
   ref=reference_cycles(np.arange(n)*.02,foot)
   err=np.rad2deg(np.angle(np.exp(1j*(np.arctan2(*y[:n].T)+params['encoder_offset_rad']-ref['phase']))))
   pre=np.zeros(n,bool)
   for e in ref['cycles']:
    if e['valid'] and e['end']<first:pre[e['start']:e['end']]=True
   times=np.arange(n)-first
   d=dict(seed=int(ck.parent.name[-8:]),update=2000 if ck.name=='final.pt' else int(ck.stem[-5:]),case=idx//3+1,height=[.04,0.,-.04][idx%3],fall=int(z['fall']))
   for label,mask in [('before',pre),('after',(times>=0)&(times<=20)),('total',np.ones(n,bool))]:
    ok=ref['valid']&mask
    d[label+'_n']=int(ok.sum())
    d[label+'_mae']=round(float(abs(err[ok]).mean()),4) if ok.any() else None
    d[label+'_bias']=round(float(err[ok].mean()),4) if ok.any() else None
   rows.append(d)
  print(ck.parent.name[-2:],ck.name,round(np.mean([v['before_mae'] for v in rows[-12:]]),2),[v['after_mae'] for v in rows[-12::3]],flush=True)
 with (dst/'encoder_curve.csv').open('w',newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
