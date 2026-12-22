"""Original historical factor comparison. Quantify state drift before attributing outcomes to the push."""
from push_history_audit import repo,write
import json,tarfile,io,hashlib
import numpy as np
def compare():
 src=repo/'results/g1_claim_confirmation_20261126/tracking/episode_metrics.jsonl'
 pending={r['source_path']:r for r in map(json.loads,src.open(encoding='utf8')) if r['split']=='test' and r['mode'] in ('clock60','live')}
 assert len(pending)==1440
 groups={}
 for p in sorted((repo/'deliveries/g1_phase_supplement_gpu_20261106/raw_archives').glob('gpu_raw*.tar')):
  with tarfile.open(p) as t:
   for e in t:
    r=pending.pop(e.name,None)
    if not r:continue
    blob=t.extractfile(e).read()
    assert hashlib.sha256(blob).hexdigest()==r['sha256']
    key=tuple(r[k] for k in ('mode','train_seed','map_id','eval_seed'))
    with np.load(io.BytesIO(blob),allow_pickle=False) as z:
     f=z['terminated'];n=len(f);fall=bool(f[-1])
     assert not f[:-1].any() and (fall or n==1000)
     assert fall==r['coverage']['fell']
     h=hashlib.sha256()
     for name in ('position','quaternion','root_velocity_world','joint_pos','joint_vel','contact','actor_input','action'):
      h.update(z[name][:250].tobytes())
     groups.setdefault(key,{})[r['scenario']]=(h.hexdigest(),n,int(fall))
 assert not pending and len(groups)==480
 rows=[]
 for (mode,seed,pack,case),g in sorted(groups.items()):
  r=dict(mode=mode,train_seed=seed,map_id=pack,eval_seed=case)
  for k in ('steady','push03','push06'):
   h,n,f=g[k]
   r[k+'_prefix_match']=int(h==g['steady'][0])
   r[k+'_frames']=n
   r[k+'_first2']=int(f and 250<n<=350)
   r[k+'_fall']=f
  rows.append(r)
 for m in ('clock60','live'):
  a=[r for r in rows if r['mode']==m]
  print(m,len(a))
  for k in ('steady','push03','push06'):
   b=[r for r in a if r[k+'_prefix_match'] and r['steady_frames']>250]
   print(k,sum(r[k+'_prefix_match'] for r in a),'reach',len(b),'full',sum(r[k+'_fall'] for r in a),'first/paired',sum(r[k+'_first2'] for r in b),sum(r['steady_first2'] for r in b))
 write('history_pairs',rows)
if __name__=='__main__':compare()
