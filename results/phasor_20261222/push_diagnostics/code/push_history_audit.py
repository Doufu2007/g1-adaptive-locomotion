"""Development diagnostics only. Strong push archive, fixed bins and raw hash verification."""
from pathlib import Path
import csv, json, os, collections, io, tarfile, hashlib
import numpy as np
repo=Path(os.environ.get('PHASOR_ROOT',Path(__file__).resolve().parents[4]))
base=Path(os.environ.get('PHASOR_DEV','phase_dev_v4'))
out=base/'push_diagnosis_v1'
def write(name,rows):
 out.mkdir(exist_ok=True)
 target=out/(name+'.csv')
 s=io.StringIO()
 w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n')
 w.writeheader(); w.writerows(rows)
 data=s.getvalue().encode()
 if not target.exists():
  with target.open('xb') as f:f.write(data)
 assert target.read_bytes()==data

def history():
 src=repo/'results/g1_claim_confirmation_20261126/tracking/episode_metrics.jsonl'
 records={r['source_path']:r for r in map(json.loads,src.open(encoding='utf8')) if r['split']=='test' and r['scenario']=='push06' and r['mode'] in ('clock60','live')}
 assert len(records)==480
 rows=[];events=[]
 for path in sorted((repo/'deliveries/g1_phase_supplement_gpu_20261106/raw_archives').glob('gpu_raw*.tar')):
  with tarfile.open(path) as t:
   for entry in t:
    r=records.pop(entry.name,None)
    if not r:continue
    blob=t.extractfile(entry).read()
    assert hashlib.sha256(blob).hexdigest()==r['sha256']
    with np.load(io.BytesIO(blob),allow_pickle=False) as z:
     n=len(z['time']);cov=r['coverage']
     assert n==cov['total_frames'] and 0<n<=1000
     fall=bool(cov['fell'])
     assert not z['terminated'][:-1].any() and bool(z['terminated'][-1])==fall
     assert fall or n==1000
     assert len(r['push_events'])==2
     delta=z['push_delta'];pred=np.zeros(n)
     row={k:r[k] for k in ('mode','train_seed','map_id','eval_seed')}
     row.update(frames=n,fall=int(fall),early_before_first=int(fall and n<=250))
     y=z['root_velocity_world'][:,1]; vy=z['push_before'][:,1]
     vel=z['velocity'];tilt=np.degrees(np.arccos(np.clip(-z['gravity'][:,2],-1,1)))
     th=np.unwrap(np.arctan2(z['phase_used'][:,0].astype(float),z['phase_used'][:,1]))
     for ii,(e,dy) in enumerate([(250,.6),(500,-.6)],1):
      assert r['push_events'][ii-1]['actual_exposure']==(n>e)
      if n>e:pred[e]=dy
      if n>e:
       pre=slice(e-25,e);post=slice(e,e+100)
       def first(test,shift=0):
        ids=np.flatnonzero(test)
        return (int(ids[0])+shift)*20 if len(ids) else ''
       st=np.abs(np.diff(th[post]))<1e-5
       events.append(dict(mode=r['mode'],train_seed=r['train_seed'],map_id=r['map_id'],eval_seed=r['eval_seed'],
         event=ii,early=int(fall and n<=e+100),pre_vx=float(vel[pre,0].mean()),pre_vy=float(vel[pre,1].mean()),
         pre_tilt_max=float(max(tilt[pre])),onset_tilt=float(tilt[e]),first20_ms=first(tilt[post]>20),
         pre_stops=int((abs(np.diff(th[pre]))<1e-5).sum()),post_first_stop_ms=first(st,1)))
      row.update({f'exposed{ii}':int(n>e),f'early{ii}':int(fall and e<n<=e+100),f'vy_before{ii}':round(float(vy[e]),6) if n>e else '',f'vy_after{ii}':round(float(y[e]),6) if n>e else ''})
     np.testing.assert_allclose(delta,pred,atol=1e-6)
     np.testing.assert_allclose(y-vy,pred,atol=1e-5)
     rows.append(row)
 assert not records and len(rows)==480
 for m in ('clock60','live'):
  g=[r for r in rows if r['mode']==m]
  assert len(g)==len({(r['train_seed'],r['map_id'],r['eval_seed']) for r in g})==240
  print(m,{k:sum(r[k] for r in g) for k in ['fall','early_before_first','exposed1','early1','exposed2','early2']})
 write('historical_strong',rows)
 write('historical_exposed',events)
if __name__=='__main__':history()
