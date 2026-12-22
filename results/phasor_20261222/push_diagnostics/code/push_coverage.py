"""Recover direct cycle supervision from the sealed encoder training log. No refitting."""
import hashlib,json
import numpy as np
from push_history_audit import repo,write
def sha(p):
 return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
 return json.loads(p.read_bytes())
def audit():
 root=repo/'deliveries/g1_stateful_phase_20261025/snapshot'
 d=root/'results/g1_stateful_phase_20261025'
 run=d/'training/observer_sensors_mixed_seed20261026'
 m=read(run/'manifest.json')
 assert sha(run/'final.pt')==m['checkpoint_sha256']=='8e6b15dcf409f51948f49c18fc04b686ba502e53586476db9c78d8c35a0fc346'
 assert sha(d/'data_seal.json')==m['data_seal_sha256'] and m['completed_updates']==2000 and not m['resumed']
 for p,h in read(d/'data_seal.json')['inputs'].items():
  assert sha(root/p.replace(chr(92),'/'))==h
 pools={'motion':[],'simulation':[]}
 counts={}; records=[]
 for split in ('motion','simulation_train'):
  for r in read(d/('data/'+split+'_index.json'))['records']:
   if r['split']!='train':continue
   p=root/r['path'].replace(chr(92),'/')
   assert sha(p)==r['sha256']
   with np.load(p,allow_pickle=False) as z:
    cycles=[tuple(map(int,c)) for c in z['cycles'] if c[2]==1 and c[1]-c[0]>=3]
   name=r['name'];n=r['frames']
   pools[r['domain']].extend((name,a,b) for a,b,_ in cycles)
   if r['domain']=='simulation':
    raw=root/r['source_raw']
    assert sha(raw)==r['source_sha256']
    with np.load(raw,allow_pickle=False) as src:
     np.testing.assert_allclose(src['time'],np.arange(n)*.02,atol=1e-5)
    assert name not in counts
    counts[name]=np.zeros(n,dtype=int)
    records.append(r)
 assert len(records)==48
 rng=np.random.default_rng(m['seed']+1000)
 frames=0
 logs=[json.loads(l) for l in (run/'losses.jsonl').read_bytes().splitlines()]
 assert len(logs)==2000
 for i,row in enumerate(logs,1):
  for dom in ['motion']*4+['simulation']*4:
   pool=pools[dom]
   name,a,b=pool[int(rng.integers(len(pool)))]
   frames+=b-a
   if dom=='simulation':counts[name][a:b]+=1
  assert row['update']==i and row['effective_frames']==frames and row['effective_cycles']==8*i
 assert frames==m['effective_frames']
 rows=[]
 for r in records:
  w=counts[r['name']]
  n=len(w)
  events=[k for k in [250,500] if r['scenario']=='push' and k<n]
  post=np.zeros(n,bool)
  for k in events:post[k:k+100]=True
  tail=np.zeros(n,bool)
  if r['fell']:tail[-25:]=True
  row=dict(record=r['name'],stratum=r['stratum'],scenario=r['scenario'],fell=int(r['fell']),events=len(events))
  for name,mask in [('all',np.ones(n,bool)),('post2',post),('fall_tail',tail)]:
   row[name+'_frames']=int(mask.sum())
   row[name+'_seen']=int((w[mask]>0).sum())
   row[name+'_weighted']=int(w[mask].sum())
  rows.append(row)
 print('Replayed',len(logs),'updates',frames,'direct frames including repeat sampling')
 for sel in ('all','push','rough_push'):
  group=[r for r in rows if sel=='all' or (r['scenario']=='push' and (sel=='push' or r['stratum'].startswith('rough')))]
  print(sel,len(group),{k:sum(r[k] for r in group) for k in list(rows[0])[3:]})
 write('encoder_coverage',rows)
if __name__=='__main__':audit()
