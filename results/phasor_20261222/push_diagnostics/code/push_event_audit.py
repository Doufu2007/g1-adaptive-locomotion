"""Read and cross-check D5, plus independent exploratory push-timing branches."""
import numpy as np, hashlib,json
from push_history_audit import base,write
from pathlib import Path
eq=np.testing.assert_array_equal
d=base/'d5_off/normal1'
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
tags={'zero':0.,'plus':.6,'minus':-.6}
def tilt(x):
 return np.rad2deg(np.arccos(np.clip(1-2*(x[:,8]**2+x[:,9]**2),-1,1)))
def streak(a):
 s=best=0
 for b in a:
  s=s+1 if b else 0
  best=max(s,best)
 return best
def row(z,tag,j,mode):
 n=int(z[tag+'_ends'][j]);fall=bool(z[tag+'_fell'][j])
 x=z[tag+'_trace'][:n,j]
 assert np.isfinite(x).all()
 t=z[tag+'_terminal'][:n,j]
 assert len(x)==n and not t[:-1].any() and bool(t[-1,0])==fall
 r=dict(mode=mode,tile=j,dy=tags[tag],frames=n,fall=int(fall),reached=int(n>250))
 if n<=250:return r
 assert abs(z[tag+'_push'][j]-tags[tag])<1e-5
 v0=z[tag+'_push_pair'][0,j,1]
 cc=z[tag+'_contacts']
 c=cc[cc[:,1]==j]
 slip=np.zeros((2,n));contacts=np.zeros((2,n),bool)
 for side in [0,1]:
  v=c[c[:,3]==side]; idx=v[:,0].astype(int)
  count=np.bincount(idx,minlength=n)
  slip[side]=np.bincount(idx,weights=v[:,13],minlength=n)*.02/np.maximum(count,1)
  contacts[side]=count>0
 a=tilt(x)
 post=slice(250,350)
 speed=np.abs(x[post,4]-.5)<=.15
 side_ok=np.abs(x[post,5])<=.15
 upright=a[post]<=10
 good=speed & side_ok & upright
 fail=fall and n<=350
 # One unwrapped step per adjacent pair, no future label needed.
 ph=np.unwrap(np.arctan2(x[:,20],x[:,21]))
 ds=np.diff(ph[250:351])
 assert np.isfinite(ds).all()
 def first(mask,offset=0):
  ix=np.flatnonzero(mask)
  return 20*(int(ix[0])+offset) if len(ix) else None
 next_contact=np.where((~contacts[:,250:min(349,n-1)])&contacts[:,251:min(350,n)])[1] if n>251 else []
 r.update(early=int(fail),fall_4s=int(fall and n<=450),pre_vy_w=round(float(v0),4),
   onset_vx_b=round(float(x[250,4]),4),onset_vy_b=round(float(x[250,5]),4),onset_tilt=round(float(a[250]),3),
   pre_half_s_peak_deg=round(float(a[225:250].max()),3),peak_deg=round(float(a[post].max()),3),
   pre_vx_b=round(float(x[225:250,4].mean()),4),pre_vy_b=round(float(x[225:250,5].mean()),4),
   first_tilt20_ms=first(a[post]>20),first_stall_ms=first(np.abs(ds[:99])<1e-5,1),
   pre_half_s_slip_m=round(float(slip[:,225:250].sum()),4),slip_observed_m=round(float(slip[:,post].sum()),4),
   support_at_push=''.join('LR'[k] for k in (0,1) if contacts[k,250]) or 'none',
   next_contact_ms=20*(int(min(next_contact))+1) if len(next_contact) else None,
   recovered=int(n>=350 and not fail and streak(good)>=25),max_streak=streak(good),
   vx_streak=streak(speed),vy_streak=streak(side_ok),tilt_streak=streak(upright),
   stops=int(sum(np.abs(ds)<1e-5)),caps=int(sum(ds>=np.pi/3-1e-5)),
   forward_2s_observed=round(float(x[min(n-1,349),0]-x[250,0]),4))
 return r
def load(path):
 with np.load(path,allow_pickle=False) as z:return dict(z)
def save(name,rows):
 keys=list(dict.fromkeys(k for r in rows for k in r))
 write(name,[{k:r.get(k) for k in keys} for r in rows])
def report(rows):
 for mode in dict.fromkeys(r['mode'] for r in rows):
  a=[r for r in rows if r['mode']==mode and r['dy']]
  b=[r for r in a if r['reached']]
  print(mode,len(a),sum(r['fall'] for r in a),len(b),[sum(r[k] for r in b) for k in ('early','fall_4s','recovered')],[(r['tile'],r['dy']) for r in b if r['early']])
def original():
 results=[];audit=json.loads((d/'test_audit.json').read_bytes())
 diag={(r['mode'],r['tile'],r['dy']):r for r in json.loads((d/'diagnostic.json').read_bytes())}
 ref={}
 for mode,h in audit['raw'].items():
  p=d/f'test_{mode}.npz'
  assert sha(p)==h
  z=load(p)
  for tag,dy in tags.items():
   x=z[tag+'_trace']
   eq(x[:250],z['zero_trace'][:250])
   if mode.startswith('phasor'):eq(x[:251],ref.setdefault(tag,x[:251].copy()))
   for j in range(8):
    r=row(z,tag,j,mode)
    old=diag[mode,j,dy]
    r['completed']=int(old['completed'])
    assert old['fall']==r['fall'] and old['frames']==r['frames']
    if r['reached']:
     assert old['fall_2s']==r['early'] and old['recovered_2s']==r['recovered']
     eq(x[250,j,11:],z['zero_trace'][250,j,11:])
     if mode=='phasor_live' and dy:
      assert np.max(abs(x[251,j,20:22]-z['zero_trace'][251,j,20:22]))>1e-5
      assert np.max(abs(x[251,j,109:]-z['zero_trace'][251,j,109:]))>1e-5
    results.append(r)
 assert len(results)==96
 save('dev_events',results)
 report(results)
if __name__=='__main__':original()
