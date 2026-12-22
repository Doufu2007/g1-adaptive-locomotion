"""Controlled pulse comparison. CPU requires a full null run. GPU is QA only."""
from push_event_audit import *
def study(kind):
 src=base/f'push_timing_{kind}_v1'
 original=load(d/'test_phasor_live.npz')
 live=load(src/'live.npz')
 if kind=='cpu':
  null=load(src/'null_live.npz')
  assert set(live)==set(null)
  for k in live:
   if k!='mode':eq(live[k],null[k],err_msg=k)
  print('full null passed')
 for k in ['weight','cases','tiles','lock_sha','plan_sha']:eq(live[k],original[k])
 results=[]
 for label,delta in [('live',0.),('delay',-.1),('advance',.1)]:
  z=load(src/(label+'.npz'))
  assert str(z['mode'])==label and float(z['delta'])==delta
  driver=Path(__file__).with_name(f'push_timing_{kind}.py')
  archive=json.loads((driver.parent.parent/'original_source_hashes.json').read_bytes())
  assert str(z['driver_sha']) in (sha(driver),archive[driver.name])
  for k in ['weight','cases','tiles','lift','lock_sha','plan_sha',*[f'init{i}' for i in range(6)]]:eq(z[k],live[k])
  for tag,dy in tags.items():
   eq(z[tag+'_push_pair'],live[tag+'_push_pair'])
   x=z[tag+'_trace'];y=live[tag+'_trace']
   eq(x[:251],y[:251]);eq(x[:250],live['zero_trace'][:250])
   for j in range(8):
    r=row(z,tag,j,label)
    if r['reached'] and r['frames']>251:
     err=float(abs(np.delete(x[251,j,:109]-y[251,j,:109],[20,21])).max())
     a,b=x[251,j,20:22],y[251,j,20:22]
     measured=float(np.angle(complex(a[1],a[0])/complex(b[1],b[0]))/(2*np.pi))
     if kind=='cpu':
      assert err==0
      assert abs(measured-delta/5)<1e-6
     r['before_input_max_diff']=err
     r['first_input_shift']=measured
    results.append(r)
 assert len(results)==72
 print(kind)
 report(results)
 save('pulse_cpu' if kind=='cpu' else 'gpu_technical_only',results)
if __name__=='__main__':
 import sys
 study(sys.argv[1])
