"""Same history through impact, alternative encoder on the next observation."""
from terrain_outcomes import *
rows=[]
for i in range(1,5):
 ref=read(root/('b1_box_dev' if i<3 else 'b1_box_edge_dev')/f'{20771000+i}_live_0.04.npz')
 for seed in [20261026,20261025,20261027]:
  f=root/'b1_encoder_swap'/f'{20771000+i}_{seed}_0.04.npz'
  if seed==20261026:
   z=ref;delta=0.
  else:
   if not f.exists():continue
   z=read(f);k=int(z['first'])+1
   assert z['seed']==seed and k==metrics(ref)['first_frame']+1
   assert all(np.array_equal(z[name],ref[name]) for name in ('bias','com','friction'))
   assert np.array_equal(z['trace'][:k],ref['trace'][:k])
   assert np.array_equal(z['contacts'][z['contacts'][:,0]<k],ref['contacts'][ref['contacts'][:,0]<k])
   assert np.array_equal(z['trace'][k:,[19,20]],z['native'][k:,2:])
   angles=np.arctan2(z['native'][k,::2],z['native'][k,1::2])
   delta=np.degrees(np.angle(np.exp(1j*(angles[1]-angles[0]))))
  d=dict(case=i,encoder_seed=seed,first_change_deg=round(float(delta),3),**metrics(z))
  rows.append(d)
  print(i,seed,d['fall'],round(d['peak_tilt_deg'],1),d['first_change_deg'])
with (dst/'encoder_swap.csv').open('w',newline='') as fp:
 w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
