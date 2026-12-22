"""Development terrain outcomes. Per-run measurements, no inferential claims."""
from pulse_audit import *
def metrics(z):
 t=z['trace'];a=z['contacts']
 first=int(a[a[:,2]==1,0].min())
 w,x,y,zq=t[:,3:7].T
 tilt=np.rad2deg(np.arccos(np.clip(1-2*(x*x+y*y),-1,1)))
 return dict(fall=int(z['fall']),frames=len(t),first_frame=first,dx_m=float(t[-1,0]-t[0,0]),dy_m=float(t[-1,1]-t[0,1]),vx_mae_observed=float(np.abs(t[:,7]-.5).mean()),peak_tilt_deg=float(tilt[first:].max()),last_tilt_deg=float(tilt[-1]),last_vx=float(t[-1,7]),max_vx=float(t[first:,7].max()))
if __name__=='__main__':
 summary=[]
 for i in range(1,5):
  folder=root/('b1_box_dev' if i<3 else 'b1_box_edge_dev')
  audit=json.loads((folder/'audit.json').read_bytes())
  assert len(audit)==24 and not any(x['errors'] for x in audit)
  for mode in ['clock','live','constant','replay']:
   for height in (0.,.04,-.04):
    f=folder/f'{20771000+i}_{mode}_{height}.npz'
    summary.append(dict(case=i,mode=mode,height_m=height,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),**metrics(read(f))))
  for v in (.1,-.1):
   f=dst/f'{20771000+i}_{v}_0.04.npz'
   if not f.exists():continue
   row(i,v)
   a=metrics(read(f))
   print(i,v,*(round(a[k],3) for k in ('fall','dx_m','dy_m','vx_mae_observed','peak_tilt_deg','last_tilt_deg','max_vx')))
   summary.append(dict(case=i,mode='pulse_'+str(v),height_m=.04,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),**a))
 with (dst/'baselines.csv').open('w',newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
