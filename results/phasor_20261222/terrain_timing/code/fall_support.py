from fall48 import *
for i in range(1,5):
 for m in ['live','clock','constant','replay']:
  t,c,f,u,p,r,a,s,ph=load(i,m)
  tf,cf,_,_,_,_,af,_,pf=load(i,m,0.)
  edge=1.25 if i<=2 else 1.425
  valid=c[(c[:,2]==1)&(c[:,3]>edge+.05)&(c[:,5]>.03)]
  j=int(valid[0,0]) if len(valid) else None
  print(i,m,int(f), 't,flat,side',a,af,int(c[c[:,2]==1][0,1]),int(cf[cf[:,2]==1][0,1]),'deep ms,tilt,x-ahead',((j-a)*20,round(float(u[j]),1),round(float(max(valid[valid[:,0]==j,3])-t[j,0]),3)) if j else '-', 'peak400',round(float(u[a:a+21].max()),1),'tilt800',round(float(u[a+40]),1),'maxphase',round(float(np.max(np.abs(np.diff(ph[a-1:a+21])))),3))
