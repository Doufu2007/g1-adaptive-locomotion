from fall48 import *
for i in range(1,5):
 t,c,f,u,p,r,a,s,ph=load(i,'live')
 tf,_,_,_,_,_,af,_,pf=load(i,'live',0.)
 side=int(c[c[:,2]==1][0,1]);edge=1.25 if i<=2 else 1.425
 print(i,'lead',side,'edge',edge,'flat',af,'equal',np.array_equal(t[:a-1],tf[:a-1]),'phase max diff first200',round(float(np.max(np.abs(ph[a:a+11]-pf[a:a+11]))),3),'dphase',np.round(np.diff(ph[a-2:a+9]),3))
 for j in [a,a+5,a+10,a+15,a+20,a+25,a+30,a+40]:
  b=c[c[:,0]==j]
  print(j-a,'xroot,tilt',np.round([t[j,0],u[j]],2),'contacts',[(int(k),int(g),round(float(x),3),round(float(z),3)) for k,g,x,z in np.unique(b[:,1:][:,[0,1,2,4]].round(3),axis=0)][:5])
