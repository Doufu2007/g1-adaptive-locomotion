"""Disjoint development geometry only. No official test sources or layouts."""
from dev_stage import *
from dev_streams import install
from candidate_layouts import boxes
from scripts.g1_claim_confirmation_20261126 import assets
from src.tasks.velocity.mdp.observations import _joint_positions_in_order
from src.tasks.velocity.phasor.data import G1_JOINT_ORDER
import mujoco,gc
root=out/'b1_cuda_actions'
root.mkdir(exist_ok=True)
source=out/'d5_off/normal1'
cal=json.loads((source/'calibration.json').read_text())
steps=np.cumsum(np.resize(np.load(source/'replay.npy').astype(float),400))
def rollout(case,mode,h):
 f=root/f'{case}_{mode}_{h}.npz'
 if f.exists():return
 with np.load(out/'b1_box_cuda'/f.name) as z:ref=z['trace']
 assert ref.shape[1]==137 and len(ref)>101
 cfg=gate._evaluation_config();cfg.seed=case
 install(cfg,[case])
 for axis in ['x','y','yaw']:cfg.events['reset_base'].params['pose_range'][axis]=(0.,0.)
 old=cfg.scene.spec_fn
 def make(spec):
  if old:old(spec)
  g=spec.geom('terrain');g.type=mujoco.mjtGeom.mjGEOM_BOX
  p0,p1=boxes(1.25,h)
  g.pos=p0[:3];g.size=p0[3:]
  spec.body('terrain').add_geom(name='b1_after',type=mujoco.mjtGeom.mjGEOM_BOX,pos=p1[:3],size=p1[3:])
 cfg.scene.spec_fn=make
 arm='clock_055' if mode=='clock' else 'phasor'
 cfg.observations['actor'].terms['phase'].params['period']=.55 if mode=='clock' else .6
 path=source/arm/'policy.onnx'
 assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads((source/arm/'done.json').read_text())['policy_sha256']
 policy=ort.InferenceSession(str(path),opt,providers=['CPUExecutionProvider'])
 runtime=branch.load_online(p/assets.E_RELATIVE,num_envs=1,device='cuda:0') if mode!='clock' else None
 env=ManagerBasedRlEnv(cfg=cfg,device='cuda:0')
 try:
  env.reset(seed=case+1000000)
  obj=env.scene['robot'];b=obj.data
  model=env.sim.mj_model
  np.testing.assert_allclose(b.root_link_pos_w[0,:2].detach().cpu().numpy(),0,atol=1e-5)
  assert model.body('terrain').id==1
  fid=feet(model);ground=[model.geom(k).id for k in ('terrain','b1_after')]
  dyn=[b.encoder_bias.clone().detach().cpu().numpy(),env.sim.model.body_ipos.clone().detach().cpu().numpy(),env.sim.model.geom_friction.clone().detach().cpu().numpy()]
  hist=[];contacts=[];fall=False
  for i in range(101):
   env.observation_manager._obs_buffer=None
   a=env.observation_manager.compute()['actor'].detach().cpu().numpy().copy()
   np.testing.assert_allclose(a[0,6:9],[.5,0,0],atol=1e-6)
   if runtime is not None:
    if i<=100 or mode=='live':
     q=_joint_positions_in_order(obj,b.joint_pos,G1_JOINT_ORDER)
     a[:,9:11]=runtime.observe(q,b.root_link_quat_w,i).detach().cpu().numpy()
     if i==100:anchor=np.arctan2(*a[0,9:11])
    else:
     theta=anchor+((i-100)*cal['constant_increment'] if mode=='constant' else steps[i-101])
     a[0,9:11]=[np.sin(theta),np.cos(theta)]
   action=ref[i:i+1,108:].astype(np.float32)
   x=np.r_[b.root_link_pos_w[0].detach().cpu().numpy(),b.root_link_quat_w[0].detach().cpu().numpy(),b.root_link_lin_vel_b[0].detach().cpu().numpy(),a[0],action[0]]
   assert np.isfinite(x).all()
   hist.append(x)
   c=branch.native_contacts(env)
   for k,(u,v) in enumerate(c['geom']):
    if c['dist'][k]>=c['includemargin'][k] or c['efc_address'][k,0]<0:continue
    if v in fid:u,v=v,u
    if u in fid and v in ground:
     contacts.append([i,int('right_foot' in model.geom(u).name),ground.index(v),*c['pos'][k]])
   _,_,term,trunc,_=env.step(torch.as_tensor(action,device=env.device))
   assert not bool(trunc[0])
   if bool(term[0]):fall=True;break
  assert contacts
  tmp=f.with_suffix('.tmp.npz')
  np.savez_compressed(tmp,trace=hist,contacts=contacts,fall=fall,bias=dyn[0],com=dyn[1],friction=dyn[2])
  tmp.rename(f)
  print(f.name,len(hist),fall,flush=True)
 finally:env.close()
if __name__=='__main__':
 with torch.inference_mode():
  for case in [20771001,20771002]:
   for h in [0.,.04,-.04]:
    for mode in ['live','clock']:
     rollout(case,mode,h);gc.collect()

rows=[]
for f in root.glob('*.npz'):
 with np.load(out/'b1_box_cuda'/f.name) as a,np.load(f) as b:
  assert all(np.array_equal(a[k],b[k]) for k in ('bias','com','friction'))
  assert len(b['trace'])==101 and not b['fall']
  delta=np.abs(a['trace'][:101]-b['trace'])
  assert (delta[:,108:]==0).all()
  steps=np.flatnonzero(delta[:,:10].max(axis=1))
  rows.append(dict(file=f.name,first_pose_or_velocity_change=int(steps[0]) if len(steps) else None,position_max_m=float(delta[:,:3].max()),orientation_max=float(delta[:,3:7].max()),velocity_max=float(delta[:,7:10].max())))
assert len(rows)==12
(root/'summary.json').write_text(json.dumps(rows,indent=2))
