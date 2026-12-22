"""Disjoint development geometry only. No official test sources or layouts."""
from dev_stage import *
from dev_streams import install
from candidate_layouts import boxes
from scripts.g1_claim_confirmation_20261126 import assets
from src.tasks.velocity.mdp.observations import _joint_positions_in_order
from src.tasks.velocity.phasor.data import G1_JOINT_ORDER
import mujoco,gc
root=out/'b1_periods_cuda'
root.mkdir(exist_ok=True)
source=out/'d5_off/normal1'
cal=json.loads((source/'calibration.json').read_text())
steps=np.cumsum(np.resize(np.load(source/'replay.npy').astype(float),400))
def rollout(case,mode,h):
 f=root/f'{case}_{mode}_{h}.npz'
 if f.exists():return
 cfg=gate._evaluation_config();cfg.seed=case
 install(cfg,[case])
 for axis in ['x','y','yaw']:cfg.events['reset_base'].params['pose_range'][axis]=(0.,0.)
 old=cfg.scene.spec_fn
 def make(spec):
  if old:old(spec)
  g=spec.geom('terrain');g.type=mujoco.mjtGeom.mjGEOM_BOX
  p0,p1=boxes(1.25 if case<=20771002 else 1.425,h)
  g.pos=p0[:3];g.size=p0[3:]
  spec.body('terrain').add_geom(name='b1_after',type=mujoco.mjtGeom.mjGEOM_BOX,pos=p1[:3],size=p1[3:])
 cfg.scene.spec_fn=make
 arm=mode;assert arm in ('clock_055','clock_060','clock_070')
 cfg.observations['actor'].terms['phase'].params['period']=int(arm[-3:])/100
 path=source/arm/'policy.onnx'
 assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads((source/arm/'done.json').read_text())['policy_sha256']
 policy=ort.InferenceSession(str(path),opt,providers=['CPUExecutionProvider'])
 runtime=None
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
  for i in range(400):
   env.observation_manager._obs_buffer=None
   a=env.observation_manager.compute()['actor'].detach().cpu().numpy().copy()
   np.testing.assert_allclose(a[0,6:9],[.5,0,0],atol=1e-6)
   expected=2*np.pi*i*.02/(int(arm[-3:])/100)
   np.testing.assert_allclose(a[0,9:11],[np.sin(expected),np.cos(expected)],atol=5e-5)
   action=policy.run(None,{policy.get_inputs()[0].name:a})[0]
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
  for case in (20771001,20771002,20771003,20771004):
   for h in (0.,.04,-.04,.02,-.02):
    for mode in ('clock_060','clock_070','clock_055'):
     if mode=='clock_055' and abs(h)!=.02:continue
     rollout(case,mode,h);gc.collect()
   for h in (.02,-.02):
    import importlib
    module=importlib.import_module(('local_box_cuda' if case<=20771002 else 'local_box_edge_cuda') if root.name.endswith('cuda') else ('local_box_dev' if case<=20771002 else 'local_box_edge'))
    module.root=root
    for mode in ('live','constant','replay'):
     module.rollout(case,mode,h);gc.collect()
