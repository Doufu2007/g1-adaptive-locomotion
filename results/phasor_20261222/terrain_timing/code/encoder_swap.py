"""Disjoint development geometry only. No official test sources or layouts."""
from dev_stage import *
from dev_streams import install
from candidate_layouts import boxes
from scripts.g1_claim_confirmation_20261126 import assets
from src.tasks.velocity.mdp.observations import _joint_positions_in_order
from src.tasks.velocity.phasor.data import G1_JOINT_ORDER
import mujoco,gc
root=out/'b1_encoder_swap'
root.mkdir(exist_ok=True)
source=out/'d5_off/normal1'
cal=json.loads((source/'calibration.json').read_text())
steps=np.cumsum(np.resize(np.load(source/'replay.npy').astype(float),400))
from scripts.g1_stateful_phase import PhaseNet
from scripts.g1_stateful_online import OnlinePhase
hashes={20261025:'fdaad78ee4d923189f4291a0d9c8a02c0b726325d1caa2b96a2e76231c7848ca',20261027:'98efdfe9aa5e1c5acc9d7b8042237d88a063156f709469a646ef1706c4d91cde'}
def alternate(seed):
 ck=p/str(assets.E_RELATIVE).replace('20261026',str(seed))
 assert hashlib.sha256(ck.read_bytes()).hexdigest()==hashes[seed]
 state=torch.load(ck,map_location='cpu',weights_only=False)
 assert (state['seed'],state['completed_updates'],state['mode'],state['row'])==(seed,2000,'observer','observer_sensors_mixed')
 with torch.random.fork_rng(devices=[]):
  model=PhaseNet(64,'observer')
  model.load_state_dict(state['model'],strict=True)
 return OnlinePhase(model,state['mean'],state['std'],num_envs=1,device='cpu')
def rollout(case,seed,h):
 alt=alternate(seed)
 mode='live'
 refdir=out/('b1_box_dev' if case<=20771002 else 'b1_box_edge_dev')
 with np.load(refdir/f'{case}_live_{h}.npz') as z:
  ref=z['trace'];rc=z['contacts'];first=int(rc[rc[:,2]==1,0].min())
  phys=[z[k] for k in ['bias','com','friction']]
 assert first>100

 f=root/f'{case}_{seed}_{h}.npz'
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
 arm='clock_055' if mode=='clock' else 'phasor'
 cfg.observations['actor'].terms['phase'].params['period']=.55 if mode=='clock' else .6
 path=source/arm/'policy.onnx'
 assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads((source/arm/'done.json').read_text())['policy_sha256']
 policy=ort.InferenceSession(str(path),opt,providers=['CPUExecutionProvider'])
 runtime=branch.load_online(p/assets.E_RELATIVE,num_envs=1,device='cpu') if mode!='clock' else None
 env=ManagerBasedRlEnv(cfg=cfg,device='cpu')
 try:
  env.reset(seed=case+1000000)
  obj=env.scene['robot'];b=obj.data
  model=env.sim.mj_model
  np.testing.assert_allclose(b.root_link_pos_w[0,:2].numpy(),0,atol=1e-5)
  fid=feet(model);ground=[model.geom(k).id for k in ('terrain','b1_after')]
  dyn=[b.encoder_bias.clone().numpy(),env.sim.model.body_ipos.clone().numpy(),env.sim.model.geom_friction.clone().numpy()]
  assert all(np.array_equal(u,v) for u,v in zip(phys,dyn))
  hist=[];contacts=[];fall=False;native=[]
  for i in range(400):
   env.observation_manager._obs_buffer=None
   a=env.observation_manager.compute()['actor'].numpy().copy()
   np.testing.assert_allclose(a[0,6:9],[.5,0,0],atol=1e-6)
   q=_joint_positions_in_order(obj,b.joint_pos,G1_JOINT_ORDER)
   a[:,9:11]=runtime.observe(q,b.root_link_quat_w,i).numpy()
   altphase=alt.observe(q,b.root_link_quat_w,i).numpy()[0].copy()
   native.append(np.r_[a[0,9:11],altphase])
   if i==first+1:
    assert np.array_equal(np.array(hist),ref[:first+1])
    assert np.array_equal(np.array(contacts),rc[rc[:,0]<=first])
   if i>first:a[0,9:11]=altphase
   action=policy.run(None,{policy.get_inputs()[0].name:a})[0]
   x=np.r_[b.root_link_pos_w[0].numpy(),b.root_link_quat_w[0].numpy(),b.root_link_lin_vel_b[0].numpy(),a[0],action[0]]
   assert np.isfinite(x).all()
   hist.append(x)
   c=branch.native_contacts(env)
   for k,(u,v) in enumerate(c['geom']):
    if c['dist'][k]>=c['includemargin'][k] or c['efc_address'][k,0]<0:continue
    if v in fid:u,v=v,u
    if u in fid and v in ground:
     contacts.append([i,int('right_foot' in model.geom(u).name),ground.index(v),*c['pos'][k]])
   _,_,term,trunc,_=env.step(torch.as_tensor(action))
   assert not bool(trunc[0])
   if bool(term[0]):fall=True;break
  assert contacts
  tmp=f.with_suffix('.tmp.npz')
  np.savez_compressed(tmp,first=first,seed=seed,native=native,trace=hist,contacts=contacts,fall=fall,bias=dyn[0],com=dyn[1],friction=dyn[2])
  tmp.rename(f)
  print(f.name,len(hist),fall,flush=True)
 finally:env.close()
if __name__=='__main__':
 with torch.inference_mode():
  for idx in (1,4,2,3):
   for seed in (20261025,20261027):
    rollout(20771000+idx,seed,.04);gc.collect()
