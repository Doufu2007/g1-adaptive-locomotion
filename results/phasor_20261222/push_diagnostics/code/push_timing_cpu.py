"""Post-hoc D5 push debug only. Fixed policy and encoder. Oracle push time, no scoring or fitting.
Original 8 development worlds; compare 0, +/-0.10 cycle ramp for each 0, +/-0.6.
At step 250 perturb root velocity. Steps 251..264 offset Actor phase only.
Retain all early failures. Primary diagnostic 2s, follow-up 4s. No formal cases.
"""
from pathlib import Path
import sys,os,json,hashlib,csv
out=Path(os.environ.get('PHASOR_DEV','phase_dev_v4'))
p=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(out.parent/'four_eval_dev/engine_probe/engine'),str(p)]
from scripts.g1_claim_confirmation_20261126 import paired_runtime as rt,source_quality_v2 as gate,branch
np,torch=rt._native()
import mujoco_warp,onnxruntime as ort
assert Path(mujoco_warp.__file__).is_relative_to(out.parent/'four_eval_dev/engine_probe/engine')
from mjlab.envs import ManagerBasedRlEnv
from four_eval_helpers import install,rough,resolve_initial_overlap
torch.set_num_threads(1)
opt=ort.SessionOptions();opt.intra_op_num_threads=opt.inter_op_num_threads=1
def feet(model):
 ids=[i for i in range(model.ngeom) if model.geom(i).name.split('/')[-1] in {f'{s}_foot{j}_collision' for s in ('left','right') for j in range(1,8)}]
 assert len(ids)==14
 return ids
probe=out/'push_timing_cpu_v1'
from scripts.g1_claim_confirmation_20261126 import assets
from src.tasks.velocity.mdp.observations import _joint_positions_in_order
from src.tasks.velocity.phasor.data import G1_JOINT_ORDER

import csv
d5=out/'d5_off'
armdir=d5/'normal1'
def one(mode):
 lockpath=armdir/'validation_lock.json'
 lock=json.loads(lockpath.read_text())
 assert len(lock['records'])==120 and lock['scope']=='D5 engineering only'
 for arm in ('clock_055','clock_060','clock_070'):
  assert hashlib.sha256((armdir/f'val_{arm}.npz').read_bytes()).hexdigest()==lock['raw'][arm]
 policy=lock['selected'] if mode=='selected_clock' else 'phasor'
 assert lock['weight']==hashlib.sha256((armdir/lock['selected']/'policy.onnx').read_bytes()).hexdigest()
 runtime=branch.load_online(p/assets.E_RELATIVE,num_envs=8,device='cpu') if policy=='phasor' else None
 on=0
 pack=20420013
 assert mode=='phasor_live'
 probe.mkdir(exist_ok=False)
 cal=json.loads((armdir/'calibration.json').read_text())
 assert cal['source_sha256']==hashlib.sha256((armdir/'calibration_raw.npz').read_bytes()).hexdigest()
 assert cal['by_training_seed']['engineering_only']['n_reference_frames']>0
 replay=np.load(armdir/'replay.npy')
 assert len(replay)==sum(cal['replay_lengths']) and np.isclose(replay.mean(),cal['constant_increment'])
 rows=[r for r in csv.DictReader((d5/'episode_plan.csv').open()) if r['stage']=='D5_test' and r['arm']==mode]
 assert len(rows)==40 and all(r['heading']=='off' and int(r['pack_seed'])==pack for r in rows)
 assert all(r['branch_step']==('250' if runtime else '') and r['push_step']==('250' if float(r['delta_vy_mps']) else '') for r in rows)
 increments=np.cumsum(np.resize(replay.astype(float),750))
 for j in range(8):
  g=[r for r in rows if int(r['tile'])==j]
  assert len(g)==5 and {float(r['delta_vy_mps']) for r in g}=={0,.3,-.3,.6,-.6}
  assert len({(r['physics_id'],r['reset_seed']) for r in g})==1
 rows=sorted([r for r in rows if not float(r['delta_vy_mps'])],key=lambda r:int(r['tile']))
 for m in [mode]:
  cohort=[r for r in csv.DictReader((d5/'episode_plan.csv').open()) if r['stage']=='D5_test' and r['arm']==m]
  assert len(cohort)==40
  for r in cohort:
   base=rows[int(r['tile'])]
   assert all(r[k]==base[k] for k in ['pack_seed','physics_id','reset_seed','heading','branch_step','horizon_s'])
   assert r['push_step']==('250' if float(r['delta_vy_mps']) else '')
  assert len({(r['tile'],float(r['delta_vy_mps'])) for r in cohort})==40
 cases=[int(r['physics_id']) for r in rows]
 assert all(int(r['reset_seed'])==c+1000000 for c,r in zip(cases,rows))
 cfg=gate._evaluation_config();cfg.seed=pack
 if runtime is None:cfg.observations['actor'].terms['phase'].params['period']=int(policy[-3:])/100
 install(cfg,cases);rough(cfg,pack,list(range(8)))
 env=ManagerBasedRlEnv(cfg=cfg,device='cpu')
 try:
  for i,case in enumerate(cases):env.reset(seed=case+1000000,env_ids=torch.tensor([i],device='cpu'))
  obj=env.scene['robot'];b=obj.data;start=b.root_link_pos_w.clone()
  identity=rt.terrain_tile_identity(env);ass=rt._contact_assignment(env,identity)
  pose=start.clone();resolve_initial_overlap(env)
  env.sim.sense()
  lift=env.d5_start_lift
  start=b.root_link_pos_w.clone()
  pose[:,2]+=torch.as_tensor(lift,device=pose.device);torch.testing.assert_close(start,pose)
  assert ass['assigned']==[t['geom_id'] for t in identity['tiles']]
  assert (start[:,:2]-env.scene.env_origins[:,:2]).abs().max()<.501
  initial=[x.cpu().numpy().copy() for x in [start,b.root_link_quat_w,b.joint_pos,b.encoder_bias,env.sim.model.body_ipos,env.sim.model.geom_friction]]
  assert all(len(np.unique(x.reshape(8,-1),axis=0))==8 for x in initial[3:])
  alive=np.ones(8,bool);hist=[];ends=np.full(8,450);fell=np.zeros(8,bool)
  terminal_log=[];exposure=[];contact=[];push=np.zeros(8)
  receipts=[]
  for arm in ['clock_055','clock_060','clock_070','phasor']:
   rec=json.loads((armdir/arm/'done.json').read_text())
   path=armdir/arm/'policy.onnx'
   digest=hashlib.sha256(path.read_bytes()).hexdigest()
   assert rec['policy_sha256']==digest and rec['cell_id']==arm and rec['steps']==48 and rec['minibatches']==40
   assert not set(identity['tile_sha256']).intersection(rec['tiles'])
   for key in ('tiles','initial_actor_sha256','initial_critic_sha256','initial_rng_sha256','physics_sha256','initial_state_sha256','body_observation_sha256'):
    if receipts:assert receipts[0][key]==rec[key]
   receipts.append(rec)
  for file in Path('phase_evidence/maps1221').glob('*.json'):
   assert not set(json.loads(file.read_text(encoding='utf-8-sig')).get('tile_sha256',[])).intersection(identity['tile_sha256'])
  path=armdir/policy/'policy.onnx'
  digest=hashlib.sha256(path.read_bytes()).hexdigest()
  model=ort.InferenceSession(str(path),opt,providers=['CPUExecutionProvider'])
  with np.load(armdir/'calibration_raw.npz') as z:
   assert not set(z['tiles']).intersection(identity['tile_sha256'])
  for arm in lock['raw']:
   with np.load(armdir/f'val_{arm}.npz') as oldval:
    assert not set(oldval['tiles']).intersection(identity['tile_sha256'])
  print('start test',mode,flush=True)
  for old in list(out.glob("D1z_*_0_0_0.npz"))+list(out.glob("indep_*.npz")):
   with np.load(old) as z:
    if old.name.startswith(f"indep_{pack}_"):np.testing.assert_array_equal(identity["tile_sha256"],z["tiles"])
    else:assert not set(identity["tile_sha256"]).intersection(z["tiles"].tolist())
  assert len(set(identity['tile_sha256']))==8
  def run(lo,hi,dy):
   nonlocal push,alive,fell,anchor
   for i in range(lo,hi):
    if i==250:
     prev=b.root_link_vel_w.clone();vel=prev.clone()
     vel[:,1]+=torch.tensor(alive,device='cpu')*dy
     obj.write_root_link_velocity_to_sim(vel);env.sim.forward();env.sim.sense()
     push_pair[:]=torch.stack([prev,b.root_link_vel_w]).cpu().numpy()
     push=(b.root_link_vel_w-prev)[:,1].cpu().numpy()
     np.testing.assert_allclose(push,dy*alive,atol=1e-5)
    w,x,y,z=b.root_link_quat_w.T
    yaw=torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
    cmd=env.command_manager.get_command('twist')
    cmd[:,2]=(-.5*yaw).clamp(-1,1)*on
    env.observation_manager._obs_buffer=None
    a=env.observation_manager.compute()['actor']
    torch.testing.assert_close(a[:,6:9],cmd)
    arr=a.cpu().numpy().copy()
    if runtime is not None:
     if i<=250 or mode=='phasor_live':
      q=_joint_positions_in_order(obj,b.joint_pos,G1_JOINT_ORDER)
      arr[:,9:11]=runtime.observe(q.cpu(),b.root_link_quat_w.cpu(),i).numpy()
      if i==250:anchor=np.arctan2(arr[:,9].astype(float),arr[:,10])
     else:
      th=anchor+((i-250)*cal['constant_increment'] if mode=='phasor_constant' else increments[i-251])
      arr[:,9:11]=np.column_stack([np.sin(th),np.cos(th)])
     if 250<i<265 and delta!=0:
      j=i-250
      inc=delta*2*np.pi*min(j/5.,1.,(15-j)/5.)
      theta=np.arctan2(arr[:,9].astype(float),arr[:,10])+inc
      arr[:,9:11]=np.column_stack((np.sin(theta),np.cos(theta)))
     a=torch.as_tensor(arr,device='cpu')
    if i==250:check.append(arr.copy())
    acts=np.concatenate([model.run(None,{model.get_inputs()[0].name:v[None]})[0] for v in arr])
    assert np.isfinite(acts).all()
    hist.append(torch.cat([b.root_link_pos_w-start,yaw[:,None],b.root_link_lin_vel_b,b.root_link_quat_w,a,torch.as_tensor(acts,device='cpu')],1).cpu().numpy())
    c=branch.native_contacts(env)
    e=rt.assigned_contact_exposure(c,feet=ass['feet'],terrain=ass['terrain'],assigned=ass['assigned'],bounds=ass['bounds'])
    exposure.append([e['foot_terrain_total'],e['assigned_interior_total']])
    ix=np.asarray(e['selected_indices'],int)
    ix=ix[(c['dist'][ix]<c['includemargin'][ix])&(c['efc_address'][ix,0]>=0)]
    ix=ix[alive[c['worldid'][ix]]]
    if len(ix):
     model0=env.sim.mj_model
     ids=feet(model0)
     g=c['geom'][ix]
     f=np.where(np.isin(g[:,0],ids),g[:,0],g[:,1])
     assert np.isin(f,ids).all()
     bodies=obj.indexing.body_ids.tolist()
     k=np.array([bodies.index(int(model0.geom_bodyid[h])) for h in f])
     w=c['worldid'][ix]
     pos=c['pos'][ix]
     r=pos-b.body_link_pos_w.cpu().numpy()[w,k]
     v=b.body_link_lin_vel_w.cpu().numpy()[w,k]+np.cross(b.body_link_ang_vel_w.cpu().numpy()[w,k],r)
     import warp as wp_sync, time
     assert str(env.device)=='cpu'
     frame=env.sim.wp_data.contact.frame.numpy()[ix].reshape(-1,3,3).copy()
     normal=frame[:,0,:]
     norms=np.linalg.norm(normal,axis=1)
     if not np.allclose(norms,1.,atol=1e-4,rtol=1e-7):
      # No discarded contact, synthetic normal, or silently counted slip.
      path=out/f'contact_fault_{pack}_{policy}_{i}_{time.time_ns()}.npz'
      np.savez_compressed(path,dy=dy,step=i,selected=ix,frame=frame,trace=hist,
                          qpos=env.sim.wp_data.qpos.numpy(),qvel=env.sim.wp_data.qvel.numpy(),
                          **c)
      print('Invalid contact, batch quarantined',path.name,flush=True)
     np.testing.assert_allclose(np.linalg.norm(normal,axis=1),1.,atol=1e-4)
     vt=np.linalg.norm(np.cross(v,normal),axis=1)
     assert np.isfinite(vt).all()
     side=[int('right_foot' in model0.geom(h).name) for h in f]
     contact.append(np.column_stack([np.full(len(ix),i),w,f,side,pos,normal,v,vt]))
    _,_,term,trunc,_=env.step(torch.as_tensor(acts,device='cpu'))
    terminal_log.append(torch.stack([term,trunc],dim=-1).cpu().numpy().copy())
    fell|=term.cpu().numpy()&alive
    done=(term|trunc).cpu().numpy()&alive;ends[done]=i+1;alive[done]=False
    if not alive.any():break
  anchor=None;check=[]
  run(0,250,0)
  import copy,warp as wp,random
  if runtime:encoder=copy.deepcopy((runtime.history,runtime.previous_q,runtime.previous_quat,runtime.phase,runtime.output,runtime.last_stamp,runtime.update_counts,runtime.initialized))
  prefix=copy.deepcopy((hist,exposure,contact,alive,ends,fell,terminal_log))
  d=env.sim.wp_data
  sim={k:wp.clone(getattr(d,k)) for k in ('time','qpos','qvel','act','qacc_warmstart','ctrl','qfrc_applied','xfrc_applied','eq_active','mocap_pos','mocap_quat') if getattr(d,k).size}
  saved=[]
  def capture(o):
   for k,v in vars(o).items():
    if isinstance(v,torch.Tensor):saved.append((o,k,v.clone()))
    elif isinstance(v,(int,float,bool)):saved.append((o,k,v))
  for ob in [env,env.action_manager,env.command_manager,*env.action_manager._terms.values(),env.command_manager.get_term('twist'),env.termination_manager]:
   capture(ob)
  rng=(torch.get_rng_state(),torch.cuda.get_rng_state(),random.getstate(),np.random.get_state())
  expected=copy.deepcopy(branch.simulation_state(d))
  staged=[]
  print('development prefix complete',flush=True)
  for label,delta in [('live',0.),('null_live',0.),('delay',-.1),('advance',.1)]:
   check=[]
   dst=probe/f'{label}.npz'
   payload={}
   for name,dy in [('null',0),('zero',0),('plus',.6),('minus',-.6)]:
    if runtime:runtime.history,runtime.previous_q,runtime.previous_quat,runtime.phase,runtime.output,runtime.last_stamp,runtime.update_counts,runtime.initialized=copy.deepcopy(encoder)
    hist,exposure,contact,alive,ends,fell,terminal_log=copy.deepcopy(prefix)
    for k,v in sim.items():wp.copy(getattr(d,k),v)
    for ob,k,v in saved:
     if torch.is_tensor(v):getattr(ob,k).copy_(v)
     else:setattr(ob,k,v)
    torch.set_rng_state(rng[0]);torch.cuda.set_rng_state(rng[1]);random.setstate(rng[2]);np.random.set_state(rng[3])
    for k,v in branch.simulation_state(d).items():np.testing.assert_array_equal(v,expected[k])
    env.sim.forward();env.sim.sense()
    push_pair=np.zeros((2,8,6));push=np.zeros(8)
    if alive.any():run(250,251 if name=='null' else 450,dy)
    if name=='null':continue
    if name=='zero' and check:np.testing.assert_allclose(check[0],check[1],atol=1e-5,rtol=0)
    payload.update({name+'_'+k:v for k,v in dict(terminal=terminal_log,push_pair=push_pair,trace=hist,contacts=np.concatenate(contact),exposure=exposure,ends=ends,alive=alive,fell=fell,push=push).items()})
    print(pack,label,name,alive.sum(),flush=True)
   tmp=dst.with_suffix('.tmp.npz')
   np.savez_compressed(tmp,driver_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),plan_sha=hashlib.sha256((d5/'episode_plan.csv').read_bytes()).hexdigest(),lock_sha=hashlib.sha256(lockpath.read_bytes()).hexdigest(),mode=label,delta=delta,**payload,check=check,lift=lift,tiles=identity['tile_sha256'],cases=cases,weight=digest,**{f'init{j}':v for j,v in enumerate(initial)})
   tmp.rename(dst)

 finally:env.close()

if __name__=='__main__':
 with torch.inference_mode():one('phasor_live')
