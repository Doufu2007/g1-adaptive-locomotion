# Evaluation helpers copied from reviewed development functions only.
import numpy as np, torch, functools, hashlib, json
from pathlib import Path
from copy import deepcopy
from scripts.g1_claim_confirmation_20261126 import paired_runtime as rt,branch
from mjlab.tasks.registry import load_env_cfg
from mjlab.managers.event_manager import EventTermCfg
def rough(cfg,seed,slots):
 cfg.scene.terrain=deepcopy(load_env_cfg('Unitree-G1-Rough',play=True).scene.terrain)
 g=cfg.scene.terrain.terrain_generator
 g.seed=seed;g.curriculum=False;g.num_rows=2;g.num_cols=4;g.size=(32.,16.)
 r=deepcopy(g.sub_terrains['random_rough'])
 r.proportion,r.noise_range,r.noise_step=1.,(.02,.10),.02
 r.horizontal_scale,r.vertical_scale,r.border_width=.1,.005,.25
 g.sub_terrains={'random_rough':r}
 cfg.sim.mujoco.ccd_iterations=cfg.sim.contact_sensor_maxmatch=500
 cfg.sim.njmax,cfg.sim.nconmax=1500,128
 def assign(env,env_ids=None):
  ids=torch.arange(env.num_envs,device=env.device) if env_ids is None else env_ids
  t=env.scene.terrain
  idx=torch.as_tensor(slots,device=env.device)[ids]
  t.terrain_levels[ids]=idx//4;t.terrain_types[ids]=idx%4
  t.env_origins[ids]=t.terrain_origins[idx//4,idx%4]
 cfg.events.pop('randomize_terrain',None)
 cfg.events={'randomize_terrain':EventTermCfg(func=assign,mode='reset'),**cfg.events}
def install(cfg,case_ids,*,paired=False):
 assert len(set(case_ids))==len(case_ids) or (paired and list(case_ids)==list(range(8,16))*4)
 cfg.scene.num_envs=len(case_ids)
 def bind(event,stream):
  original=event.func
  @functools.wraps(original)
  def isolated(env,env_ids,**kw):
   ids=range(len(case_ids)) if env_ids is None else env_ids.tolist()
   with torch.random.fork_rng(devices=[torch.device(env.device)]):
    for slot in ids:
     seed=0+case_ids[slot]*10+stream
     torch.random.default_generator.manual_seed(seed)
     torch.cuda.manual_seed(seed)
     original(env,torch.tensor([slot],device=env.device),**kw)
  event.func=isolated
 for stream,name in enumerate(('foot_friction','base_com','encoder_bias')):
  bind(cfg.events[name],stream)
def resolve_initial_overlap(env,env_ids=None):
 # Only full synchronized initialization. Never advance another world on a partial reset.
 if env_ids is not None and len(env_ids)!=env.num_envs:return
 robot=env.scene['robot']
 env.scene.write_data_to_sim()
 env.sim.forward()
 pose=torch.cat([robot.data.root_link_pos_w,robot.data.root_link_quat_w],dim=1).clone()
 original=pose.clone()
 assignment=rt._contact_assignment(env,rt.terrain_tile_identity(env))
 def measure(lift):
  pose[:,2]=original[:,2]+torch.as_tensor(lift,dtype=pose.dtype,device=env.device)
  robot.write_root_link_pose_to_sim(pose)
  env.sim.forward()
  c=branch.native_contacts(env)
  g=c['geom']
  ids=np.isin(g,list(assignment['feet'])).any(1)&np.isin(g,list(assignment['terrain'])).any(1)
  depth=np.zeros(env.num_envs)
  assert np.isfinite(c['dist']).all()
  np.maximum.at(depth,c['worldid'][ids],-c['dist'][ids])
  return depth
 lo=np.zeros(env.num_envs)
 initial=measure(lo)
 hi=np.where(initial>0,.149,0.)
 print('initial peak',initial.max(),flush=True)
 assert measure(hi).max()<1e-5
 for _ in range(13):
  mid=(lo+hi)/2
  overlap=measure(mid)>0.
  lo=np.where(overlap,mid,lo)
  hi=np.where(overlap,hi,mid)
 lift=np.where(hi>0,hi+.0001,0.)
 assert lift.max()<.15
 assert measure(lift).max()<1e-5
 assert (pose[:,2]-original[:,2]).max()<.15
 torch.testing.assert_close(robot.data.root_link_pos_w[:,:2],original[:,:2])
 env.d5_start_lift=(pose[:,2]-original[:,2]).cpu().numpy().copy()
 print('lift range',env.d5_start_lift.min(),env.d5_start_lift.max(),flush=True)
