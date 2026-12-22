"""OFF cohort only. Build configurations without running or authorizing rollouts."""
from dataclasses import replace
from pathlib import Path
import sys,hashlib
def zeros(env):
 import torch
 return torch.zeros(env.num_envs,2,device=env.device)
def install(rt):
 original=rt._native_configs
 if getattr(original,'off_adapter',False):return
 def config(loaded,seeds,arm):
  cfg,agent,eh,ah=original(loaded,seeds,arm)
  terms=cfg.observations['critic'].terms
  terms['phase']=replace(terms['phase'],func=zeros,params={})
  assert not cfg.commands['twist'].heading_command and 'foot_gait' not in cfg.rewards
  assert cfg.scene.num_envs==64 and agent['algorithm']['learning_rate']==1e-5
  assert agent['algorithm']['anchor_coefficient']==.1
  return cfg,agent,hashlib.sha256(('OFF_critic_zero_v1_'+eh).encode()).hexdigest(),ah
 config.off_adapter=True
 rt._native_configs=config
def budget():
 return dict(num_envs_per_cell=64,updates_per_cell=752,transitions_per_cell=1155072,
  initial_learning_rate=1e-5,checkpoint_interval_updates=50,
  training_terrain=dict(map_pack_seed=20420101,size_m=[32,16],noise_range_m=[.02,.1],noise_step_m=.02,
  horizontal_scale_m=.1,vertical_scale_m=.005,border_width_m=.25))
if __name__=='__main__':
 from four_a2_draft import draft
 sys.path.insert(0,str(Path('phasor').resolve()))
 from scripts.g1_claim_confirmation_20261126 import paired_runtime as rt
 rt._native()
 install(rt)
 row=draft()['jobs'][0]
 seeds={k:int(row[k]) for k in ('ppo_seed','critic_seed','rollout_seed')}
 loaded=dict(job=dict(runtime_controls=dict(learning_rate=1e-5)),protocol=dict(paired_training=budget()))
 pairs=set()
 for arm in rt.ARMS:
  cfg,agent,eh,ah=rt._native_configs(loaded,seeds,arm)
  assert cfg.observations['critic'].terms['phase'].func is zeros
  pairs.add((eh,ah))
 assert len(pairs)==1
 print('PASS four OFF configurations, no rollouts')
