"""Dev only. Check one training change on in-memory copies. No jobs, policy updates or protocol edits."""
from copy import deepcopy
from dataclasses import asdict
import sys
from push_history_audit import repo,write
from four_off_config import budget,install

def expanded(original):
 cfg=deepcopy(original)
 event=cfg.events['push_robot']
 assert event.func.__name__=='push_by_setting_velocity'
 assert tuple(event.interval_range_s)==(5.,6.)
 v=event.params['velocity_range']
 assert tuple(v['y'])==(-.5,.5)
 v['y']=(-.7,.7)
 return cfg

def check():
 sys.path.insert(0,str(repo))
 from scripts.g1_claim_confirmation_20261126 import paired_runtime as rt
 rt._native()
 install(rt)
 seeds=dict(ppo_seed=20434001,critic_seed=20432001,rollout_seed=20433001)
 # Configuration shape only. No terrain is sampled.
 data=dict(job=dict(runtime_controls=dict(learning_rate=1e-5)),protocol=dict(paired_training=budget()))
 rows=[];shared=set()
 for arm in rt.ARMS:
  base,agent,eh,ah=rt._native_configs(data,seeds,arm)
  def signature(x):return rt.canonical_sha256(asdict(x))
  initial=signature(base)
  alt=expanded(base)
  assert initial==signature(base) and signature(alt)!=initial
  altered=asdict(alt)
  altered['events']['push_robot']['params']['velocity_range']['y']=(-.5,.5)
  assert rt.canonical_sha256(altered)==initial
  assert rt.canonical_sha256(agent)==ah
  shared.add((eh,ah))
  for cfg,tag in [(base,'original'),(alt,'dev_wider_y')]:
   event=cfg.events['push_robot']
   lo,hi=event.params['velocity_range']['y']
   dt=cfg.sim.mujoco.timestep*cfg.decimation
   assert dt==.02 and agent['num_steps_per_env']==24
   rows.append(dict(scope='configuration_only',arm=arm,setting=tag,y_min=lo,y_max=hi,
                    min_interval_s=event.interval_range_s[0],max_interval_s=event.interval_range_s[1],
                    step_s=dt,steps_per_update=agent['num_steps_per_env'],updates=agent['max_iterations']))
 assert len(shared)==1 and len(rows)==8
 write('push_preflight',rows)
 print('PASS 4 arms x 2 settings, only world Y push range differs per arm. No rollouts.')
if __name__=='__main__':check()
