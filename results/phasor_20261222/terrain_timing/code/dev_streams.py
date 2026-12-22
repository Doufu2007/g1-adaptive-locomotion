"""Development only: per-condition startup streams, independent of slot and batch."""
import functools,torch,hashlib,json,numpy as np
from pathlib import Path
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

