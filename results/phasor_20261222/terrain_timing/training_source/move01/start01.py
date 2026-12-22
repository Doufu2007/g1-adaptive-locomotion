from worker01 import *
import subprocess,importlib.metadata as md
os.environ.update(MUJOCO_GL='egl',PYTHONUTF8='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',WANDB_MODE='disabled',PYTHONUNBUFFERED='1',CUDA_VISIBLE_DEVICES='0',PATH=str(base.parent/'env/bin')+':'+os.environ['PATH'])
mode=sys.argv[1];test=mode=='probe'
design=json.loads((base/'design.json').read_text())
assert all(md.version(k)==v for k,v in design['packages'].items())
h=sha256(base/'design.json');name='new_01'
job=dict(schema='off.migrated.a1',engineering_only=test,source_id=name,seed=20430001,output=str(base/('probe_run' if test else name)),protocol_sha256=h,overall_protocol_sha256=design['parent'],code_sha256=design['code'],num_envs=4096,steps=24,iterations=9901,checkpoint_interval=50,wall_cap_seconds=14400,segments=segment_plan())
def atomic(f,v):
 t=f.with_suffix('.pending');t.write_text(json.dumps(v,indent=2));t.replace(f)
if not test:
 assert 'RESTORE_OK' in (base/'probe.log').read_text()
 hand=json.loads((base/'handoff.json').read_text())
 assert all(hand[k]==v for k,v in design['original'].items())
 assert hand['completed_updates']==1500 and hand['collected_transitions']==1500*4096*24
 ck=base/'start.pt';ch=hand['final_checkpoint_sha256']
else:ck=base/'probe.pt';ch=design['probe_sha']
assert sha256(ck)==ch
path=base/'new_01.json'
if path.exists() and not json.loads(path.read_text())['engineering_only']:assert json.loads(path.read_text())==job
if not test and path.exists() and json.loads(path.read_text())['engineering_only']:path.rename(base/'probe_job.json')
atomic(path,job);digest=sha256(path)
arts={}
def report(status,r):
 row=dict(status=status,segment=r['segment_index'],updates=r['completed_updates'],saved=r.get('durable_completed_updates',0),init=r.get('initial_actor_sha256'),checkpoint=r.get('latest_checkpoint_sha256'))
 atomic(base/'state.json',dict(status=status,protocol=h,rows={name:row},artifacts=arts,utc=datetime.now(timezone.utc).isoformat()))
 print(status,row['updates'],flush=True)
for i in ([0] if test else range(1,7)):
 for j in range(4):
  f=Path(job['output'])/'segments'/job['segments'][i]['segment_id']/f'attempt_{j+1:02d}'/'manifest.json'
  if (base/'STOP').exists():sys.exit('stopped')
  if not f.parent.exists():
   proc=subprocess.Popen([sys.executable,'-B','-u',str(base/'worker01.py'),mode,digest,str(i),str(j),str(ck),ch],stdout=None if test else (base/'new_01.log').open('a'),stderr=subprocess.STDOUT)
   while proc.poll() is None:
    if not test and f.exists():
     try:report('RUNNING',json.loads(f.read_text()))
     except ValueError:pass
    time.sleep(5)
   assert proc.returncode==0
  rec=json.loads(f.read_text())
  assert rec['restored_state_verified'] and rec['restored_rng_verified'] and rec['job_sha256']==digest
  if test:
   assert rec['status']=='PROBE_ONLY';sys.exit(0)
  assert rec['status'] in ('COMPLETED','PARTIAL') and rec['resume_checkpoint_sha256']==ch
  ck=Path(rec['latest_checkpoint']);ch=rec['latest_checkpoint_sha256']
  assert sha256(ck)==ch and rec['completed_updates']==rec['durable_completed_updates']
  if rec['status']=='COMPLETED':
   assert rec['completed_updates']==min(9901,(i+1)*1500)
   for file in (ck,f,Path(rec['latest_policy'])):arts[str(file.relative_to(base))]=sha256(file)
   report('RUNNING',rec)
   break
 else:raise RuntimeError('attempt cap')
report('TRAINED_PENDING_GATE',rec)
