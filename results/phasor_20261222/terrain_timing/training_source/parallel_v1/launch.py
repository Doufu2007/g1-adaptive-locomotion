from parallel_segment import *
import subprocess,importlib.metadata as md
os.environ.update(MUJOCO_GL='egl',PYTHONUTF8='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',WANDB_MODE='disabled',PYTHONUNBUFFERED='1',CUDA_VISIBLE_DEVICES='0',PATH=str(base.parent/'env/bin')+':'+os.environ['PATH'])
design=json.loads((base/'design.json').read_text())
assert all(md.version(k)==v for k,v in design['packages'].items())
assert shutil.disk_usage(base).free>23*1024**3
h=sha256(base/'design.json')
def write(path,data):
 if path.exists():assert json.loads(path.read_text())==data
 else:
  with path.open('x') as f:json.dump(data,f,indent=2)
jobs={};ps={};art={};rows={}
for name,seed in design['seeds'].items():
 path=base/(name+'.json')
 job=dict(schema='off.parallel.a1',engineering_only=False,source_id=name,seed=seed,output=str(base/name),protocol_sha256=h,overall_protocol_sha256=design['parent'],code_sha256=design['code'],num_envs=4096,steps=24,iterations=9901,checkpoint_interval=50,wall_cap_seconds=14400,segments=segment_plan())
 write(path,job);jobs[name]=sha256(path);load_execution_job(path,jobs[name])
write(base/'lock.json',dict(protocol=h,jobs=jobs))
def advance(name):
 folder=base/name;prev=None
 for i in range(7):
  for j in range(4):
   f=folder/'segments'/f'segment_{i+1:02d}'/f'attempt_{j+1:02d}'/'manifest.json'
   if not f.parent.exists():
    if (base/'STOP').exists():return
    args=[sys.executable,'-B','-u',str(base/'parallel_segment.py'),name,jobs[name],str(i),str(j)]
    if prev:args.append(str(prev))
    ps[name]=subprocess.Popen(args,stdout=(base/(name+'.log')).open('a'),stderr=subprocess.STDOUT)
    return
   r=json.loads(f.read_text())
   assert r['job_sha256']==jobs[name] and r['status'] in ('PARTIAL','COMPLETED')
   assert r['completed_updates']==r['durable_completed_updates'] and sha256(r['latest_checkpoint'])==r['latest_checkpoint_sha256']
   if prev:assert r['restored_state_verified'] and r['restored_rng_verified']
   prev=f
   if r['status']=='COMPLETED':
    assert r['completed_updates']==job['segments'][i]['end_update']
    for key in ('latest_checkpoint','latest_policy'):
     dst=Path(r[key]);assert sha256(dst)==r[key+'_sha256']
     art[str(dst.relative_to(base))]=r[key+'_sha256']
    art[str(f.relative_to(base))]=sha256(f)
    break
  else:raise RuntimeError('attempt budget exhausted')
 assert r['completed_updates']==9901 and r['collected_transitions']==973307904
 rows[name]=dict(status='TRAINED_PENDING_GATE',updates=9901,saved=9901)
def report(status):
 data=dict(status=status,protocol=h,rows=rows,artifacts=art,utc=datetime.now(timezone.utc).isoformat())
 tmp=base/'state.tmp';tmp.write_text(json.dumps(data,indent=2));tmp.replace(base/'state.json')
 print(data['utc'],status,[(n,x['updates']) for n,x in rows.items()],flush=True)
for name in jobs:
 advance(name);time.sleep(.5)
while ps:
 for name,proc in list(ps.items()):
  files=sorted((base/name).glob('segments/segment_*/attempt_*/manifest.json'))
  if files:
   try:r=json.loads(files[-1].read_text())
   except ValueError:continue
   rows[name]=dict(status=r['status'],updates=r['completed_updates'],saved=r.get('durable_completed_updates',0),segment=r['segment_index'],init=r.get('initial_actor_sha256'),checkpoint=r.get('latest_checkpoint_sha256'))
  rc=proc.poll()
  if rc is not None:
   del ps[name]
   if rc:
    rows[name]=dict(status='TECHNICAL_STOP',updates=rows.get(name,{}).get('updates',0),rc=rc)
   elif not (base/'STOP').exists():
    try:advance(name)
    except Exception:traceback.print_exc();rows[name]['status']='TECHNICAL_STOP'
 report('RUNNING')
 if ps:time.sleep(12)
report('STOPPED' if (base/'STOP').exists() else 'REVIEW')
