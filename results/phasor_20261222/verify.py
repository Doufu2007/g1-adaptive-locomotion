from pathlib import Path
import csv,hashlib,statistics
p=Path(__file__).resolve().parent
for line in (p/'SHA256SUMS').read_text().splitlines():
 h,name=line.split('  ')
 if hashlib.sha256((p/name).read_bytes()).hexdigest()!=h: raise ValueError(name)
def read(name,n):
 rows=list(csv.DictReader((p/(name+'.csv')).open(encoding='utf8')))
 if len(rows)!=n: raise ValueError(name)
 return rows
g=read('gait2880',2880)
sets=[]
for mode in ['clock60','live','constant','replay']:
 r=[a for a in g if a['mode']==mode]
 keys={tuple(a[k] for k in ('train_seed','map_id','eval_seed','scenario')) for a in r}
 if len(keys)!=720 or len(r)!=720 or (sets and keys!=sets[0]): raise ValueError(mode)
 sets.append(keys)
 print(mode,sum(int(a['fall']) for a in r),'falls')
v=read('b3_verified_input',720)
if max(float(a['reproduction_mae']) for a in v)>1e-5: raise ValueError('reproduction')
for k in ['full','zero_gain','rate_060','no_conv_history']:
 print(k,statistics.mean(float(a[k]) for a in v if int(a['valid'])))
print('fresh max',max(float(a['reproduction_mae']) for a in read('fresh_checked',12)))
print('pilot falls',sum(int(a['fall']) for a in read('pilot100',100)))
print('reset frames',sum(int(a['n']) for a in read('b4_reset_probe',720)))
read('b2_roughness',30)
