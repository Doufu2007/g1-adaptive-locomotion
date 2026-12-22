import os
from pathlib import Path
import sys,functools,itertools,json,hashlib
import numpy as np,torch,onnxruntime as ort
p=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(p))
from scripts.g1_claim_confirmation_20261126 import paired_runtime as rt,source_quality_v2 as gate
rt._native()
from mjlab.envs import ManagerBasedRlEnv
torch.set_num_threads(1)
out=Path(os.environ.get('PHASOR_DEV','phase_dev_v4'));out.mkdir(exist_ok=True)
opt=ort.SessionOptions();opt.intra_op_num_threads=opt.inter_op_num_threads=1
from scripts.g1_claim_confirmation_20261126 import branch
def feet(model):
 ids=[i for i in range(model.ngeom) if model.geom(i).name.split('/')[-1] in {f'{s}_foot{j}_collision' for s in ['left','right'] for j in range(1,8)}]
 assert len(ids)==14
 return ids
