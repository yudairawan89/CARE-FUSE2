"""CARE-Lite uses two fitted SVM margins and the earlier logistic margin."""
from pathlib import Path
import sys,joblib,numpy as np,pandas as pd,json
H=Path(__file__).resolve().parent
class Compact:
 def __init__(self):
  self.heads=[*joblib.load(H/'refined.joblib'),joblib.load(H/'adapter.joblib')]
  c=pd.read_csv(H/'new_cal.csv',float_precision='round_trip')
  self.cutoff=float(np.sort(.8*c.Dual+.2*c.Adapter)[-3])
 def score(self,text):
  t=[' '.join(x.split()) for x in text]
  if any(len(x.split())<25 for x in t):raise ValueError('At least 25 words per document are required.')
  w,k,a=[(m.decision_function(v.transform(t))-u)/s for v,m,u,s in self.heads]
  return .8*((w+k)/2)+.2*a
if __name__=='__main__':
 import time,resource
 model=Compact()
 if sys.argv[1:]==['--profile']:
  text=pd.read_csv(H.parent/'more.csv.gz',keep_default_na=False).query("stage=='test'").text.iloc[:120].tolist()
  d=pd.read_csv(H/'new_test.csv',float_precision='round_trip').iloc[:120]
  ref=.8*d.Dual+.2*d.Adapter
  model.score(text[:2]);cost=[]
  for run in range(3):
   a=time.process_time();b=time.perf_counter()
   y=[model.score([t])[0] for t in text]
   cost.append([(time.process_time()-a)*1000/120,(time.perf_counter()-b)*1000/120])
   np.testing.assert_allclose(y,ref,atol=1e-6)
  (H/'runtimeLite.json').write_text(json.dumps(dict(mode='CARE-Lite',ms_cpu_wall=cost,peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),indent=2))
 else:
  for path in sys.argv[1:]:
   v=model.score([Path(path).read_text()])[0]
   print(json.dumps(dict(model='CARE-Lite',score=v,cutoff=model.cutoff,flag=bool(v>model.cutoff))))
