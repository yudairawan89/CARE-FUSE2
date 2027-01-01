from pathlib import Path
import numpy as np, pandas as pd, joblib, sys
from scipy.sparse import save_npz,load_npz
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
H=Path(__file__).resolve().parent
def run(build):
 out=[]
 for n,(v,m,u,s) in zip(['Adapter','Word','Char'],[joblib.load(H/'adapter.joblib'),*joblib.load(H/'refined.joblib')]):
  f='fresh52' if n=='Adapter' else 'more'
  p=H/'features'/n
  if build:
   d=pd.read_csv(H.parent/(f+'.csv.gz'),keep_default_na=False).query("stage=='fit'").reset_index(drop=True)
   X=v.transform([' '.join(t.split()) for t in d.text])
   save_npz(str(p)+'.npz',X)
   z=d[['hash','variant']].copy()
   z['margin']=m.decision_function(X)
   z.to_csv(str(p)+'.csv',index=False)
  X=load_npz(str(p)+'.npz');z=pd.read_csv(str(p)+'.csv')
  y=z.variant.ne('human').values;r=m.decision_function(X)
  np.testing.assert_allclose(z.margin,r,atol=1e-8)
  np.testing.assert_allclose([u,s],[r[~y].mean(),r[~y].std()])
  manifest=pd.read_csv(H/('manifest.csv' if n=='Adapter' else 'new_manifest.csv')).query("stage=='fit'")
  assert z.hash.tolist()==manifest.hash.tolist()
  refit=clone(m).fit(X,y)
  err=np.max(abs(refit.decision_function(X)-r));assert err<0.001,err
  out.append([n,*X.shape,u,s,roc_auc_score(y,r),err])
 a=pd.DataFrame(out,columns='model rows features control_mean control_sd training_auc max_refit_error'.split())
 if build:a.to_csv(H/'training.csv',index=False)
 print(a.to_string(index=False))
if __name__=='__main__':run('--build' in sys.argv)
