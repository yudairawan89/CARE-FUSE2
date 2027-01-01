from pathlib import Path
import numpy as np,pandas as pd,json,hashlib,sys
from scipy.stats import binomtest,binom
from sklearn.metrics import roc_auc_score
H=Path(__file__).resolve().parent
def get(f):return json.loads((H/f).read_text())
def read(f):return pd.read_csv(H/(f+'.csv'),float_precision='round_trip')
def rates(x):
 a=int(x.sum());n=len(x);ci=binomtest(a,n).proportion_ci()
 return [a,n,a/n,ci.low,ci.high]
def compute():
 for f in ['fit.json','cal_lock.json']:
  for p,v in get(f).items():assert hashlib.sha256((H/p).read_bytes()).hexdigest()==v
 m=read('manifest');assert m.hash.is_unique and m.groupby('group').stage.nunique().max()==1
 assert set(m.hash).isdisjoint(read('previous/data/manifest').text_sha256)
 c=read('cal');t=read('test');assert len(c)==1400 and len(t)==3556
 for q in [c,t]:pd.testing.assert_frame_equal(q.iloc[:,:6],m[m.stage==q.stage.iloc[0]].reset_index(drop=True))
 old=get('previous/protocol/calibration.json')['cuts'];out=[];contr=[];flag=t.iloc[:,:6].copy()
 for source,d in t.groupby('source'):
  ref=c[c.source==source];assert ref.variant.eq('human').all()
  local=get('cuts.json')[source];k=np.flatnonzero(binom.cdf(np.arange(len(ref)),len(ref),.01)<=.05)[-1]
  settings={}
  for n,h in local.items():
   assert h==np.sort(ref[n])[-k-1]
   settings[n]=(n,h)
   if n in old:
    settings[n+'_old']=(n,old[n]);settings[n+'_guard']=(n,max(old[n],h))
  for name,(col,h) in settings.items():flag.loc[d.index,name]=(d[col]>h).astype(int)
  for v,g in d.groupby('variant'):
   x=flag.loc[g.index]
   for name,(col,h) in settings.items():
    auc=np.nan
    if v!='human':
     y=d[d.variant=='human'].set_index('group').loc[g.group,col]
     auc=roc_auc_score(np.repeat([0,1],len(y)),np.r_[y,g[col]])
    out.append([source,v,name,h,*rates(x[name]),auc])
   for l,b in [('Hybrid','Hybrid_old'),('Hybrid_guard','Hybrid_old'),('V52','Hybrid'),('V52','XGB'),('Hybrid','XGB')]:
    delta=(x[l]-x[b]).astype(int).values;w=int(sum(delta>0));loss=int(sum(delta<0))
    dist=np.random.default_rng(5307).multinomial(len(g),[w/len(g),loss/len(g),1-(w+loss)/len(g)],size=10000)
    ci=np.quantile((dist[:,0]-dist[:,1])/len(g),[.025,.975])
    contr.append([source,v,l,b,w,loss,delta.mean(),*ci,binomtest(w,w+loss).pvalue if w+loss else 1.])
 for col in flag.columns[6:]:flag[col]=flag[col].astype(int)
 return {'metrics':pd.DataFrame(out,columns='source variant model threshold hits n rate lo hi auc'.split()),'paired':pd.DataFrame(contr,columns='source variant method reference new lost difference lo hi p'.split()),'flags':flag}
if __name__=='__main__':
 for k,x in compute().items():
  if '--verify' in sys.argv:pd.testing.assert_frame_equal(read(k),x,check_exact=False,atol=1e-10,rtol=1e-9)
  else:x.to_csv(H/(k+'.csv'),index=False)
 print('PASS')
