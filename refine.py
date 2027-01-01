from model import *
from sklearn.svm import LinearSVC
def fit(q):
 heads=[]
 for mode,ng in [('word',(1,2)),('char',(3,5))]:
  v=TfidfVectorizer(analyzer=mode,ngram_range=ng,sublinear_tf=True,min_df=4,max_features=85000)
  x=v.fit_transform(canonical(q.text));y=q.variant.ne('human').values
  m=LinearSVC(C=2,random_state=5307,dual=True,max_iter=3000).fit(x,y)
  h=m.decision_function(x[~y]);heads.append((v,m,h.mean(),h.std()))
  print('fit',mode,flush=True)
 joblib.dump(heads,H/'refined.joblib',compress=3)
 put(H/'new_lock.json',{p:sha(H/p) for p in ['new_manifest.csv','extension.md','refine.py','refined.joblib','newdata.py','fit.json','adapter.joblib']})
def refined(t):
 d=score(t)
 for k,(v,m,u,s) in zip(['Word','Char'],joblib.load(H/'refined.joblib')):
  d[k]=(m.decision_function(v.transform(canonical(t)))-u)/s
 d['Dual']=(d.Word+d.Char)/2
 if (H/'discourse.joblib').exists():
  dv,dm,du,ds=joblib.load(H/'discourse.joblib')
  d['Discourse']=(dm.decision_function(dv.transform(canonical(t)))-du)/ds
 else:
  d['Discourse']=d.Hybrid
 d['HStar']=.20*d.Hybrid+.80*d.Discourse
 d['V52R']=.35*d.HStar+.15*d.Adapter+.50*d.Dual
 return d
def execute(st):
 q=pd.read_csv(H.parent/'more.csv.gz',keep_default_na=False)
 assert q.hash.tolist()==pd.read_csv(H/'new_manifest.csv').hash.tolist()
 q=q[q.stage==st].reset_index(drop=True)
 if st=='fit':return fit(q)
 for p,h in get(H/'new_lock.json').items():assert sha(H/p)==h
 if st=='test':
  l=get(H/'new_cuts.json');assert l['cal']==sha(H/'new_cal.csv') and l['lock']==sha(H/'new_lock.json')
 z=[]
 for j in range(0,len(q),400):
  z.append(refined(q.text.iloc[j:j+400]));print(st,j,flush=True)
 a=pd.concat(z,ignore_index=True);assert np.isfinite(a).all().all()
 pd.concat([q[['hash','variant']],a],axis=1).to_csv(H/('new_'+st+'.csv'),index=False)
 if st=='cal':
  k=int(np.flatnonzero(binom.cdf(np.arange(len(q)),len(q),.005)<=.05)[-1])
  put(H/'new_cuts.json',dict(k=k,lock=sha(H/'new_lock.json'),cal=sha(H/'new_cal.csv'),thresholds={n:float(np.sort(a[n])[-1-k]) for n in a}))
if __name__=='__main__':execute(sys.argv[1])
