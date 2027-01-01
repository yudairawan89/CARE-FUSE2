import sys
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H/'previous'))
from dev import *
from predict import predict
from scipy.stats import binom
def score(t):
 z=predict(t);x=np.column_stack([pooled(t),transform(joblib.load(M/'domain.joblib'),t)])
 g=margin(xm(),x).astype(float);p=get(P/'lock.json')
 h=.8*z+.2*(g-p['mu'][13])/p['sd'][13]
 vec,lr,u,s=joblib.load(H/'adapter.joblib')
 b=(lr.decision_function(vec.transform(canonical(t)))-u)/s
 return pd.DataFrame(dict(XGB=g,CARE=z,Hybrid=h,Adapter=b,V52=.8*h+.2*b))
def cut(x):
 k=np.flatnonzero(binom.cdf(np.arange(len(x)),len(x),.01)<=.05)[-1]
 return float(np.sort(x)[-1-k])
def run(mode):
 q=pd.read_csv(H.parent/'fresh52.csv.gz',keep_default_na=False)
 assert q.hash.tolist()==pd.read_csv(H/'manifest.csv').hash.tolist()
 a=q[q.stage==mode].reset_index(drop=True)
 if mode=='fit':
  vec=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=4,max_features=75000,sublinear_tf=True)
  x=vec.fit_transform(canonical(a.text));y=a.variant.ne('human').values
  lr=LogisticRegression(C=5,solver='liblinear',max_iter=500,random_state=5307).fit(x,y)
  b=lr.decision_function(x[~y]);joblib.dump((vec,lr,b.mean(),b.std()),H/'adapter.joblib',compress=3)
  put(H/'fit.json',{n:sha(H/n) for n in ['adapter.joblib','model.py','prep.py','manifest.csv','plan.md']});return
 for n,v in get(H/'fit.json').items():assert sha(H/n)==v
 if mode=='test':
  for n,v in get(H/'cal_lock.json').items():assert sha(H/n)==v
 z=[]
 for i in range(0,len(a),250):
  z.append(score(a.text.iloc[i:i+250]));print(mode,i,flush=True)
 d=pd.concat([a.drop(columns='text'),pd.concat(z,ignore_index=True)],axis=1);assert np.isfinite(d.iloc[:,-5:]).all().all()
 d.to_csv(H/(mode+'.csv'),index=False)
 if mode=='cal':
  put(H/'cuts.json',{s:{n:cut(r[n].values) for n in d.columns[-5:]} for s,r in d.groupby('source')})
  put(H/'cal_lock.json',{n:sha(H/n) for n in ['cuts.json','fit.json','cal.csv']})
if __name__=='__main__':run(sys.argv[1])
