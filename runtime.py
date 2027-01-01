from refine import *
import resource,time,platform
mode=sys.argv[1]
texts=pd.read_csv(H.parent/'more.csv.gz',keep_default_na=False).query("stage=='test'").text.iloc[:120].tolist()
heads=joblib.load(H/'refined.joblib')
def dual(t):
 return np.mean([(m.decision_function(v.transform(canonical(t)))-u)/s for v,m,u,s in heads],axis=0)
if mode=='R':
 vec,lr,u,s=joblib.load(H/'adapter.joblib')
 dv,dm,du,ds=joblib.load(H/'discourse.joblib')
 pack=[joblib.load(M/f'pair{k}.joblib') for k in range(3)];dom=joblib.load(M/'domain.joblib');tree=xm();legacy=joblib.load(M/'legacy.joblib')
 from sklearn.preprocessing import normalize
 import pool
 p=get(P/'lock.json')
 def full(t):
  raws=[]
  for v,w,mods in pack:
   x=v.transform(canonical(t))
   for m,e in zip(mods,[0,.5,1]):raws.append(m.decision_function(normalize(x.multiply(abs(w)**e))))
  c=((np.column_stack(raws)-p['mu'][:9])/p['sd'][:9]).mean(1)
  load=joblib.load
  try:
   joblib.load=lambda f:legacy
   x=margin(tree,np.column_stack([pooled(t),transform(dom,t)])).astype(float)
  finally:joblib.load=load
  h=.8*c+.2*(x-p['mu'][13])/p['sd'][13]
  g=(dm.decision_function(dv.transform(canonical(t)))-du)/ds
  h_star=.20*h+.80*g
  a=(lr.decision_function(vec.transform(canonical(t)))-u)/s
  return .35*h_star+.15*a+.50*dual(t)
fn=dual if mode=='D' else full
ref=pd.read_csv(H/'new_test.csv')['Dual' if mode=='D' else 'V52R'].values[:120]
fn(texts[:2]);cost=[]
for run in range(3):
 z=[];cpu=time.process_time();start=time.perf_counter()
 for t in texts:z.append(fn([t])[0])
 cost.append([(time.process_time()-cpu)*1000/len(z),(time.perf_counter()-start)*1000/len(z)])
 np.testing.assert_allclose(z,ref,atol=1e-5)
put(H/('runtime'+mode+'.json'),dict(mode=mode,ms_cpu_wall=cost,peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
