from stats import *
def run():
 m=read('new_manifest');q=read('test');c=read('new_cal');t=read('new_test')
 assert m.hash.is_unique and not set(m.hash)&set(read('manifest').hash)
 assert m.groupby('group').stage.nunique().max()==1 and m.groupby('stage').size().to_dict()==dict(fit=3600,cal=1500,test=2400)
 for name,x in [('cal',c),('test',t)]:assert x.hash.tolist()==m[m.stage==name].hash.tolist()
 z=get('new_cuts.json')
 for p,h in get('new_lock.json').items():assert hashlib.sha256((H/p).read_bytes()).hexdigest()==h
 for p,k in [('new_cal.csv','cal'),('new_lock.json','lock')]:assert hashlib.sha256((H/p).read_bytes()).hexdigest()==z[k]
 k=z['k'];assert binom.cdf(k,len(c),.005)<=.05<binom.cdf(k+1,len(c),.005)
 out=[];paired=[];th=z['thresholds'];flags=t[['hash','variant']].copy()
 for x in [t,c]:
  np.testing.assert_allclose(x.HStar,.20*x.Hybrid+.80*x.Discourse,atol=1e-10)
  np.testing.assert_allclose(x.V52R,.35*x.HStar+.15*x.Adapter+.25*(x.Word+x.Char),atol=1e-10)
 for n,h in th.items():
  assert h==np.sort(c[n])[-1-k]
  flags[n]=(t[n]>h).astype(int)
  neg=np.sort(t.loc[t.variant=='human',n])[::-1]
  auc=roc_auc_score(t.variant=='GPT35',t[n])
  for v,r in t.groupby('variant'):
   out.append([n,v,h,*rates(flags.loc[r.index,n]),auc,int(sum(r[n]>neg[6]))])
 for v,r in t.groupby('variant'):
  for n in ['V52','Hybrid','XGB','Adapter','Dual']:
   x=r.V52R.values;y=r[n].values;d=(x>th['V52R']).astype(int)-(y>th[n])
   w=int(sum(d>0));l=int(sum(d<0));rng=np.random.default_rng(5307)
   ordinary=[];joint=[]
   for b in range(100):
    j=rng.integers(len(x),size=(100,len(x)));ordinary.extend(d[j].mean(1))
    if n=='V52':
     i=rng.integers(len(c),size=(100,len(c)))
     a,b=[np.partition(c[key].values[i],-1-k,axis=1)[:,-1-k,None] for key in ['V52R',n]]
     joint.extend((x[j]>a).mean(1)-(y[j]>b).mean(1))
   paired.append([v,n,w,l,d.mean(),*np.quantile(ordinary,[.025,.975]),*(np.quantile(joint,[.025,.975]) if joint else (np.nan,np.nan)),binomtest(w,l+w).pvalue if w+l else 1.])
 return {'new_metrics':pd.DataFrame(out,columns='model variant threshold hits n rate lo hi auc six_error_diagnostic'.split()),'new_paired':pd.DataFrame(paired,columns='variant reference wins losses delta low high joint_low joint_high p'.split()),'new_flags':flags}
if __name__=='__main__':
 for n,x in run().items():
  if '--verify' in sys.argv:pd.testing.assert_frame_equal(read(n),x,rtol=1e-9,atol=1e-10)
  else:x.to_csv(H/(n+'.csv'),index=False)
 print('Extension PASS')
