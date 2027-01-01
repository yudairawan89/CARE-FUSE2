from stats import *
import csv
verify='--verify' in sys.argv
def save(n,x):
 if verify:pd.testing.assert_frame_equal(read(n),x,rtol=1e-10,atol=1e-10,check_dtype=False,check_names=False)
 else:x.to_csv(H/(n+'.csv'),index=False)
lock=get('local_lock.json')
for k,h in lock['hashes'].items():assert hashlib.sha256((H/k).read_bytes()).hexdigest()==h
d=read('extra_manifest');m=read('raid_manifest')
assert d.hash.is_unique and d.title_hash.nunique()==418 and len(d)==2090
for key in ['group','title_hash','hash']:assert set(d[key]).isdisjoint(m[key])
assert binom.cdf(0,700,.005)<=.05<binom.cdf(1,700,.005)
keys={'V52':'Base','Word':'Word SVM','Distil':'DistilBERT','Dual':'Dual SVM','Compact':'CARE-Lite','V52R':'CARE-Fuse'}
order=['human','chatgpt','gpt4','llama-chat','mistral-chat']
b=read('raid_margins');b['Distil']=read('probe_test').score
a=read('extra_margins');p=read('extra_probe')
assert a.hash.tolist()==d.hash.tolist()==p.hash.tolist()
a['Distil']=p.score
np.testing.assert_allclose(a.HStar,.20*a.Hybrid+.80*a.Discourse,atol=1e-10)
np.testing.assert_allclose(a.V52R,.35*a.HStar+.15*a.Adapter+.50*a.Dual,atol=1e-10)
np.testing.assert_allclose(a.Compact,.8*a.Dual+.2*a.Adapter,atol=1e-10)
r=[['Model','FP before','FP local','Recall before','Recall local','Δ (pp)']]
out=[];detail=[];flags=d[['hash','group','variant']].copy()
for k,n in keys.items():
 h=lock['cuts'][k];assert h==b.loc[m.variant=='human',k].max()
 x=read('raid_rates');j=x[x.model==n].cutoff.iloc[0]
 v=pd.DataFrame({'group':d.group,'v':d.variant,'score':a[k]}).pivot(index='group',columns='v',values='score')[order].to_numpy()
 before=(v>j).astype(int);after=(v>h).astype(int)
 for typ,threshold,y in [('transfer',j,before),('local',h,after)]:
  flags[n+'_'+typ]=(a[k]>threshold).astype(int)
  for i,variant in enumerate(order):detail.append([n,typ,threshold,variant,*rates(pd.Series(y[:,i]))])
 diff=after-before
 rng=np.random.default_rng(5307);z=np.column_stack([diff[:,0],diff[:,1:].mean(1)])
 ci=np.quantile(np.concatenate([z[rng.integers(418,size=(100,418))].mean(1) for _ in range(100)]),[.025,.975],axis=0)
 out.append([n,j,h,*z.mean(0),*ci.ravel()])
 r.append([n,str(sum(before[:,0])),str(sum(after[:,0])),*[f'{100*y[:,1:].mean():.2f}' for y in (before,after,diff)]])
save('local_paired',pd.DataFrame(out,columns='model transferred local delta_fpr delta_recall low_fpr low_recall high_fpr high_recall'.split()))
save('local_counts',pd.DataFrame(detail,columns='model calibration cutoff variant hits n rate low high'.split()))
save('local_flags',flags)
f=H/'tables/Table12.csv'
if verify:
 with f.open() as stream:assert list(csv.reader(stream))==r
else:
 with f.open('w') as stream:csv.writer(stream).writerows(r)
print('Local follow-up PASS')
