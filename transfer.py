"""Recompute RAID outcomes and paired cross-generator contrasts offline."""
from stats import *
import csv
verify='--verify' in sys.argv
def save(n,x):
 if verify:pd.testing.assert_frame_equal(read(n),x,rtol=1e-10,atol=1e-10,check_dtype=False,check_names=False)
 else:x.to_csv(H/(n+'.csv'),index=False)
for p,h in get('raid_lock.json').items():assert hashlib.sha256((H/p).read_bytes()).hexdigest()==h
d=read('raid_manifest');z=read('raid_margins');c=read('new_cal')
assert len(d)==3500 and d.hash.is_unique and d.group.nunique()==700 and d.title_hash.nunique()==700
for m in ['manifest','new_manifest','validation','external']:assert set(d.hash).isdisjoint(read(m).hash)
if (H/'previous/data/legacy_hashes.json').exists():
 assert set(d.hash).isdisjoint(get('previous/data/legacy_hashes.json'))
if (H/'previous/data/manifest.csv').exists():
 assert set(d.hash).isdisjoint(read('previous/data/manifest').text_sha256)
assert d.hash.tolist()==z.hash.tolist()
np.testing.assert_allclose(z.HStar,.20*z.Hybrid+.80*z.Discourse,atol=1e-10)
np.testing.assert_allclose(z.V52R,.35*z.HStar+.15*z.Adapter+.50*z.Dual,atol=1e-10)
np.testing.assert_allclose(z.Compact,.8*z.Dual+.2*z.Adapter,atol=1e-10)
c['Compact']=.8*c.Dual+.2*c.Adapter
pc=read('probe_cal');pt=read('probe_test')
assert pc.hash.tolist()==c.hash.tolist() and pt.hash.tolist()==z.hash.tolist()
c['Distil']=pc.score;z['Distil']=pt.score
keys={'V52':'Base','Word':'Word SVM','Distil':'DistilBERT','Dual':'Dual SVM','Compact':'CARE-Lite','V52R':'CARE-Fuse'}
order=['human','chatgpt','gpt4','llama-chat','mistral-chat']
flags=d[['group','variant','hash']].copy()
matrix={};rows=[];ratesout=[]
for k,n in keys.items():
 cut=float(np.sort(c[k])[-3])
 flags[n]=(z[k]>cut).astype(int)
 B=flags.pivot(index='group',columns='variant',values=n)[order].to_numpy()
 assert B.shape==(700,5) and np.isfinite(B).all()
 matrix[k]=B
 for j,s in enumerate(order):ratesout.append([n,s,cut,*rates(pd.Series(B[:,j]))])
 rows.append([n,*[f'{x:.2f}' for x in B.mean(0)*100],f'{100*B[:,1:].mean():.2f}'])
save('raid_flags',flags);save('raid_rates',pd.DataFrame(ratesout,columns=['model','variant','cutoff','hits','n','rate','lo','hi']))
tab=[['Model','FPR','ChatGPT','GPT-4','Llama','Mistral','Mean']]+rows
def table(i,t):
 p=H/f'tables/Table{i}.csv'
 if verify:
  with p.open() as f:assert list(csv.reader(f))==[list(map(str,r)) for r in t]
 else:
  with p.open('w') as f:csv.writer(f).writerows(t)
table(10,tab)
delta=matrix['V52R']-matrix['Dual'];avg=delta[:,1:].mean(axis=1)
rng=np.random.default_rng(5307);cond=[];joint=[]
def block(k):return pd.DataFrame({'g':d.group,'v':d.variant,'s':z[k]}).pivot(index='g',columns='v',values='s')[order[1:]].to_numpy()
r=block('V52R');s=block('Dual')
for j in range(100):
 idx=rng.integers(700,size=(100,700));ii=rng.integers(len(c),size=(100,len(c)))
 cond.extend(avg[idx].mean(1))
 a,b=[np.partition(c[k].values[ii],-3,axis=1)[:,-3,None,None] for k in ['V52R','Dual']]
 joint.extend((r[idx]>a).mean((1,2))-(s[idx]>b).mean((1,2)))
save('raid_macro',pd.DataFrame([[avg.mean(),*np.quantile(cond,[.025,.975]),*np.quantile(joint,[.025,.975])]],columns='delta low high joint_low joint_high'.split()))
pairs=[]
for j,v in enumerate(order[1:],1):
 w=int(sum(delta[:,j]==1));l=int(sum(delta[:,j]==-1));p=binomtest(w,w+l).pvalue if w+l else 1.
 pairs.append([v,w,l,(w-l)/700,p])
x=pd.DataFrame(pairs,columns='generator wins losses diff p'.split());ii=x.p.argsort().values
x.loc[ii,'holm']=np.minimum(1,np.maximum.accumulate(x.p.values[ii]*np.arange(4,0,-1)))
save('raid_contrasts',x)
table(11,[['Generator','Gained','Lost','Change (pp)','Raw p','Holm p']]+[[n,v.wins,v.losses,f'{100*v.diff:.2f}',*[f'{p:.4f}' if p>=.0001 else '<0.0001' for p in [v.p,v.holm]]] for v,n in zip(x.itertuples(),['ChatGPT','GPT-4','Llama','Mistral'])])
ll=[]
for v,t in d.groupby('variant'):
 for n,b in [('all',t),('<150',t[t.words<150]),('150-249',t[t.words.between(150,249)]),('250+',t[t.words>=250])]:
  ll.append([v,n,len(b),b.words.median(),*[flags.loc[b.index,h].sum() for h in keys.values()]])
save('raid_length',pd.DataFrame(ll,columns=['variant','band','n','median',*keys.values()]))
print('Transfer checks PASS')
