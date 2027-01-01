from stats import *
import csv,io
verify='--verify' in sys.argv
def table(n,rows):
 p=H/'tables'/f'Table{n}.csv'
 if verify:
  with p.open() as f:assert list(csv.reader(f))==[list(map(str,r)) for r in rows],n
 else:
  with p.open('w') as f:csv.writer(f).writerows(rows)
def save(n,d):
 if verify:pd.testing.assert_frame_equal(read(n),d,atol=1e-9,rtol=1e-9,check_dtype=False)
 else:d.to_csv(H/(n+'.csv'),index=False)
def cut(s):return np.sort(s)[-3]
def pct(x):return f'{100*x:.2f}'
def result(y,x):
 a=x[y];b=x[~y];return [sum(a),float(pct(a.mean())),sum(b),float(pct(b.mean()))]
def pair(a,b):
 w=int(sum(a&~b));l=int(sum(b&~a));return [w,l,binomtest(w,w+l).pvalue if w+l else 1.]
def fusion(d):
 d=d.copy();d['DA']=.8*d.Dual+.2*d.Adapter;d['DH']=.8*d.Dual+.2*d.HStar
 np.testing.assert_allclose(d.HStar,.20*d.Hybrid+.80*d.Discourse,atol=1e-10)
 np.testing.assert_allclose(d.V52R-d.V52,.50*d.Dual+.28*d.Discourse-.73*d.Hybrid-.05*d.Adapter,atol=1e-10)
 return d
c=fusion(read('new_cal'));t=fusion(read('new_test'));u=pd.concat([c,t],ignore_index=True)
y=t.variant.eq('GPT35').values
s=get('new_cuts.json')['thresholds']
for k,h in s.items():assert h==cut(c[k])
for k in ['DA','DH']:s[k]=cut(c[k])
out=[]
for j in ['Dual','Word','Adapter','V52']:
 def six(k):
  v=t[k].values;return v>np.sort(v[~y])[-7]
 out.append([j,sum(six(j)[y]),*pair(six('V52R')[y],six(j)[y])])
save('six_paired',pd.DataFrame(out,columns=['reference','tp','gains','losses','p']))
r=[['Weights','C cutoff','C TP','C FP','R cutoff','R TP','R FP']]
summ=[]
def evalcol(name,v):
 h=cut(v[:len(c)]);a=v[len(c):]>h
 summ.append([name,h,*result(y,a),*pair(a[y],(t.V52R.values>s['V52R'])[y])])
 return [f'{h:.4f}',sum(a[y]),sum(a[~y])]
views=[read('view'+str(i)) for i in range(3)]
for x in views:assert x.hash.tolist()==u.hash.tolist()
for k,n in zip(['plain','class','paired','shuffle1','shuffle2','shuffle3'],['Uniform','Class ratio','Paired','Shuffle 1','Shuffle 2','Shuffle 3']):
 z=sum(x[k].values for x in views)/3
 if k=='paired':np.testing.assert_allclose(z,u.CARE,atol=1e-6)
 r.append([n,*evalcol('C_'+k,z),*evalcol('R_'+k,u.V52R.values+.056*(z-u.CARE.values))])
table(6,r)
r=[['Pairs','Classifier','Features','TP','Recall (%)','FP','CPU (s)']]
m=read('matched');assert m.hash.tolist()==u.hash.tolist()
for a in read('matched_cost').itertuples():
 k=a.model+str(a.pairs);h,p,f=evalcol(k,m[k].values)
 r.append([a.pairs,dict(LR='Logistic',Tree='XGBoost',SVM='SVM')[a.model],a.columns,p,pct(p/1200),f,f'{a.fit_cpu_s:.3f}'])
table(7,r)
save('ablation',pd.DataFrame(summ,columns='model cutoff tp recall fp fpr gains losses p'.split()))
r=[['Source or transformation','n','Word (%)','Dual (%)','CARE-Fuse (%)']]
for db,g,keys in [('sage','variant',['human','DeepSeek','Gemini','Grok']),('external','task',['source','notes','direct_rewrite'])]:
 d=read(db)
 for v in keys:
  a=d[d[g]==v]
  r.append([dict(human='SAGE source',source='SciDet source',notes='SciDet notes',direct_rewrite='SciDet rewrite').get(v,v),len(a),*[pct((a[k]>s[k]).mean()) for k in ['Word','Dual','V52R']]])
 if db=='external':
  rows=[]
  for (gen,task),b in d.groupby(['generator','task']):
   rows.append([gen,task,len(b),*[(b[k]>s[k]).sum() for k in ['Word','Dual','V52R']]])
  save('external_by_generator',pd.DataFrame(rows,columns='generator task n Word Dual V52R'.split()))
table(9,r)
o=read('overlap');assert o.hit.sum()==1964 and o[o.hit].paper_id.nunique()==292
if '--pre' in sys.argv:sys.exit()
for p,h in get('validation_lock.json').items():assert hashlib.sha256((H/p).read_bytes()).hexdigest()==h
v=fusion(read('validation'));y=v.variant.eq('GPT35').values
assert v.hash.is_unique and v.group.nunique()==3000 and v.groupby('group').variant.nunique().eq(2).all()
for f in ['manifest','new_manifest']:assert set(v.hash).isdisjoint(read(f).hash)
r=[['Model','Cutoff','TP','Recall (%)','FP','FPR (%)','95% upper (%)']]
o=[]
for k,n in zip(['Word','Dual','DA','DH','V52R'],['Word','Dual','CARE-Lite','Dual + H*','CARE-Fuse']):
 a=v[k].values>s[k];p,rec,f,fpr=result(y,a)
 b=binomtest(int(f),3000,.005,alternative='less')
 r.append([n,f'{s[k]:.4f}',p,f'{rec:.2f}',f,f'{fpr:.2f}',f'{100*b.proportion_ci().high:.3f}'])
 o.append([k,s[k],*rates(a[y]),*rates(a[~y]),b.proportion_ci().high,b.pvalue,*pair((v.V52R.values>s['V52R'])[y],a[y])])
table(8,r)
save('validation_metrics',pd.DataFrame(o,columns='model cutoff TP n1 recall lo hi FP n0 FPR lower upper bound p_risk gain loss p_pair'.split()))
p1,p2=o[1][-1],o[-1][-4]
print('Holm raw',p1,p2,'adjusted in ascending order',np.minimum(1,np.maximum.accumulate(np.sort([p1,p2])*[2,1])))
a=v.V52R.values;b=v.Dual.values
r=[]
for g in [True,False]:
 x=a[y==g];z=b[y==g];A=x>s['V52R'];B=z>s['Dual']
 rng=np.random.default_rng(5307);joint=[];cond=[]
 for _ in range(100):
  j=rng.integers(3000,size=(100,3000));i=rng.integers(1500,size=(100,1500))
  h,k=[np.partition(c[n].values[i],-3,axis=1)[:,-3,None] for n in ['V52R','Dual']]
  joint.extend((x[j]>h).mean(1)-(z[j]>k).mean(1));cond.extend(A[j].mean(1)-B[j].mean(1))
 r.append([str(g)+'_generated',*pair(A,B),A.mean()-B.mean(),*np.quantile(cond,[.025,.975]),*np.quantile(joint,[.025,.975])])
save('validation_ci',pd.DataFrame(r,columns='class_flag wins losses p delta low high joint_low joint_high'.split()))
l=read('later_lengths');assert list(v.hash)==list(l.hash)
r=[]
for m in [l.words<150,l.words.between(150,249),l.words>=250]:
 i=m.values&y;r.append([sum(i),sum(a[i]>s['V52R']),sum(b[i]>s['Dual']),*pair(a[i]>s['V52R'],b[i]>s['Dual'])])
save('validation_length',pd.DataFrame(r,columns='n full dual wins losses p'.split()))
print('Audit analyses PASS')
