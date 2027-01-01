from refine import *
from sklearn.preprocessing import normalize
import unicodedata,urllib.request,time
def digest(t):return hashlib.sha256(' '.join(unicodedata.normalize('NFKC',t).casefold().split()).encode()).hexdigest()
f=H.parent/'public/v5/scihra_detect.csv';f.parent.mkdir(exist_ok=True,parents=True)
b=get(D/'sources.json')[f.name]
if not f.exists():urllib.request.urlretrieve(b['url'],f)
assert sha(f)==b['sha256']
d=pd.read_csv(f,keep_default_na=False)
raw={digest(t):t for t in [*d.hgt,*d.art]}
q=pd.read_csv(D/'manifest.csv');q=q[((q.stage=='fit')&(q.variant!='AGT'))|((q.stage=='dev')&(q.variant=='human'))].copy()
q['text']=q.text_sha256.map(raw);assert q.text.notna().all()
t=pd.read_csv(H.parent/'more.csv.gz',keep_default_na=False).query("stage!='fit'").reset_index(drop=True)
k=int(sys.argv[1]);v,old,mods=joblib.load(M/f'pair{k}.joblib')
X=v.transform(canonical(q[q.stage=='fit'].text));a=q[q.stage=='fit'].variant.eq('ART').values
assert sum(a)==1000 and np.array_equal(q[q.stage=='fit'].group.values[a],q[q.stage=='fit'].group.values[~a])
Y=v.transform(canonical([*q[q.stage=='dev'].text,*t.text]))
A=(X[a]>0).astype(float);B=(X[~a]>0).astype(float)
z={};meta=[]
for name in ['paired','plain','class','shuffle1','shuffle2','shuffle3']:
 start=time.process_time()
 P=A if 'shuffle' not in name else A[np.random.default_rng(700+int(name[-1])).permutation(len(a)//2)]
 diff=P-B;g,l=[np.asarray((w>0).sum(0)).ravel() for w in [diff,-diff]]
 assert np.array_equal(g-l,np.asarray((A-B).sum(0)).ravel())
 if name=='class':g,l=[np.asarray(w.sum(0)).ravel() for w in [A,B]]
 w=np.log((g+4)/(l+4))
 if name=='paired':np.testing.assert_allclose(w,old)
 vals=[]
 for i,p in enumerate([0,.5,1]):
  W=np.abs(w)**(0 if name=='plain' else p)
  m=LinearSVC(C=2,dual=True,random_state=511,max_iter=3000).fit(normalize(X.multiply(W)),a)
  score=m.decision_function(normalize(Y.multiply(W)))
  vals.append((score[250:]-score[:250].mean())/score[:250].std())
 z[name]=np.mean(vals,axis=0);meta.append([name,time.process_time()-start,int((w!=old).sum())]);print(k,meta[-1],flush=True)
pd.DataFrame(z).assign(hash=t.hash).to_csv(H/f'view{k}.csv',index=False)
pd.DataFrame(meta,columns=['condition','cpu_s','changed_weights']).to_csv(H/f'cost{k}.csv',index=False)
