"""CPU implementation of encoder.py, stopping immediately after the requested output."""
from encoder import *
from concurrent.futures import ProcessPoolExecutor
a=pd.read_csv(H.parent/'more.csv.gz',keep_default_na=False).query("stage!='test'").reset_index(drop=True)
b=pd.read_csv(root/'panel.csv.gz',keep_default_na=False)
t=pd.concat([a,b],ignore_index=True)
if __name__=='__main__':
 ref=embed(t.iloc[:4])
 assert m.graph.node[723].output[0]==name
 del m.graph.node[724:]
 import encoder
 encoder.model=ort.InferenceSession(m.SerializeToString(),sess_options=opt,providers=['CPUExecutionProvider'])
 np.testing.assert_allclose(ref,embed(t.iloc[:4]),atol=1e-7)
 with ProcessPoolExecutor(max_workers=5) as p:z=np.concatenate(list(p.map(embed,[t.iloc[i:i+300] for i in range(0,len(t),300)])))
 assert len(z)==len(t)
 lr=LogisticRegression(C=5,random_state=5307,solver='liblinear',max_iter=500).fit(z[:3600],a.variant.iloc[:3600].eq('GPT35').values)
 joblib.dump(lr,H/'probe.joblib')
 for i,j,n in [(3600,5100,'cal'),(5100,len(t),'test')]:
  pd.DataFrame({'hash':t.hash.iloc[i:j],'score':lr.decision_function(z[i:j])}).to_csv(H/('probe_'+n+'.csv'),index=False)
 np.savez_compressed(H/'features/probe.npz',X=z[:3600],hash=a.hash.iloc[:3600].values.astype(str))
 print('PROBE PASS')
