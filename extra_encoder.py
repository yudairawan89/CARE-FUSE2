from encoder import *
from concurrent.futures import ProcessPoolExecutor
if __name__=='__main__':
 t=pd.read_csv(root/'reserve.csv.gz',keep_default_na=False)
 assert t.hash.tolist()==read('extra_manifest').hash.tolist()
 del m.graph.node[724:]
 import encoder
 encoder.model=ort.InferenceSession(m.SerializeToString(),sess_options=opt,providers=['CPUExecutionProvider'])
 with ProcessPoolExecutor(max_workers=3) as p:z=np.concatenate(list(p.map(embed,[t.iloc[i:i+240] for i in range(0,len(t),240)])))
 lr=joblib.load(H/'probe.joblib')
 pd.DataFrame({'hash':t.hash,'score':lr.decision_function(z)}).to_csv(H/'extra_probe.csv',index=False)
