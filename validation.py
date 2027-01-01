from refine import *
import hashlib
src=(H/'newdata.py').read_text().split('parts=[]')[0]
ctx={'__file__':str(H/'newdata.py')}
exec(src,ctx)
q=ctx['q'];q=q[q.group.isin(ctx['ids'][6700:9700])].reset_index(drop=True)
assert len(q)==6000 and set(q.hash).isdisjoint(pd.read_csv(H/'new_manifest.csv').hash)
put(H/'validation_lock.json',{p:sha(H/p) for p in ['design.md','new_cuts.json','validation.py','refined.joblib','adapter.joblib']})
q.to_csv(H.parent/'later.gz',index=False)
scores=[]
for j in range(0,len(q),200):
 scores.append(refined(q.text.iloc[j:j+200]));print(j,flush=True)
pd.concat([q.drop(columns='text'),pd.concat(scores,ignore_index=True)],axis=1).to_csv(H/'validation.csv',index=False)
